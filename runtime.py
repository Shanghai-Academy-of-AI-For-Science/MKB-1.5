"""Offline MKB-1.5 inference. The root Transformers model alone omits science modules."""

import argparse
from datetime import timedelta
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

from safetensors import safe_open
from safetensors.torch import load_file
import torch
import torch.distributed as dist
from transformers import AutoProcessor

from qwenvl.modalities.mol.tokenizer import MOL_ID_TO_TOKEN, MOL_SEP_ID, MOL_PAD_ID, MOL_CLS_ID, MolSmilesTokenizer
from qwenvl.models.configuration_bio_qwen35 import (
    BioQwen35Config, configure_qwen35_tp_plan, validate_qwen35_full_attention_tp,
)
from qwenvl.registry.modality_router import ModalityRouter
from qwenvl.registry.token_manager import register_qwen35_science_tokens


STEP600 = 'b83fe8fa58462412157e5fa1acde5f519afe97ed6ab1a72c1f0db787766dca71'
INDEX = '1652ef8b80cf9783353125ade0bd4785e120379c68da5d8279a0fc7f0f288e4a'
MANIFEST = '12ea4beeef39318082365a932f096df32805b7b77d3c90bea1d9cc4ed44ee34e'
EMA100 = '760c16eadf86b837461c4fb70dbef0f1a48b289a253e3fee390f8c973d9b4c45'
VOCAB = '247514024b2bac98ef12bcfba1fcbb52ba4918ddf40cf6dc4563ca9f74a6af6a'
SYSTEM = ('You are a molecule generation expert. Given a natural-language molecular description, '
          'generate one molecule as a valid canonical SMILES string. Output only the SMILES string, '
          'with no additional text.')


def inventory(router):
    return dict((*router.named_parameters(), *router.named_buffers()))


def sidecar_tensors(router):
    return {name: tensor.detach() for name, tensor in inventory(router).items()
            if not name.startswith(('encoders.protein.backbone.hf_model.', 'decoders.mol.'))}


def state_digest(router):
    digest = hashlib.sha256()
    for name, tensor in sorted(inventory(router).items()):
        if not torch.isfinite(tensor).all():
            raise ValueError(f'non-finite values: {name}')
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def backbone_size(model, weight_map):
    shards = {}
    for key, name in weight_map.items():
        shards.setdefault(name, set()).add(key)
    size = 0
    for name, keys in shards.items():
        path = model / name
        with safe_open(path, framework='pt', device='cpu') as shard:
            if set(shard.keys()) != keys:
                raise ValueError(f'wrong tensor inventory: {name}')
        with path.open('rb') as stream:
            size += path.stat().st_size - 8 - int.from_bytes(stream.read(8), 'little')
    return size


def verify_snapshot(model):
    manifest = (model / 'SHA256SUMS').read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError('wrong Step 600 release manifest')
    for line in manifest.decode().splitlines():
        expected, name = line.split('  ')
        if not name.endswith('.safetensors') and hashlib.sha256((model / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f'wrong release file: {name}')
    index = json.loads((model / 'model.safetensors.index.json').read_bytes())
    if (model / 'model.safetensors').exists() or (model / 'adapter_config.json').exists():
        raise ValueError('unexpected model override in snapshot')
    if backbone_size(model, index['weight_map']) != index['metadata']['total_size']:
        raise ValueError('incorrect backbone payload size')


def load_science(model):
    directory = model / 'science'
    config = json.loads((directory / 'science.json').read_bytes())
    decoder = directory / 'mol-ema100.safetensors'
    index = (model / 'model.safetensors.index.json').read_bytes()
    vocab = json.dumps(MOL_ID_TO_TOKEN, separators=(',', ':')).encode()
    if (config['receipt'] != STEP600 or hashlib.sha256(index).hexdigest() != INDEX
            or hashlib.sha256(decoder.read_bytes()).hexdigest() != EMA100
            or hashlib.sha256(vocab).hexdigest() != VOCAB):
        raise ValueError('expected Step 600 + A2 EMA100 and the original molecule vocabulary')
    verify_snapshot(model)
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    ids, fingerprint = register_qwen35_science_tokens(processor.tokenizer)
    bio = BioQwen35Config.from_dict(config['bio'])
    if ids != bio.bio_token_ids or fingerprint != bio.bio_token_fingerprint:
        raise ValueError('incompatible tokenizer')
    router = ModalityRouter()
    if not (directory / 'esm2/model.safetensors').is_file():
        raise ValueError('missing local protein backbone')
    config['options']['protein']['protein_encoder_path'] = str(directory / 'esm2')
    for name in ('rna', 'protein', 'dna', 'mol'):
        module = import_module(f'qwenvl.modalities.{name}')
        module.register_modality(router, SimpleNamespace(**config['options'][name]), llm_hidden_size=config['hidden'])
    tensors = sidecar_tensors(router)
    saved = load_file(directory / 'router.safetensors')
    if saved.keys() != tensors.keys():
        raise ValueError('unexpected science tensor inventory')
    for name, target in tensors.items():
        if target.shape != saved[name].shape or target.dtype != saved[name].dtype:
            raise ValueError(f'incompatible tensor: {name}')
        target.copy_(saved[name])
    router.get_decoder('mol').float().load_state_dict(load_file(decoder), strict=True)
    router.clear_caches()
    router.requires_grad_(False).eval()
    if len(inventory(router)) != config['tensors'] or state_digest(router) != config['router_sha256']:
        raise ValueError('reconstructed router differs from the evaluated weights')
    return router, processor, bio


def load_tp8(model, device):
    from torch.distributed.device_mesh import init_device_mesh
    from transformers.distributed import DistributedConfig
    from qwenvl.models.modeling_bio_qwen35 import BioQwen35ForConditionalGeneration
    from qwenvl.models.modeling_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    if dist.get_world_size() != 8 or int(os.environ['LOCAL_WORLD_SIZE']) != 8:
        raise ValueError('use eight ranks on one node')
    router, processor, bio = load_science(model)
    config = Qwen3_5MoeConfig.from_pretrained(model, local_files_only=True)
    config.text_config._qwenvl_deterministic_expert_reduction = True
    config.text_config._qwenvl_experts_batched_bmm = True
    configure_qwen35_tp_plan(config, tp_size=8)
    mesh = init_device_mesh('cuda', (8,), mesh_dim_names=('tp',))
    qwen = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        model, config=config, local_files_only=True, device_map=None, device_mesh=mesh, use_safetensors=True,
        distributed_config=DistributedConfig(tp_size=8), dtype=torch.bfloat16,
        experts_implementation={'text_config': 'eager'},
    )
    validate_qwen35_full_attention_tp(qwen)
    bundle = BioQwen35ForConditionalGeneration(qwen.requires_grad_(False), router.to(device), bio).eval()
    if bundle.tp_size != 8 or any(param.requires_grad for param in bundle.parameters()):
        raise RuntimeError('expected a frozen TP8 model')
    return bundle, processor


def molecule_messages(description):
    if not description.strip():
        raise ValueError('empty molecule description')
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': 'Generate a molecule that matches the following description:\n'
             + description + '\nOutput only the canonical SMILES string.'}]


@torch.no_grad()
def molecule(bundle, tokenizer, messages, device):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=True, return_tensors='pt')
    ids = encoded['input_ids'].to(device)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        output = bundle(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1,
                        _generation_decoder='mol', _generation_max_new_tokens=512)
    local, _ = bundle._local_replicated(output.decoder_token_ids, name='mol')
    tokens = local[0].tolist()
    if MOL_SEP_ID not in tokens:
        raise RuntimeError('molecule generation reached its limit without a stop token')
    tokens = tokens[:tokens.index(MOL_SEP_ID)]
    return MolSmilesTokenizer().decode([token for token in tokens if token not in {MOL_PAD_ID, MOL_CLS_ID}])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-science', action='store_true')
    mode.add_argument('--molecule')
    args = parser.parse_args()
    if args.check_science:
        router, _, bio = load_science(args.model)
        print(json.dumps(dict(science_tensors=len(inventory(router)), token_fingerprint=bio.bio_token_fingerprint)))
        return
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    messages = molecule_messages(args.molecule)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=60))
    try:
        bundle, processor = load_tp8(args.model, device)
        answer = molecule(bundle, processor.tokenizer, messages, device)
        print(f'rank={dist.get_rank()} peak_bytes={torch.cuda.max_memory_allocated(device)}', file=sys.stderr, flush=True)
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, answer)
        if not answer or len(set(reports)) != 1:
            raise RuntimeError('empty or inconsistent TP8 output')
        if not dist.get_rank():
            print(answer)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
