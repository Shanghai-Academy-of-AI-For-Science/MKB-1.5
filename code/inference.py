"""Offline MKB-1.5 inference. The root Transformers model alone omits science modules."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
import torch.distributed as dist

from mkb.modalities.mol.tokenizer import MOL_SEP_ID, MOL_PAD_ID, MOL_CLS_ID, MolSmilesTokenizer
from mkb.models.configuration_bio_qwen35 import configure_qwen35_tp_plan, validate_qwen35_full_attention_tp
from mkb.utils.checkpoint_io import inventory, load_science


SYSTEM = ('You are a molecule generation expert. Given a natural-language molecular description, '
          'generate one molecule as a valid canonical SMILES string. Output only the SMILES string, '
          'with no additional text.')


def check_gpu(device):
    import triton
    from causal_conv1d import causal_conv1d_fn

    if torch.cuda.get_device_capability(device) == (10, 3):
        toolkit = os.environ.get('CUDA_HOME')
        assembler = os.environ.get('TRITON_PTXAS_PATH') or (
            str(Path(toolkit) / 'bin/ptxas') if toolkit else shutil.which('ptxas')
        )
        if assembler:
            os.environ['TRITON_PTXAS_PATH'] = assembler
        selected = triton.knobs.nvidia.ptxas.path
        if 'sm_103a' not in subprocess.check_output([selected, '--help'], text=True):
            raise RuntimeError('Set TRITON_PTXAS_PATH to a CUDA 13 ptxas supporting sm_103a')
    if triton.runtime.driver.active.get_current_target().backend != 'cuda':
        raise RuntimeError('Triton requires a working CUDA driver and host C compiler')

    inputs = torch.ones((1, 64, 16), device=device, dtype=torch.bfloat16)
    kernel = torch.ones((64, 4), device=device, dtype=torch.bfloat16)
    output = causal_conv1d_fn(inputs, kernel)
    if not (output[:, :, -1] == 4).all():
        raise RuntimeError('causal-conv1d returned an unexpected result')
    ranks = torch.tensor([dist.get_rank() + 1], device=device)
    dist.all_reduce(ranks)
    if ranks.item() != 36:
        raise RuntimeError('TP8 all-reduce failed')


def load_tp8(model, device):
    from torch.distributed.device_mesh import init_device_mesh
    from transformers.distributed import DistributedConfig
    from mkb.models.modeling_bio_qwen35 import BioQwen35ForConditionalGeneration
    from mkb.models.modeling_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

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
    mode.add_argument('--check-gpu', action='store_true')
    mode.add_argument('--molecule')
    args = parser.parse_args()
    if not (args.model / 'science/science.json').is_file():
        parser.error('expected the complete MKB-1.5 snapshot, including science/science.json')
    if args.check_science:
        router, _, bio = load_science(args.model)
        print(json.dumps(dict(science_tensors=len(inventory(router)), token_fingerprint=bio.bio_token_fingerprint)))
        return
    if args.molecule is not None and not args.molecule.strip():
        parser.error('provide a non-empty molecule description')
    if not all(key in os.environ for key in ('LOCAL_RANK', 'LOCAL_WORLD_SIZE', 'WORLD_SIZE')):
        parser.error('GPU modes require torchrun --standalone --nproc-per-node=8')
    if int(os.environ['LOCAL_WORLD_SIZE']) != 8 or int(os.environ['WORLD_SIZE']) != 8:
        parser.error('use eight ranks on one node')
    if torch.cuda.device_count() < 8:
        parser.error('the reference TP8 path requires eight visible CUDA GPUs')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=60))
    try:
        check_gpu(device)
        if args.check_gpu:
            if not dist.get_rank():
                print('TP8: Triton CUDA backend, causal-conv1d and NCCL all-reduce OK')
            return
        messages = molecule_messages(args.molecule)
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
