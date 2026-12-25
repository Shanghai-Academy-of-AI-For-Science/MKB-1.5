import hashlib
from importlib import import_module
import json
from types import SimpleNamespace

from safetensors import safe_open
from safetensors.torch import load_file
import torch
from transformers import AutoProcessor

from mkb.modalities.mol.tokenizer import MOL_ID_TO_TOKEN
from mkb.models.configuration_bio_qwen35 import BioQwen35Config
from mkb.registry.modality_router import ModalityRouter
from mkb.registry.token_manager import register_qwen35_science_tokens


STEP600 = 'b83fe8fa58462412157e5fa1acde5f519afe97ed6ab1a72c1f0db787766dca71'
INDEX = '1652ef8b80cf9783353125ade0bd4785e120379c68da5d8279a0fc7f0f288e4a'
MANIFEST = '247b62aab0d310c14543a46f507c848121927c39016b2a39e5fd20cda9b3929d'
LEGACY_ESM_MANIFEST = '12ea4beeef39318082365a932f096df32805b7b77d3c90bea1d9cc4ed44ee34e'
EMA100 = '760c16eadf86b837461c4fb70dbef0f1a48b289a253e3fee390f8c973d9b4c45'
VOCAB = '247514024b2bac98ef12bcfba1fcbb52ba4918ddf40cf6dc4563ca9f74a6af6a'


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
    if hashlib.sha256(manifest).hexdigest() not in (MANIFEST, LEGACY_ESM_MANIFEST):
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
        module = import_module(f'mkb.modalities.{name}')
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
