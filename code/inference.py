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
    size = dist.get_world_size()
    if ranks.item() != size * (size + 1) // 2:
        raise RuntimeError(f'TP{size} all-reduce failed')


def load_model(model, device):
    from mkb.utils.checkpoint_io import load_science
    from torch.distributed.device_mesh import init_device_mesh
    from transformers.distributed import DistributedConfig
    from mkb.models.modeling_bio_qwen35 import BioQwen35ForConditionalGeneration
    from mkb.models.modeling_qwen3_5_moe import Qwen3_5MoeConfig, Qwen3_5MoeForConditionalGeneration

    size = dist.get_world_size() if device.type == 'cuda' else 1
    router, processor, bio = load_science(model)
    config = Qwen3_5MoeConfig.from_pretrained(model, local_files_only=True)
    config.text_config._qwenvl_deterministic_expert_reduction = True
    config.text_config._qwenvl_experts_batched_bmm = True
    parallel = {}
    if size > 1:
        configure_qwen35_tp_plan(config, tp_size=size)
        parallel['device_mesh'] = init_device_mesh('cuda', (size,), mesh_dim_names=('tp',))
        parallel['distributed_config'] = DistributedConfig(tp_size=size)
    qwen, loading = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        model, config=config, local_files_only=True, device_map=None, use_safetensors=True,
        dtype=torch.bfloat16, output_loading_info=True, experts_implementation={'text_config': 'eager'},
        **parallel,
    )
    if any(loading.values()):
        raise RuntimeError(f'Unexpected backbone loading diagnostics: {loading}')
    if size > 1:
        validate_qwen35_full_attention_tp(qwen)
    bundle = BioQwen35ForConditionalGeneration(qwen.requires_grad_(False), router.to(device), bio).eval()
    if bundle.tp_size != size or any(param.requires_grad for param in bundle.parameters()):
        raise RuntimeError(f'expected a frozen TP{size} model')
    return bundle, processor


def molecule_messages(description):
    if not description.strip():
        raise ValueError('empty molecule description')
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': 'Generate a molecule that matches the following description:\n'
             + description + '\nOutput only the canonical SMILES string.'}]


@torch.no_grad()
def molecule(bundle, tokenizer, messages, device, max_new_tokens=512):
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=True, return_tensors='pt')
    ids = encoded['input_ids'].to(device)
    with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
        output = bundle(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=1,
                        _generation_decoder='mol', _generation_max_new_tokens=max_new_tokens)
    local, _ = bundle._local_replicated(output.decoder_token_ids, name='mol')
    tokens = local[0].tolist()
    if MOL_SEP_ID not in tokens:
        raise RuntimeError('molecule generation reached its limit without a stop token')
    tokens = tokens[:tokens.index(MOL_SEP_ID)]
    return MolSmilesTokenizer().decode([token for token in tokens if token not in {MOL_PAD_ID, MOL_CLS_ID}])


def science_input(name, value):
    from mkb.modalities.dna.processor import DNACharProcessor
    from mkb.modalities.rna.processor import RNACharProcessor
    from mkb.modalities.protein.esm2_tokenizer import Esm2Tokenizer
    from mkb.modalities.mol.processor import smiles_to_graph
    from mkb.registry.token_manager import science_placeholder

    if not value.isascii():
        raise ValueError(f'{name} input must contain only ASCII characters')
    value = value.strip()
    if not value:
        raise ValueError(f'empty {name} input')
    if name == 'mol':
        graph = smiles_to_graph(value)
        if graph is None or not len(graph.x):
            raise ValueError('invalid or unsupported SMILES')
        inputs = dict(input_ids=graph.x, attention_mask=torch.ones(len(graph.x), dtype=torch.long),
                      edge_index=graph.edge_index, edge_attr=graph.edge_attr,
                      edge_index_all=graph.edge_index_all, batch_idx=torch.zeros(len(graph.x), dtype=torch.long))
    else:
        value = ''.join(value.split()).upper()
        alphabet = {'dna': 'ACGTN', 'rna': 'ACGUTN', 'protein': 'LAGVSERTIDPKQNFYMHWCXBUZO.-'}[name]
        if set(value) - set(alphabet):
            raise ValueError(f'unsupported {name} characters; expected {alphabet}')
        limit = 2048 if name == 'dna' else 4096
        if len(value) + 2 > limit:
            raise ValueError(f'{name} accepts up to {limit - 2} characters')
        if name == 'protein':
            inputs = Esm2Tokenizer()([value], max_length=limit)
        else:
            adapter = {'dna': DNACharProcessor, 'rna': RNACharProcessor}[name]()
            inputs = adapter.process_input(value)
    return science_placeholder(name), {f'{name}_{key}': tensor for key, tensor in inputs.items()}


@torch.no_grad()
def check_science(model):
    from mkb.utils.checkpoint_io import inventory, load_science
    from mkb.modalities.dna.processor import DNACharProcessor
    from mkb.modalities.rna.processor import RNACharProcessor

    router, processor, bio = load_science(model)
    for name, value in [('dna', 'N' * 32), ('rna', 'N' * 32), ('protein', 'X' * 32), ('mol', 'CCO')]:
        placeholder, tensors = science_input(name, value)
        if name in ('dna', 'rna'):
            adapter = DNACharProcessor() if name == 'dna' else RNACharProcessor()
            if adapter.build_placeholder(value)[0] != placeholder:
                raise ValueError(f'inconsistent {name} processor placeholder')
        ids = processor.tokenizer.encode(placeholder, add_special_tokens=False)
        tokens = bio.bio_token_ids[name]
        inputs = {key.removeprefix(name + '_'): tensor for key, tensor in tensors.items()}
        with torch.autocast('cpu', dtype=torch.bfloat16):
            projected = router.encode_and_project(name, **inputs)
        if not torch.isfinite(projected).all():
            raise FloatingPointError(f'non-finite {name} features')
        if projected.shape != (64, 4096) or ids != [tokens['start']] + [tokens['pad']] * 64 + [tokens['end']]:
            raise ValueError(f'incompatible {name} features or tokens')
    decoder = router.get_decoder('mol')
    decoder.generate_smiles(torch.ones(1, 4, 4096, dtype=torch.bfloat16), max_new_tokens=2)
    print(json.dumps(dict(science_tensors=len(inventory(router)), token_fingerprint=bio.bio_token_fingerprint)))


def understand(bundle, tokenizer, question, sample, device, max_new_tokens, system=None):
    placeholder, tensors = sample
    messages = [{'role': 'system', 'content': system}] if system else []
    messages.append({'role': 'user', 'content': placeholder + '\n' + question})
    encoded = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                            enable_thinking=False, return_dict=True, return_tensors='pt')
    ids = encoded['input_ids'].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        result = bundle.generate(ids, attention_mask=encoded['attention_mask'].to(device),
                                 max_new_tokens=max_new_tokens,
                                 **{key: value.to(device) for key, value in tensors.items()})
    return tokenizer.decode(result[0, ids.shape[1]:].tolist(), skip_special_tokens=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-science', action='store_true')
    mode.add_argument('--check-gpu', action='store_true')
    mode.add_argument('--molecule')
    mode.add_argument('--question')
    parser.add_argument('--system', help='optional system prompt for --question')
    inputs = parser.add_mutually_exclusive_group()
    for name in ('dna', 'rna', 'protein', 'smiles'):
        inputs.add_argument('--' + name)
    parser.add_argument('--max-new-tokens', type=int)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--tp-size', type=int, choices=(4, 8))
    args = parser.parse_args()
    if not (args.model / 'science/science.json').is_file():
        parser.error('expected the complete MKB-1.5 snapshot, including science/science.json')
    supplied = [(name, getattr(args, name)) for name in ('dna', 'rna', 'protein', 'smiles')
                if getattr(args, name) is not None]
    if bool(supplied) != (args.question is not None):
        parser.error('pair --question with one of --dna, --rna, --protein or --smiles')
    if args.system is not None and not supplied:
        parser.error('--system requires --question')
    if args.question is not None and not args.question.strip():
        parser.error('provide a non-empty question')
    if args.max_new_tokens is not None and not 1 <= args.max_new_tokens <= 512:
        parser.error('--max-new-tokens must be between 1 and 512')
    if args.molecule is not None and not args.molecule.strip():
        parser.error('provide a non-empty molecule description')
    if args.check_science or args.device == 'cpu':
        if args.tp_size or args.check_gpu or int(os.environ.get('WORLD_SIZE', 1)) != 1:
            parser.error('CPU inference requires one process without TP or --check-gpu')
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        device = torch.device('cpu')
    else:
        size = int(os.environ.get('WORLD_SIZE', 1))
        if (size not in (4, 8) or int(os.environ.get('LOCAL_WORLD_SIZE', 0)) != size
                or args.tp_size not in (None, size) or 'LOCAL_RANK' not in os.environ):
            parser.error('use torchrun with four or eight ranks on one node matching --tp-size')
        if torch.cuda.device_count() < size:
            parser.error(f'TP{size} requires {size} visible CUDA GPUs')
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        torch.cuda.set_device(device)
    if args.check_science:
        check_science(args.model)
        return
    if supplied:
        name, value = supplied[0]
        try:
            sample = science_input('mol' if name == 'smiles' else name, value)
        except ValueError as error:
            parser.error(str(error))
    if device.type == 'cuda':
        dist.init_process_group('nccl', device_id=device, timeout=timedelta(minutes=60))
    try:
        if device.type == 'cuda':
            check_gpu(device)
        if args.check_gpu:
            if not dist.get_rank():
                print(f'TP{size}: Triton CUDA backend, causal-conv1d and NCCL all-reduce OK')
            return
        bundle, processor = load_model(args.model, device)
        if supplied:
            answer = understand(bundle, processor.tokenizer, args.question, sample, device,
                                args.max_new_tokens or 32, args.system)
        else:
            answer = molecule(bundle, processor.tokenizer, molecule_messages(args.molecule), device,
                              args.max_new_tokens or 512)
        if device.type == 'cuda':
            print(f'rank={dist.get_rank()} peak_bytes={torch.cuda.max_memory_allocated(device)}', file=sys.stderr, flush=True)
            reports = [None] * size
            dist.all_gather_object(reports, answer)
            if len(set(reports)) != 1:
                raise RuntimeError(f'inconsistent TP{size} output')
        if not answer:
            raise RuntimeError('empty model output')
        if device.type == 'cpu' or not dist.get_rank():
            print(answer)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
