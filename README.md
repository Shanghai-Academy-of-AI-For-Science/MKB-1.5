# 神珍1.5 · Monkey King Bang (MKB-1.5)

[Quick start](#quick-start) · [Benchmarks](BENCHMARKS.md) · [Scores](metrics.json) · [Model components](PROVENANCE.md) · [Original MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB)

**MKB-1.5 (神珍1.5)** is a 397B-parameter scientific multimodal model for DNA, RNA, proteins and small molecules. It pairs a Qwen3.5-397B-A17B backbone with specialized encoders and a decoder that generates molecular SMILES from text.

The inference model has **397.13B parameters** in total. The **A17B** designation describes the backbone’s nominal active parameters per token; scientific modules run according to the task.

## Capabilities

| Input | Evaluated output | Examples of evaluation coverage |
|---|---|---|
| DNA | Labels and scores | Promoters, epigenetic marks, enhancer activity |
| RNA | Labels and scores | ncRNA function, modification, regression |
| Protein and paired sequences | Labels and scores | Stability, solubility, RNA–protein interaction |
| Molecular graphs | Labels and scores | Four classification and two regression tasks |
| Text | SMILES | SMolInstruct molecule generation |
| Text and images | Text | General reasoning, instruction following, grounding and OCR |

The [command-line interface](runtime.py) checks the scientific modules and runs text-to-molecule generation. The other tasks use the [modality components](qwenvl/modalities/) and are not separate CLI commands. This version does not include weather forecasting or medical segmentation. The weights include an RNA decoder, but we do not report a validated RNA generation result.

## Results at a glance

| Metric | MKB-8B replay | MKB-1.5 |
|---|---:|---:|
| Bio20 macro score | 59.94 | **62.67** |
| Molecule classification, macro accuracy | **89.28** | 88.13 |
| Text → molecule, validity | 88.93 | **89.41** |
| Text → molecule, exact match | 22.82 | **25.51** |
| Text → molecule, Morgan similarity | 61.36 | **64.08** |

The general benchmarks compare MKB-1.5 with the unmodified backbone using the same evaluation protocol.

| Benchmark | Qwen3.5-397B-A17B | MKB-1.5 |
|---|---:|---:|
| MMLU-Pro, 5-shot | 86.44 | 87.04 |
| AIME 2025, 30 questions | 76.67 | 83.33 |
| MMMU-Pro, both splits | 79.25 | 79.54 |
| IFBench, strict | 26.33 | 26.00 |

Classification accuracy on ClinTox and HIV was below the majority-class baseline. The decoder was selected after exploratory test-set comparisons; these are not blind holdout estimates. See [the full comparison](BENCHMARKS.md) for per-task results, denominators and differences from the [original MKB report](https://arxiv.org/abs/2607.20557).

## Setup

Use Linux and Python 3.10. Install PyTorch 2.9.1 and torchvision 0.24.1 first (CUDA 13.0 in the reference environment). The pinned Transformers source and compiled kernels require Git and a compatible CUDA build toolchain.

```bash
python -m pip install -r requirements.txt
```

## Model weights

Weights are distributed separately. Set `MODEL` to the complete **MKB-1.5** snapshot (about 808 GB), not this code directory, the original 8B checkpoint or the base Qwen model. The snapshot must contain `SHA256SUMS`, all 62 backbone shards, the configuration and tokenizer files, and `science/`. The root Transformers model alone does not load the scientific modules.

```bash
MODEL=/path/to/local/MKB-1.5
(cd "$MODEL" && sha256sum -c SHA256SUMS)
```

## Quick start

From the repository root, check the snapshot on CPU first:

```bash
bash run_examples.sh "$MODEL" check
```

The check restores the scientific modules and verifies 1,367 tensors, the tokenizer mapping, decoder identity and backbone shard headers. It does not replace the full checksum check above.

For generation, use **eight GPUs on one node**. The native molecular evaluation peaked at 100.7 GiB of PyTorch allocations per rank. This is not a minimum VRAM guarantee; allow headroom for loading and communication.

```bash
bash run_examples.sh "$MODEL" molecule
```

The example asks for ethanol. The reference run printed `CCO`. To use another description, pass it directly without extra prompt instructions:

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 torchrun --standalone --nproc-per-node=8 \
  runtime.py "$MODEL" --molecule 'The molecule is acetic acid.'
```

The CLI rejects unfinished, empty or rank-inconsistent outputs. These checks do not establish chemical correctness.

## How the model was assembled

1. We trained modality-specific components, then restored the RNA/protein, DNA and molecule groups together.
2. We updated the shared language model on scientific data, paired RNA–protein examples and general text, retaining the scientific modules and native visual tower. We selected Step 600 from 12 evaluated stage-two snapshots.
3. We froze Step 600 and trained only the molecular decoder. A2 started from A1's epoch-50 EMA weights with a fresh optimizer and schedule. This release uses A2's epoch-100 EMA endpoint without post-hoc classification calibration.

These are research predictions. A syntactically valid SMILES does not establish safety, efficacy or feasibility. Verify outputs independently. See [component provenance](PROVENANCE.md) for how the weights and inference code are organized.
