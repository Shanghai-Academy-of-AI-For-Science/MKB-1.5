# 神珍1.5 · Monkey King Bang (MKB-1.5)

<div align="center">

[🚀 Quick Start](#quick-start) &nbsp;•&nbsp; [📊 Benchmarks](./BENCHMARKS.md) &nbsp;•&nbsp; [💻 Original MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB) &nbsp;•&nbsp; [🤗 MKB (8B)](https://huggingface.co/sais-org/MKB) &nbsp;•&nbsp; [📜 MKB Technical Report](https://arxiv.org/pdf/2607.20557)

</div>

**神珍1.5 (MKB-1.5) is the next generation of [神珍 · Monkey King Bang (MKB)](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB)**,
a unified scientific multimodal foundation model. It brings **biological sequence
understanding, molecular property prediction, and text-to-molecule generation**
together on a **Qwen3.5-397B-A17B** mixture-of-experts backbone.

## Introduction

The original 神珍 paired domain-specific encoders and decoders with a shared
Qwen3-VL-8B backbone. **神珍1.5** scales this design from **~11B to 397.13B
total parameters**, with a focus on **proteins, RNA, DNA, and small molecules**.

Each scientific input keeps its native structure. For example, to predict an
RNA–protein interaction, the model reads the two sequences through separate
encoders and reasons over them together. For small molecules, it can read a
molecular graph to predict a property or work in the other direction, turning
a natural-language description into a SMILES string.

> 📜 See the [original MKB technical report](https://arxiv.org/pdf/2607.20557) for the 8B architecture and experiments. For weather forecasting and medical image segmentation, use [the original MKB release](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB).

## Key features

- **Four scientific modalities, one backbone.** Native sequence and graph
  encoders share the same language and vision model. The backbone activates
  about 17B parameters per token; the scientific modules run as needed.
- **Cross-modal understanding.** On RNA–protein interaction prediction,
  神珍1.5 scores **85.87** MCC (×100), up from **76.39** for the original MKB
  under the same scoring protocol.
- **Text-to-molecule generation.** A dedicated molecular decoder generates
  SMILES directly from a description, reaching **25.51%** exact match on
  SMolInstruct, compared with **22.82%** for MKB.
- **General language and vision.** We mixed general text with scientific
  examples during joint training. 神珍1.5 scores **87.04** on MMLU-Pro and
  **79.54** on MMMU-Pro, compared with **86.44** and **79.25** for the backbone.

## Capabilities

| Modality | Understanding | Generation | Examples |
|:---------|:-------------:|:----------:|:---------|
| Protein | ✅ | — | Stability, fluorescence, solubility |
| RNA | ✅ | — | ncRNA function, RNA modification |
| DNA | ✅ | — | Promoter detection, enhancer activity |
| RNA + protein | ✅ | — | RNA–protein interaction prediction |
| Small molecule | ✅ | ✅ | Property prediction, text → SMILES |
| Text | ✅ | ✅ | Question answering, mathematical reasoning |
| Image | ✅ | — | Visual grounding, OCR, multimodal reasoning |

<sub>✅ = evaluated in this release. A dash means no result is reported. The checkpoint includes an RNA decoder, but RNA generation has not been validated for MKB-1.5.</sub>

## Benchmarks

### Scientific understanding and generation

We compare **神珍1.5** with **神珍** using the original 8B predictions or
audited results. The Bio20 mean gives each task equal weight. The 8B score
is **59.94** when recomputed, versus **60.11** in the original report.

| Task | Metric | MKB (8B backbone) | MKB-1.5 |
|:-----|:-------|------------------:|--------:|
| DNA · Enhancer activity | Pearson | 52.47 | **55.84** |
| RNA · ncRNA function | Accuracy | 91.69 | **93.54** |
| Protein · Stability | Spearman | **70.58** | 68.98 |
| Cross-modal · RNA–protein interaction | MCC | 76.39 | **85.87** |
| **Bio20 · All 20 tasks** | **Task mean** | 59.94 | **62.67** |
| Molecule · Property classification | Mean accuracy, 4 tasks | **89.28** | 88.13 |
| Text → molecule | Validity | 88.93 | **89.41** |
| Text → molecule | Exact match | 22.82 | **25.51** |
| Text → molecule | Morgan Tanimoto similarity | 61.36 | **64.08** |

<sub>Scores ×100. **Bold** = higher score. MKB-1.5 improves on 12 of 20 biological tasks. ClinTox and HIV accuracy falls below the majority-class baseline. We consulted the 2,493-example generation test set during decoder selection, so these are not blind test results.</sub>

### General language and vision

We evaluate 神珍1.5 and its unmodified backbone with the same protocol.

| Benchmark | Qwen3.5-397B-A17B | MKB-1.5 |
|---|---:|---:|
| MMLU-Pro, 5-shot | 86.44 | **87.04** |
| AIME 2025, 30 questions | 76.67 | **83.33** |
| MMMU-Pro, both splits | 79.25 | **79.54** |
| IFBench, strict | **26.33** | 26.00 |

See the [full benchmark tables](./BENCHMARKS.md) for all tasks, sample counts,
split overlap, and differences from the original report, or download the
[machine-readable scores](./metrics.json).

## Setup

Use Linux and Python 3.10. Install PyTorch 2.9.1 and torchvision 0.24.1 first (CUDA 13.0 in the reference environment). The pinned Transformers source and compiled kernels require Git and a compatible CUDA build toolchain.

```bash
python -m pip install -r requirements.txt
```

## Model weights

Set `MODEL` to the complete **MKB-1.5** snapshot (about **808 GB**), distributed
separately from this repository. It contains 62 backbone shards, configuration
and tokenizer files, `science/`, and `SHA256SUMS`. Loading the backbone alone
skips the scientific modules. The original MKB weights are not interchangeable
with MKB-1.5.

```bash
MODEL=/path/to/local/MKB-1.5
(cd "$MODEL" && sha256sum -c SHA256SUMS)
```

## Quick start

The [command-line examples](./run_examples.sh) cover two operations: checking
the scientific modules and generating a molecule. The [modality implementations](./qwenvl/modalities/)
are included, but the other benchmarks do not have one-command examples.

### Check the scientific modules

From the repository root, run the CPU check:

```bash
bash run_examples.sh "$MODEL" check
```

The check restores the scientific modules and verifies 1,367 tensors, the tokenizer mapping, decoder identity and backbone shard headers. It does not replace the full checksum check above.

### Generate a molecule from text

The reference implementation uses **eight GPUs on one node** (TP8). The
molecular evaluation peaked at 100.7 GiB of PyTorch allocations per rank.
Allow additional memory for loading and communication.

```bash
bash run_examples.sh "$MODEL" molecule
```

| Description | Generated SMILES (reference run) |
|:------------|:---------------------------------|
| The molecule is ethanol. | `CCO` |

To try another description, pass it directly to the [inference script](./runtime.py):

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 torchrun --standalone --nproc-per-node=8 \
  runtime.py "$MODEL" --molecule 'The molecule is acetic acid.'
```

The CLI rejects empty or unfinished outputs and disagreements between ranks.
Check predictions independently: a valid SMILES string does not establish
chemical correctness, safety, or feasibility.

## Model details

We first trained the scientific modules, then updated the shared language model
on scientific examples and general text while keeping the scientific modules
and vision tower frozen. We selected **Step 600** from 12 joint-training
checkpoints and trained only the molecular decoder for the final release
(**A2, epoch 100, EMA**). The understanding and general results come from the
unchanged Step 600 model, without classification calibration. We evaluated
text-to-molecule generation with the final decoder.

See [model components and provenance](./PROVENANCE.md) for parameter counts,
checkpoint layout, and upstream projects.

## Citation

If you build on MKB-1.5, please cite the [original MKB technical report](https://arxiv.org/abs/2607.20557)
and specify **MKB-1.5** in your experiments.

```bibtex
@misc{chen2026monkeykingbangunified,
  title         = {Monkey King Bang: A Unified Scientific Multimodal Foundation Model},
  author        = {Hesen Chen and Xinyu Su and Xiaomeng Yang and Yuetan Lin and Zixiong Yang and Junyi An and Fenglei Cao and Yifeng Jiao and Yunqi Zhang and Yuan Cheng and Zhiyu Tan and Hao Li and Libo Wu and Yuan Qi},
  year          = {2026},
  eprint        = {2607.20557},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2607.20557}
}
```
