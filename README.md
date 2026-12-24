# 神珍1.5 · Monkey King Bang (MKB-1.5)

<div align="center">

[🚀 Quick Start](#quick-start) &nbsp;•&nbsp; [📊 Benchmarks](#benchmarks) &nbsp;•&nbsp; [💻 Original MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB) &nbsp;•&nbsp; [🤗 MKB (8B)](https://huggingface.co/sais-org/MKB) &nbsp;•&nbsp; [📜 MKB Technical Report](https://arxiv.org/pdf/2607.20557)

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

- **Four scientific modalities, one backbone.** Protein, RNA, DNA, and small
  molecules share a Qwen3.5 mixture-of-experts model with about 17B active
  backbone parameters per token.
- **Native scientific encoders.** Sequence encoders read proteins and nucleic
  acids, while a graph encoder represents atoms and bonds in small molecules.
- **Cross-modal understanding.** 神珍1.5 reads paired sequences to predict
  RNA–protein and antibody–antigen interactions.
- **Molecule generation.** A dedicated decoder turns a natural-language
  description into a SMILES string.

## Capabilities

| Modality | Understanding | Generation |
|:---------|:-------------:|:----------:|
| Protein | ✅ | — |
| RNA | ✅ | — |
| DNA | ✅ | — |
| Molecule | ✅ | ✅ |
| Text | ✅ | ✅ |

<sub>**Understanding**: classification, regression, and scientific QA. **Generation**: text → SMILES and text responses. RNA generation has not been validated for 神珍1.5.</sub>

## Benchmarks

**神珍1.5** (397B) vs **[神珍](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB)**
(8B backbone, ~11B total), **Biology-Instructions** (8B), and **Intern-S1-Pro**
(~1T). Baselines are from the [original MKB report](https://arxiv.org/pdf/2607.20557).
**Bold** = best; <ins>underline</ins> = second-best.

### Biological sequence understanding

| Task | Metric | 神珍1.5 (397B) | 神珍 (~11B) | Biology-Instructions (8B) | Intern-S1-Pro (~1T) |
|:-----|:------:|:--------------:|:-----------:|:-------------------------:|:-------------------:|
| DNA · Epigenetic marks (EMP) | MCC | **73.49** | <ins>71.99</ins> | 3.64 | 14.02 |
| DNA · Promoter det. 300bp (PD300) | MCC | **91.17** | **91.17** | 58.18 | <ins>82.65</ins> |
| DNA · Core-promoter (CPD) | MCC | **67.14** | <ins>66.35</ins> | 44.54 | 54.60 |
| DNA · Enhancer activity (EA) | PCC | **55.84** | 52.64 | 53.28 | <ins>55.16</ins> |
| RNA · ncRNA function | Acc | **93.54** | <ins>91.46</ins> | 63.09 | 34.50 |
| RNA · Modification | AUC | **96.13** | <ins>96.03</ins> | 59.06 | 57.77 |
| RNA · APA isoform | R² | **84.12** | 79.87 | 59.01 | <ins>82.95</ins> |
| RNA · CRISPR on-target | Spearman ρ | **31.43** | <ins>28.76</ins> | −0.02 | 15.69 |
| Protein · Stability | Spearman ρ | <ins>68.98</ins> | **70.63** | 60.25 | 60.82 |
| Protein · Fluorescence | Spearman ρ | 68.36 | <ins>70.12</ins> | 2.57 | **78.14** |
| Protein · Enzyme Commission | F1 / Fmax¹ | 68.55 | 68.65 | 19.79 | 72.70 |
| Protein · Solubility | Acc | 66.02 | <ins>67.26</ins> | 63.02 | **67.60** |
| Cross-modal · RPI (RNA–protein) | MCC | **85.87** | <ins>76.49</ins> | 74.26 | 58.51 |
| Cross-modal · AAN (antibody–antigen) | MCC | **55.57** | 42.96 | 1.06 | <ins>44.76</ins> |
| Cross-modal · EPI (enhancer–promoter) | MCC¹ | 3.19 | −0.03 | 3.37 | −1.30 |

<sub>Across all 20 biological benchmarks (15 shown), the equal-weight mean is **62.67** for 神珍1.5, <ins>60.11</ins> for 神珍, 37.44 for Biology-Instructions, and 51.97 for Intern-S1-Pro.</sub>

<sub>¹ EC and EPI are unranked. 神珍1.5 uses mean set F1 for EC; the report labels EC as Fmax. For 神珍, rescoring EPI on the ×100 scale gives −3.06 rather than the published −0.03. The rescored 20-task mean for 神珍 is 59.94.</sub>

### Molecule understanding (SMolInstruct)

| Task | Metric | 神珍1.5 (397B) | 神珍 (~11B) | LlaSMol |
|:-----|:------:|:--------------:|:-----------:|:-------:|
| BBBP | Acc | <ins>93.91</ins> | **96.95** | 74.60 |
| HIV | Acc | 95.54 | **97.00** | <ins>96.70</ins> |
| SIDER | Acc | **72.10** | <ins>71.00</ins> | 70.70 |
| ClinTox | Acc | 90.97 | <ins>92.36</ins> | **93.10** |
| ESOL | RMSE ↓ | <ins>0.6532</ins> | **0.550** | 1.150 |
| Lipophilicity | RMSE ↓ | **0.6251** | <ins>0.628</ins> | 1.010 |

<sub>Lower RMSE is better. On ClinTox and HIV, accuracy for 神珍1.5 is below the majority-class baseline.</sub>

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

From the repository root, check the scientific modules on CPU:

```bash
bash run_examples.sh "$MODEL" check
```

To generate a molecule, use **eight GPUs on one node** (TP8). The reference
run for ethanol produced `CCO`. Our molecular evaluation peaked at 100.7 GiB
of PyTorch allocations per GPU; allow headroom for loading and communication.

```bash
bash run_examples.sh "$MODEL" molecule
```

## Usage

Pass a description directly to the [inference script](./runtime.py):

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 torchrun --standalone --nproc-per-node=8 \
  runtime.py "$MODEL" --molecule 'The molecule is acetic acid.'
```

The CLI supports the CPU check and text-to-molecule generation. Other tasks
use the [scientific modules](./qwenvl/modalities/) and do not have standalone
CLI examples. Verify generated molecules independently.

## License

The [original MKB license](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB/blob/main/LICENSE)
refers to the original release. This repository does not yet include a license for MKB-1.5.
Upstream components include [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B),
[Transformers](https://github.com/huggingface/transformers/tree/378d2f61d3488107a7feff81151d8d50c6cef1dc),
[ESM-2](https://github.com/facebookresearch/esm), and
[Suiren](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB/blob/main/THIRD_PARTY_LICENSES.md).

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
