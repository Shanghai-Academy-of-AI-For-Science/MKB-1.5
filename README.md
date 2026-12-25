# 神珍1.5 · Monkey King Bang (MKB-1.5)

<div align="center">

[🚀 Quick Start](#quick-start) &nbsp;•&nbsp; [📊 Benchmarks](#benchmarks) &nbsp;•&nbsp; [💻 Original MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB) &nbsp;•&nbsp; [🤗 Original MKB](https://huggingface.co/sais-org/MKB) &nbsp;•&nbsp; [📜 MKB Technical Report](https://arxiv.org/pdf/2607.20557)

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
| Image | ✅ | — |

The CLI accepts one sequence or molecular graph per question, or a text
prompt for molecule generation. For paired scientific inputs, plain text or
images, use the Python interface. Keep images and scientific inputs in separate requests.

## Benchmarks

### Biological sequence understanding

**神珍1.5** leads the 20-task average with **62.67**.

| Task | Metric | 神珍1.5 (397B) | 神珍 (~11B) | Biology-Instructions (8B) | Intern-S1-Pro (~1T) |
|:-----|:------:|:--------------:|:-----------:|:-------------------------:|:-------------------:|
| **Overall · All 20 tasks** | Mean | **62.67** | <ins>59.96</ins> | 37.44 | 51.97 |
| DNA · Epigenetic marks (EMP) | MCC | **73.49** | <ins>71.99</ins> | 3.64 | 14.02 |
| DNA · Promoter det. 300bp (PD300) | MCC | **91.17** | **91.17** | 58.18 | <ins>82.65</ins> |
| DNA · Core-promoter (CPD) | MCC | **67.14** | <ins>66.35</ins> | 44.54 | 54.60 |
| DNA · TF binding, human (TB-H) | MCC | 53.43 | <ins>54.01</ins> | 24.45 | **54.11** |
| DNA · TF binding, mouse (TB-M) | MCC | <ins>65.82</ins> | **65.91** | 39.91 | 60.80 |
| DNA · Enhancer activity (EA) | PCC | **55.84** | 52.64 | 53.28 | <ins>55.16</ins> |
| RNA · ncRNA function | Acc | **93.54** | <ins>91.46</ins> | 63.09 | 34.50 |
| RNA · Modification | AUC | **96.13** | <ins>96.03</ins> | 59.06 | 57.77 |
| RNA · APA isoform | R² | **84.12** | 79.87 | 59.01 | <ins>82.95</ins> |
| RNA · Mean ribosome loading (MRL) | R² | 32.91 | 35.54 | <ins>47.64</ins> | **52.41** |
| RNA · Programmable switches (PRS) | R² | **38.52** | 25.99 | 26.57 | <ins>33.97</ins> |
| RNA · CRISPR on-target | Spearman ρ | **31.43** | <ins>28.76</ins> | −0.02 | 15.69 |
| Protein · Stability | Spearman ρ | <ins>68.98</ins> | **70.63** | 60.25 | 60.82 |
| Protein · Fluorescence | Spearman ρ | 68.36 | <ins>70.12</ins> | 2.57 | **78.14** |
| Protein · Thermostability | Spearman ρ | <ins>53.42</ins> | 46.37 | 45.07 | **59.56** |
| Protein · Enzyme Commission (EC) | Set F1 (1.5) / Fmax (others) | 68.55 | 68.65 | 19.79 | 72.70 |
| Protein · Solubility | Acc | 66.02 | <ins>67.26</ins> | 63.02 | **67.60** |
| Cross-modal · RPI (RNA–protein) | MCC | **85.87** | <ins>76.49</ins> | 74.26 | 58.51 |
| Cross-modal · Antibody–antigen neutralization (AAN) | MCC | **55.57** | 42.96 | 1.06 | <ins>44.76</ins> |
| Cross-modal · EPI (enhancer–promoter) | MCC × 100 | 3.19 | -3.06 | 3.37 | −1.30 |

### Molecular property prediction (ADMET)

**神珍1.5** outperforms 神珍 on **10 of 13** ADMET endpoints.

| Endpoint | Metric ↑ | 神珍1.5 (397B) | 神珍 (~11B) |
|:---------|:--------:|:--------------:|:-----------:|
| **Overall · 13 endpoints** | Mean | **0.7495** | 0.7284 |
| Ames | AUROC | **0.8067** | 0.7902 |
| Blood–brain barrier | AUROC | **0.9610** | 0.9549 |
| Human intestinal absorption | AUROC | **0.9356** | 0.9045 |
| Oral bioavailability | AUROC | **0.6786** | 0.5660 |
| Drug-induced liver injury | AUROC | 0.8237 | **0.8750** |
| hERG inhibition | AUROC | 0.6378 | **0.6979** |
| P-gp inhibition | AUROC | **0.9080** | 0.8713 |
| CYP2C9 substrate | AP | **0.5253** | 0.4449 |
| CYP2C9 inhibition | AP | **0.7405** | 0.7148 |
| CYP2D6 substrate | AP | 0.6037 | **0.6230** |
| CYP2D6 inhibition | AP | **0.6064** | 0.5864 |
| CYP3A4 substrate | AUROC | **0.7150** | 0.6568 |
| CYP3A4 inhibition | AP | **0.8012** | 0.7831 |

### Text-to-molecule generation

On 2,493 descriptions, 神珍1.5 achieved **25.51%** exact match and **89.41%**
validity, compared with 22.22% and 89.09% for 神珍.

### General language and vision

We evaluate 神珍1.5 and its Qwen3.5 backbone under the same protocol.

| Benchmark | Metric | 神珍1.5 (397B) | 神珍 (~11B) | Qwen3.5-397B-A17B |
|:----------|:-------|:--------------:|:-----------:|:------------------:|
| MMLU-Pro | 5-shot accuracy | 87.04 | 73.31 | 86.44 |
| AIME 2025 | Accuracy, 30 problems | 83.33 | 46.67 | 76.67 |
| IFBench | Strict prompt accuracy | 26.00 | 32.33 | 26.33 |
| MMMU-Pro | Standard10 and Vision mean | 79.54 | 57.60 | 79.25 |

## Setup

Use Linux (x86-64) and Python 3.10. The reference environment uses PyTorch
2.9.1 with CUDA 13.0. For GPU inference, install a matching CUDA toolkit
(`nvcc` and `ptxas`) and compatible C/C++ compilers. Run these commands from the repository
root, or from `inference/` if you downloaded the full model snapshot.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
```

Use the Transformers revision pinned in `requirements.txt`. The version in
the backbone config records the original export, not the runtime requirement.
FLA may recommend Python 3.11; the reference setup uses 3.10.

For the reference GPU path, install the CUDA extension **after** PyTorch.
If `nvcc` is not on `PATH`, set `CUDA_HOME` to the toolkit directory and
add `$CUDA_HOME/bin` to `PATH` first. Keep the compilers available at runtime
for Triton. On SM 10.3 GPUs, the launcher uses the toolkit's `ptxas` unless
`TRITON_PTXAS_PATH` is set. The CPU check skips this extension.

```bash
MAX_JOBS=4 python -m pip install --no-build-isolation causal-conv1d==1.6.2.post1
python -m pip check
```

## Model weights

Set `MODEL` to the complete **MKB-1.5** snapshot (about **808 GB**), distributed
separately from this repository. It contains 62 backbone shards, configuration
and tokenizer files, `science/`, and `SHA256SUMS`. Loading the backbone alone
skips the scientific modules. The original MKB weights are not interchangeable
with MKB-1.5. If running from the bundled `inference/` directory, use
`MODEL=..` and skip the download. Check that all 62 shards are listed on
[Hugging Face](https://huggingface.co/sais-org/MKB-1.5/tree/main) before downloading.

```bash
MODEL=/path/to/local/MKB-1.5
hf download sais-org/MKB-1.5 --local-dir "$MODEL"
(cd "$MODEL" && sha256sum -c SHA256SUMS)
```

## Quick start

Run the CPU check first. It verifies the scientific modules, tokenizer and
backbone shard headers. It also runs all four encoders and a short decoder
probe. It does not replace the full checksum check above.

```bash
bash run_examples.sh "$MODEL" check
```

Use **eight GPUs** (default) or **four high-memory GPUs** on one node.
The GPU check tests the Triton backend, CUDA convolution and NCCL. The
first model run also compiles and exercises the linear attention kernels:

```bash
export TP_SIZE=8  # use 4 for TP4
bash run_examples.sh "$MODEL" check-gpu
```

Generate a molecule from the description “The molecule is ethanol.” The
reference run produced `CCO`. The TP8 molecular evaluation peaked at 100.7 GiB
of PyTorch allocations per GPU. A short TP4 run peaked at 189.8 GiB per GPU.
Allow additional memory for loading, longer inputs and communication.
Use TP8 for benchmark comparisons; numerical answers can vary with TP size.

```bash
bash run_examples.sh "$MODEL" molecule
```

## Usage

For a custom description or a scientific question, run [code/inference.py](./code/inference.py)
from the same directory. `--tp-size` must match the local process count.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
torchrun --standalone --nproc-per-node="$TP_SIZE" code/inference.py "$MODEL" \
  --tp-size "$TP_SIZE" --molecule 'The molecule is acetic acid.'
torchrun --standalone --nproc-per-node="$TP_SIZE" code/inference.py "$MODEL" \
  --smiles 'CCO' --question 'Predict aqueous solubility (ESOL) as a number.'
```

Pair `--question` with one of `--dna`, `--rna`, `--protein` or `--smiles`.
Pass a single ASCII sequence without placeholders (DNA: up to 2,046 characters;
RNA and protein: up to 4,094). Sequence whitespace is removed. Use plain
SMILES with no embedded whitespace or trailing names (up to 500 atoms).
Isotope labels are rejected because the graph features do not encode them.
`--system` sets the task instructions. The CLI disables thinking and uses greedy decoding
(32 tokens by default; set `--max-new-tokens` to 1–512). If the answer does
not reach a stop token within the budget, the CLI fails instead of printing
a potentially truncated answer. Retry with a larger budget.
Use `--molecule` instead to generate SMILES from text.

For single-process CPU inference, use a large-memory host with BF16 support
and room for the full model. This is not the lightweight `check` command.

```bash
python code/inference.py "$MODEL" --device cpu --molecule 'The molecule is ethanol.'
```

### Python examples

From the repository root, run `export MODEL=/path/to/local/MKB-1.5` (or
`export MODEL=..` from the snapshot's `inference/` directory). Then run
`export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"` and start Python
with `CUDA_VISIBLE_DEVICES='' python`. The examples share one CPU model on
a large-memory host. The masked sequences illustrate input formatting only.

```python
import os
from pathlib import Path
import torch
from inference import load_model, science_input, understand

device = torch.device("cpu")
bundle, processor = load_model(Path(os.environ["MODEL"]), device)
tokenizer = processor.tokenizer
rna_marker, rna = science_input("rna", "N" * 32)
protein_marker, protein = science_input("protein", "X" * 32)
prompt = rna_marker + "\n" + protein_marker
inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    result = bundle(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask,
                    **rna, **protein, logits_to_keep=1, use_cache=False)
assert torch.isfinite(result.logits).all()
```

Each marker must stay intact: start, 64 consecutive pad tokens, end.
For two sequences of the **same** type, stack their tensors in marker order
instead of merging dictionaries. This example uses equal lengths; for
different lengths, right-pad IDs with the modality's pad ID and masks with zero.

```python
second_marker, second = science_input("rna", "N" * 32)
stacked = {key: torch.cat([rna[key], second[key]], dim=0) for key in rna}
pair = (rna_marker + "\n" + second_marker, stacked)
print(understand(bundle, tokenizer, "How many inputs are there?", pair, device, 64))
```

For text, `bundle.generate` returns prompt and answer IDs. Pass `input_ids`,
`attention_mask` and the scientific tensors. An aligned, all-zero
`mm_token_type_ids` tensor is also accepted. To intentionally
inspect an unfinished prefix, set `allow_partial=True`; do not score it as
a complete answer. For images, use a separate forward pass, including the
processor's visual token types. This example reads the first predicted token:

```python
from PIL import Image

content = [{"type": "image"}, {"type": "text", "text": "What color is the entire image? Answer with one color word."}]
prompt = processor.apply_chat_template([{"role": "user", "content": content}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
image = Image.new("RGB", (256, 256), "red")
inputs = processor(text=[prompt], images=[image], return_tensors="pt", return_mm_token_type_ids=True)
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    output = bundle(**inputs, logits_to_keep=1, use_cache=False)
print(tokenizer.decode(output.logits[0, -1].argmax().view(1).tolist()).strip())
```

Verify generated molecules independently.

## License

The [MKB-1.5 model weights](https://huggingface.co/sais-org/MKB-1.5) and inference code
are released under the [Apache License 2.0](./LICENSE), which permits research and
commercial use. Third-party components retain their respective licenses.
See [NOTICE](./NOTICE) and [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md).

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
