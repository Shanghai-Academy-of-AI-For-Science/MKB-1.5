# Third-party licenses and acknowledgments

MKB-1.5 builds on [MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB).
The following notices apply to the inference code and the corresponding
[model snapshot](https://huggingface.co/sais-org/MKB-1.5). Paths beginning with
`code/` are relative to the inference package, bundled under `inference/` in the snapshot.

## Apache License 2.0

The following components are distributed under the [Apache License 2.0](./LICENSE):

- **[MKB](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB)** — scientific
  encoders, projectors, routing, and inference utilities adapted for MKB-1.5.
- **[Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B)** — the
  fine-tuned language and vision backbone, tokenizer, and processor files from the Qwen team.
- **[Transformers](https://github.com/huggingface/transformers/tree/378d2f61d3488107a7feff81151d8d50c6cef1dc)** —
  `code/mkb/models/modeling_qwen3_5_moe.py` contains a modified copy of the Qwen3.5 MoE
  implementation. The file header identifies the upstream revision and changes.
- **[Suiren](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB/blob/main/THIRD_PARTY_LICENSES.md)** —
  the molecular graph encoder code in `code/mkb/modalities/mol/graph_NN.py` and
  `org_mol2d.py`, and the corresponding weights in `science/router.safetensors`,
  are distributed under Apache-2.0 with the authors' permission. The PyG portions below retain their MIT terms.

## ESM-2 — MIT License

The protein encoder in `science/esm2/` is derived from Meta's
[ESM-2 t30 150M](https://huggingface.co/facebook/esm2_t30_150M_UR50D).
The [upstream license](https://github.com/facebookresearch/esm/blob/main/LICENSE) follows.

```text
MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## PyTorch Geometric — MIT License

The feature maps and graph conversion functions in `code/mkb/modalities/mol/org_mol2d.py`
are adapted from [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric/blob/2.7.0/torch_geometric/utils/smiles.py).

```text
Copyright (c) 2023 PyG Team <team@pyg.org>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Dependencies

Separately installed packages, including PyTorch, PyTorch Geometric, RDKit,
and Flash Linear Attention, retain their own licenses.
