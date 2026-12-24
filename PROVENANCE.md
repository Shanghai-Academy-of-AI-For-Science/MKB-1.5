# MKB-1.5 (神珍1.5) — model and component provenance

**MKB-1.5** is an inference checkpoint, not an optimizer checkpoint. It combines the Qwen3.5-397B-A17B backbone with scientific modules for DNA, RNA, proteins and molecules.

| Inference components | Parameters |
|---|---:|
| Language and vision backbone | 396,802,360,816 |
| Scientific encoders, projectors and decoders | 325,790,673 |
| **Total** | **397,128,151,489** |

These are unique model parameters, excluding buffers and the optional `mtp.*` weights ignored by the reference runtime. The A17B label describes the backbone, not the number of parameters used by every scientific input.

| Location in the model snapshot | Contents |
|---|---|
| Root `config.json`, processor and tokenizer files | Local Qwen3.5 model configuration, chat template and visual preprocessing |
| `model.safetensors.index.json`, 62 root shards | Step 600 export with the shared language model and native visual components |
| `science/science.json` | Registration options, token IDs, source group digests and final router fingerprint |
| `science/esm2/` | Trained ESM-2 protein backbone and configuration, not a fresh download |
| `science/router.safetensors` | Remaining scientific components, excluding the separately stored molecular decoder and ESM-2 backbone |
| `science/mol-ema100.safetensors` | A2 epoch-100 EMA molecular decoder, 60,216,576 FP32 parameters |
| `inference/` | Standalone TP8 loader, components and dependency pins |
| `SHA256SUMS` | The 77 model, tokenizer, processor and science files; documentation and source code are not part of this weight checksum set |

The inference code registers reserved token slots in their original order. Do **not** resize or reinitialize the Step 600 embedding rows. Reserved names do not imply that the corresponding branches are present. The model is not an adapter for use on an arbitrary 397B checkpoint.

## Identity checks

| Object | SHA-256 |
|---|---|
| Step 600 snapshot receipt | `b83fe8fa58462412157e5fa1acde5f519afe97ed6ab1a72c1f0db787766dca71` |
| Evaluation index (historical) | `2314c6c95c0b4f9f99fce67b7acaf1e9ba1839ccb22c667168104956851f7cd3` |
| Distributed backbone index | `1652ef8b80cf9783353125ade0bd4785e120379c68da5d8279a0fc7f0f288e4a` |
| A2 EMA100 file | `760c16eadf86b837461c4fb70dbef0f1a48b289a253e3fee390f8c973d9b4c45` |
| Reconstructed scientific parameters and buffers | `a5391a299535c78749685c49c2b4a87a1f959ae5df1e7f50bd9a99f0e9c06c6e` |
| Weight checksum list | `12ea4beeef39318082365a932f096df32805b7b77d3c90bea1d9cc4ed44ee34e` |

The last two digests refer to different representations. The router digest covers 1,367 named tensors including buffers, sorted by name with shape and dtype metadata; the checksum list covers files as distributed.

The distributed index corrects only `metadata.total_size` to 806,795,857,888 bytes. The historical index retained the original backbone size even though the evaluated export stored 90 formerly FP32 tensors in BF16. The 2,924 tensor names, shard assignments and all 62 shard hashes are unchanged from the Step 600 evaluation export.

The backbone runtime consumes 1,371 tensors. As in the original implementation, it ignores 1,553 `mtp.*` tensors for the optional multi-token prediction branch. Do not assume MTP-assisted decoding was evaluated. The embedded ESM-2 directory is an encoder component, loaded as `EsmModel` by the router, not a standalone masked-language model.

## Upstream components

- [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B): language and visual backbone. The training configuration references revision `d4d64a22f02ce97ec70acfbce022e270937b88b4`. This identifier records configuration intent; the local snapshot was checked using file fingerprints.
- [Transformers](https://github.com/huggingface/transformers/tree/378d2f61d3488107a7feff81151d8d50c6cef1dc): the runtime uses the pinned revision and a project-specific Qwen MoE implementation.
- [ESM-2](https://github.com/facebookresearch/esm): protein backbone derived from `esm2_t30_150M_UR50D`.
- Suiren: molecular graph encoder lineage. See the [original MKB acknowledgments](https://github.com/Shanghai-Academy-of-AI-For-Science/MKB/blob/main/THIRD_PARTY_LICENSES.md) for background on the 8B implementation. The 8B distribution and its SAM-specific terms are not a license statement for this checkpoint.

No scientific training data, benchmark prompts, raw predictions, optimizer states, weather weights or SAM weights are bundled.
