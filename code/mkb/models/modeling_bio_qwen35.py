from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from mkb.models.configuration_bio_qwen35 import BioQwen35Config
from mkb.registry.modality_router import ModalityRouter


class BioQwen35ForConditionalGeneration(nn.Module):
    accepts_loss_kwargs = False
    RUNTIME_AUDIT_MODES = frozenset({"full", "startup", "boundary"})

    def __init__(
        self,
        qwen: nn.Module,
        modality_router: ModalityRouter,
        bio_config: BioQwen35Config,
        *,
        runtime_audit_mode: str = "full",
        scientific_init: dict[str, object] | None = None,
        scientific_architecture: dict[str, object] | None = None,
        scientific_trainability: dict[str, object] | None = None,
        dp_process_group=None,
    ):
        super().__init__()
        if runtime_audit_mode not in self.RUNTIME_AUDIT_MODES:
            raise ValueError(
                "runtime_audit_mode must be one of "
                f"{sorted(self.RUNTIME_AUDIT_MODES)}, got {runtime_audit_mode!r}"
            )
        self.qwen = qwen
        self.modality_router = modality_router
        self.bio_config = bio_config
        self.config = qwen.config
        self.tp_size = int(getattr(qwen, "tp_size", getattr(qwen, "_tp_size", 1)) or 1)
        self._tp_size = self.tp_size
        self._last_loss_components: dict[str, float | torch.Tensor] = {}
        self._last_batch_fingerprint: int | None = None
        self.runtime_audit_mode = runtime_audit_mode
        self.scientific_init = scientific_init
        self.scientific_architecture = scientific_architecture
        self.scientific_trainability = scientific_trainability
        self.dp_process_group = dp_process_group
        self._runtime_startup_audit_complete = False
        self.qwen.eval()

    def _detailed_runtime_audit_enabled(self) -> bool:
        return self.runtime_audit_mode == "full" or (
            self.runtime_audit_mode == "startup"
            and not self._runtime_startup_audit_complete
        )

    def complete_runtime_startup_audit(self) -> None:
        if self.runtime_audit_mode == "startup":
            self._runtime_startup_audit_complete = True

    def last_loss_components(self) -> dict[str, float]:
        return {
            name: (
                float(value.item())
                if torch.is_tensor(value)
                else float(value)
            )
            for name, value in self._last_loss_components.items()
        }

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        self.qwen.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.qwen.eval()
        if mode:
            # GradientCheckpointingLayer gates recomputation on its own training
            # flag. Enable only those wrappers so the rest of frozen Qwen keeps
            # deterministic eval behavior.
            for module in self.qwen.modules():
                if bool(getattr(module, "gradient_checkpointing", False)):
                    module.training = True
        self.modality_router.train(mode)
        if (self.scientific_trainability or {}).get("mol", {}).get("frozen_eval"):
            encoder = self.modality_router.encoders["mol"]
            if not any(parameter.requires_grad for parameter in encoder.parameters()):
                encoder.eval()
            elif not any(parameter.requires_grad for parameter in encoder.gnn.parameters()):
                encoder.gnn.eval()
            elif (self.scientific_trainability or {}).get("mol", {}).get("gnn_trainable_layers"):
                # Only train the selected tail blocks. Keep atom embeddings,
                # frozen prefix blocks and their dropout/buffers in eval mode.
                count = self.scientific_trainability["mol"]["gnn_trainable_layers"]
                encoder.gnn.eval()
                for block in encoder.gnn.gnns[-count:]:
                    block.train(mode)
        # Opt-in staged adaptation: freezing weights alone does not disable
        # dropout. Preserve the historical non-staged training policy.
        for name in ("rna", "protein"):
            if not (self.scientific_trainability or {}).get(name, {}).get("frozen_eval"):
                continue
            for collection in ("encoders", "projectors", "decoders"):
                modules = getattr(self.modality_router, collection, {})
                if name in modules and not any(p.requires_grad for p in modules[name].parameters()):
                    modules[name].eval()
            if name == "protein" and name in self.modality_router.encoders:
                backbone = getattr(self.modality_router.encoders[name], "backbone", None)
                if backbone is not None and not any(p.requires_grad for p in backbone.parameters()):
                    backbone.eval()
        return self

    @staticmethod
    def _local_replicated(tensor, *, name: str):
        if not callable(getattr(tensor, "to_local", None)):
            return tensor, None
        placements = tuple(getattr(tensor, "placements", ()))
        replicated = tensor
        if any(type(placement).__name__ != "Replicate" for placement in placements):
            from torch.distributed.tensor import Replicate

            replicated = tensor.redistribute(
                placements=[Replicate() for _ in placements],
            )
        local = replicated.to_local()
        if local.shape != replicated.shape:
            raise RuntimeError(f"{name} could not be materialized as a replicated local tensor")
        return local, replicated

    @staticmethod
    def _restore_dtensor(local: torch.Tensor, template):
        if template is None:
            return local
        from torch.distributed.tensor import DTensor

        return DTensor.from_local(
            local,
            device_mesh=template.device_mesh,
            placements=template.placements,
            run_check=False,
        )

    def _assert_tp_batch_identity(self, fingerprint) -> None:
        if fingerprint is None or not self._detailed_runtime_audit_enabled():
            return
        value = fingerprint.reshape(-1)[:1]
        self._last_batch_fingerprint = int(value.item())
        if not dist.is_available() or not dist.is_initialized() or self.tp_size == 1:
            return
        mesh = getattr(self.qwen, "_device_mesh", None)
        if mesh is None:
            raise RuntimeError("TP batch audit requires Qwen's device mesh")
        try:
            tp_mesh = mesh["tp"]
        except (KeyError, RuntimeError):
            tp_mesh = mesh
        group = tp_mesh.get_group()
        gathered = [torch.zeros_like(value) for _ in range(dist.get_world_size(group))]
        dist.all_gather(gathered, value, group=group)
        fingerprints = [int(peer.item()) for peer in gathered]
        if len(set(fingerprints)) != 1:
            raise RuntimeError(f"TP peers received different batches: {fingerprints}")

    def _final_norm(self):
        model = getattr(self.qwen, "model", None)
        language_model = getattr(model, "language_model", None)
        return getattr(language_model, "norm", None)

    def _assert_mol_tp_input_identity(self, name: str, projected: torch.Tensor) -> None:
        # A batch fingerprint alone does not catch nondeterministic graph
        # reductions. TP peers must inject identical features, not merely read
        # identical sample IDs. In startup mode this check runs only until the
        # first optimizer step, alongside the existing batch/gradient audits.
        if (
            name != "mol"
            or self.tp_size == 1
            or not self._detailed_runtime_audit_enabled()
            or not dist.is_available()
            or not dist.is_initialized()
        ):
            return
        mesh = getattr(self.qwen, "_device_mesh", None)
        if mesh is None:
            raise RuntimeError("Mol TP input audit requires Qwen's device mesh")
        try:
            tp_mesh = mesh["tp"]
        except (KeyError, RuntimeError):
            tp_mesh = mesh
        group = tp_mesh.get_group()
        reference = projected.detach().clone()
        dist.broadcast(reference, src=dist.get_global_rank(group, 0), group=group)
        difference = (projected.detach() - reference).abs().max().float()
        dist.all_reduce(difference, op=dist.ReduceOp.MAX, group=group)
        if difference.item() != 0:
            raise RuntimeError(
                "Mol TP peers produced different scientific inputs "
                f"(max_abs_diff={difference.item()}); check graph reduction "
                "determinism, dropout RNG and component state before training"
            )

    def _synchronize_decoder_name(
        self,
        decoder_name: str | None,
        *,
        device: torch.device,
    ) -> str | None:
        """Make conditional decoder execution identical across DP ranks."""
        if (
            not self.training
            or self.dp_process_group is None
            or not dist.is_available()
            or not dist.is_initialized()
            or dist.get_world_size(self.dp_process_group) == 1
        ):
            return decoder_name

        names = tuple(self.modality_router.decoders)
        if not names:
            return decoder_name
        active = torch.zeros(len(names), dtype=torch.int32, device=device)
        if decoder_name is not None:
            active[names.index(decoder_name)] = 1
        dist.all_reduce(active, op=dist.ReduceOp.MAX, group=self.dp_process_group)
        enabled = active.nonzero(as_tuple=False).flatten().tolist()
        if len(enabled) > 1:
            raise RuntimeError(
                "different decoder branches are active in one DP microstep: "
                f"{[names[index] for index in enabled]}"
            )
        return names[enabled[0]] if enabled else None

    def _scale_dp_mean_loss(
        self,
        loss: torch.Tensor | None,
        *,
        local_valid_count: int,
        name: str,
    ) -> torch.Tensor | None:
        """Make DP's average of local mean gradients equal a global mean."""
        if local_valid_count < 0:
            raise ValueError(f"{name} valid count must be non-negative")
        if loss is None and local_valid_count:
            raise RuntimeError(
                f"{name} has {local_valid_count} valid targets but no local loss"
            )
        if (
            not self.training
            or self.dp_process_group is None
            or not dist.is_available()
            or not dist.is_initialized()
        ):
            return loss
        dp_world_size = dist.get_world_size(self.dp_process_group)
        if dp_world_size == 1:
            return loss

        device = loss.device if loss is not None else next(self.parameters()).device
        global_valid_count = torch.tensor(
            local_valid_count,
            dtype=torch.int64,
            device=device,
        )
        dist.all_reduce(
            global_valid_count,
            op=dist.ReduceOp.SUM,
            group=self.dp_process_group,
        )
        total = int(global_valid_count.item())
        if total == 0:
            return loss
        if loss is None:
            return None
        scale = local_valid_count * dp_world_size / total
        return loss * scale

    def checkpoint_owned_fqns(self) -> tuple[str, ...]:
        names = [
            f"modality_router.{name}"
            for name, _ in self.modality_router.named_parameters()
        ]
        names.extend(
            f"modality_router.{name}"
            for name, _ in self.modality_router.named_buffers()
        )
        return tuple(sorted(names))

    @torch.no_grad()
    def generate(self, input_ids, attention_mask=None, *, max_new_tokens=32, allow_partial=False,
                 mm_token_type_ids=None, **science):
        """Return prompt and answer IDs. Require EOS unless allow_partial=True."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.shape[1]:
            raise ValueError("generate expects a single non-empty prompt")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if mm_token_type_ids is not None and (
            mm_token_type_ids.shape != input_ids.shape or mm_token_type_ids.ne(0).any()
        ):
            raise ValueError("generate expects text token types only; use forward for images")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape or not attention_mask[0, -1]:
            raise ValueError("expected the prompt mask to end on a valid token")
        prompt = input_ids
        offset = int(attention_mask[0].ne(0).long().argmax().item())
        input_ids = input_ids[:, offset:]
        attention_mask = attention_mask[:, offset:]
        if not attention_mask.eq(1).all():
            raise ValueError("generate supports only unpadded or left-padded prompts")
        if any(not key.startswith(('dna_', 'rna_', 'protein_', 'mol_')) for key in science):
            raise ValueError("generate accepts only scientific inputs and max_new_tokens")
        eos = self.qwen.generation_config.eos_token_id
        stop_ids = {eos} if isinstance(eos, int) else set(eos)
        output = self(input_ids=input_ids, attention_mask=attention_mask, use_cache=True,
                      logits_to_keep=1, **science)
        tokens = [prompt]
        for step in range(max_new_tokens):
            logits, _ = self._local_replicated(output.logits, name="text logits")
            scores = logits[:, -1, :]
            next_token = scores.argmax(dim=-1, keepdim=True)
            next_token.masked_fill_(~torch.isfinite(scores).all(), -1)
            if self.tp_size > 1:
                peers = [torch.empty_like(next_token) for _ in range(self.tp_size)]
                dist.all_gather(peers, next_token, group=self.qwen._device_mesh.get_group('tp'))
                if not torch.cat(peers).eq(next_token).all():
                    raise RuntimeError("TP ranks disagree on the next text token")
            if next_token.item() < 0:
                raise FloatingPointError("non-finite text generation logits")
            tokens.append(next_token)
            if next_token.item() in stop_ids:
                break
            if step + 1 == max_new_tokens:
                if not allow_partial:
                    raise RuntimeError(f"text generation reached max_new_tokens={max_new_tokens} without EOS")
                break
            if output.past_key_values is None:
                raise RuntimeError("missing generation cache")
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((1, 1))], dim=1)
            output = self(input_ids=next_token, attention_mask=attention_mask,
                          position_ids=attention_mask.long().sum(dim=-1, keepdim=True) - 1,
                          past_key_values=output.past_key_values, use_cache=True, logits_to_keep=1)
        return torch.cat(tokens, dim=1)

    def _validate_science_inputs(self, input_ids, active, inputs, attention_mask=None):
        required = {f"{name}_{field}" for name in active for field in ("input_ids", "attention_mask")}
        if "mol" in active:
            required.update(("mol_edge_index", "mol_edge_attr", "mol_edge_index_all", "mol_batch_idx"))
        unexpected = inputs.keys() - required
        missing = {key for key in required if inputs.get(key) is None}
        if unexpected or missing:
            raise ValueError(f"Invalid science inputs: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        if input_ids is None:
            return
        for name in self.modality_router.modality_names:
            tokens = self.bio_config.bio_token_ids[name]
            markers = input_ids.eq(tokens['start']) | input_ids.eq(tokens['pad']) | input_ids.eq(tokens['end'])
            if name not in active:
                if markers.any():
                    raise ValueError(f"{name} placeholders require matching science inputs")
                continue
            pattern = input_ids.new_tensor([tokens['start']] + [tokens['pad']] * 64 + [tokens['end']])
            rows, columns = markers.nonzero(as_tuple=True)
            width = pattern.numel()
            if not rows.numel() or rows.numel() % width:
                raise ValueError(f"incomplete {name} placeholder")
            if (not rows[::width].eq(rows[width - 1::width]).all()
                    or not (columns[width - 1::width] - columns[::width]).eq(width - 1).all()
                    or not input_ids[rows, columns].view(-1, width).eq(pattern).all()):
                raise ValueError(f"expected contiguous {name} start, 64 pad tokens and end")
            if attention_mask is not None and (
                attention_mask.shape != input_ids.shape or not attention_mask[rows, columns].eq(1).all()
            ):
                raise ValueError(f"masked or misaligned {name} placeholder")

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        cache_position=None,
        use_cache=False,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=True,
        logits_to_keep=0,
        **modality_kwargs: Any,
    ):
        self._last_loss_components = {}
        self._assert_tp_batch_identity(modality_kwargs.pop("_batch_fingerprint", None))
        branch_decoder = modality_kwargs.pop("_decoder_name", ...)
        branch_has_text_labels = modality_kwargs.pop("_has_text_labels", ...)
        generation_decoder = modality_kwargs.pop("_generation_decoder", None)
        generation_max_new_tokens = modality_kwargs.pop(
            "_generation_max_new_tokens",
            None,
        )
        if (
            generation_decoder is not None
            and generation_decoder not in self.modality_router.decoders
        ):
            raise ValueError(f"unknown generation decoder {generation_decoder!r}")
        active = [
            name
            for name in self.modality_router.modality_names
            if modality_kwargs.get(f"{name}_input_ids") is not None
        ]
        if active and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("science microbatch cannot also contain native image/video")
        if not self.training and labels is None:
            prefill = past_key_values is None or past_key_values.get_seq_length() == 0
            if prefill or modality_kwargs:
                self._validate_science_inputs(input_ids, active, modality_kwargs, attention_mask)
        if branch_decoder is ...:
            decoder_names = [
                name
                for name in self.modality_router.decoders
                if (
                    modality_kwargs.get(f"{name}_labels") is not None
                    and bool(
                        (modality_kwargs[f"{name}_labels"] != -100).any().item()
                    )
                )
            ]
        else:
            if branch_decoder is not None and not isinstance(branch_decoder, str):
                raise TypeError("_decoder_name must be a string or None")
            if (
                branch_decoder is not None
                and branch_decoder not in self.modality_router.decoders
            ):
                raise ValueError(f"unknown decoder branch {branch_decoder!r}")
            decoder_names = [] if branch_decoder is None else [branch_decoder]
        decoder_names.extend(
            name
            for name in active
            if (
                name in self.modality_router.decoders
                and hasattr(self.modality_router.decoders[name], "compute_loss_from_hidden")
                and not hasattr(self.modality_router.decoders[name], "decode")
                and name not in decoder_names
            )
        )
        if (
            generation_decoder is not None
            and generation_decoder not in decoder_names
        ):
            decoder_names.append(generation_decoder)
        if len(decoder_names) > 1:
            raise ValueError(
                f"science microbatch must activate at most one decoder, got {decoder_names}"
            )
        decoder_name = decoder_names[0] if decoder_names else None
        decoder_name = self._synchronize_decoder_name(
            decoder_name,
            device=(
                input_ids.device
                if input_ids is not None
                else inputs_embeds.device
            ),
        )
        if branch_has_text_labels is ...:
            has_text_labels = labels is not None and bool(
                (labels != -100).any().item()
            )
        else:
            if not isinstance(branch_has_text_labels, bool):
                raise TypeError("_has_text_labels must be a bool")
            has_text_labels = branch_has_text_labels
        qwen_labels = labels if has_text_labels else None
        if (
            has_text_labels
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
        ):
            shifted_labels = torch.nn.functional.pad(
                labels, (0, 1), value=-100
            )[..., 1:]
            logits_to_keep = shifted_labels.ne(-100).nonzero()
            if logits_to_keep.numel() == 0:
                raise ValueError("text labels contain no causally supervised token")
        if (
            decoder_name is not None
            and not has_text_labels
            and isinstance(logits_to_keep, int)
            and logits_to_keep == 0
        ):
            logits_to_keep = 1
        common = {
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "labels": qwen_labels,
            "cache_position": cache_position,
            "use_cache": use_cache,
            "output_attentions": output_attentions,
            "output_hidden_states": output_hidden_states,
            "return_dict": return_dict,
            "logits_to_keep": logits_to_keep,
        }
        if not active:
            qwen_kwargs = dict(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                **common,
            )
        else:
            if input_ids is None:
                raise ValueError("science microbatch requires input_ids for placeholder scatter")

            if inputs_embeds is None:
                inputs_embeds = self.qwen.get_input_embeddings()(input_ids)
            local_embeds, dtensor_template = self._local_replicated(
                inputs_embeds,
                name="Qwen input embeddings",
            )
            local_embeds = local_embeds.clone()
            for name in active:
                modality_input_ids = modality_kwargs[f"{name}_input_ids"]
                modality_attention_mask = modality_kwargs.get(
                    f"{name}_attention_mask"
                )
                if modality_attention_mask is None:
                    raise ValueError(f"{name}_attention_mask is required")
                prefix = f"{name}_"
                excluded = {
                    f"{name}_input_ids",
                    f"{name}_attention_mask",
                    f"{name}_grid_thw",
                }
                encoder_kwargs = {
                    key[len(prefix):]: value
                    for key, value in modality_kwargs.items()
                    if key.startswith(prefix)
                    and key not in excluded
                    and not key.endswith("_labels")
                }
                projected = self.modality_router.encode_and_project(
                    name,
                    modality_input_ids,
                    modality_attention_mask,
                    **encoder_kwargs,
                )
                pad_id = self.bio_config.bio_token_ids[name]["pad"]
                mask = input_ids.eq(pad_id)
                if int(mask.sum()) != projected.shape[0]:
                    raise ValueError(
                        f"{name} placeholder count {int(mask.sum())} "
                        f"does not match projected rows {projected.shape[0]}"
                    )
                projected = projected.to(
                    device=local_embeds.device,
                    dtype=local_embeds.dtype,
                )
                self._assert_mol_tp_input_identity(name, projected)
                local_embeds = local_embeds.masked_scatter(
                    mask.unsqueeze(-1).expand_as(local_embeds),
                    projected,
                )
            inputs_embeds = self._restore_dtensor(local_embeds, dtensor_template)

            science_types = torch.zeros_like(input_ids)
            position_ids, _ = self.qwen.model.get_rope_index(
                input_ids=input_ids,
                image_grid_thw=None,
                video_grid_thw=None,
                attention_mask=attention_mask,
                mm_token_type_ids=science_types,
            )
            common["position_ids"] = position_ids
            qwen_kwargs = dict(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                pixel_values=None,
                pixel_values_videos=None,
                image_grid_thw=None,
                video_grid_thw=None,
                mm_token_type_ids=science_types,
                **common,
            )

        captured: dict[str, torch.Tensor] = {}
        hook = None
        if decoder_name is not None:
            if return_dict is False:
                raise ValueError("decoder training requires return_dict=True")
            final_norm = self._final_norm()
            if final_norm is not None:
                def capture_hidden(_module, _inputs, output):
                    captured["hidden"] = output

                hook = final_norm.register_forward_hook(capture_hidden)
        try:
            output = self.qwen(**qwen_kwargs)
        finally:
            if hook is not None:
                hook.remove()

        mol_objective_batch = self.training and "mol_labels" in modality_kwargs
        if decoder_name is None:
            if output.loss is not None:
                total_loss, _ = self._local_replicated(
                    output.loss,
                    name="Qwen total loss",
                )
                if mol_objective_batch:
                    text_valid_count = int(
                        torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
                        .ne(-100)
                        .sum()
                        .item()
                    )
                    total_loss = self._scale_dp_mean_loss(
                        total_loss,
                        local_valid_count=text_valid_count,
                        name="Mol text loss",
                    )
                if not bool(torch.isfinite(total_loss).all().item()):
                    raise FloatingPointError("Qwen3.5 total loss is non-finite")
                output.loss = total_loss
            return output

        hidden = captured.get("hidden")
        if hidden is None:
            hidden_states = getattr(output, "hidden_states", None)
            if hidden_states:
                hidden = hidden_states[-1]
        if hidden is None:
            raise RuntimeError("could not capture Qwen3.5 final hidden states for decoder loss")
        hidden, _ = self._local_replicated(hidden, name="Qwen final hidden states")
        decoder = self.modality_router.get_decoder(decoder_name)
        if generation_decoder is not None:
            if generation_decoder == "weather":
                weather_prediction = decoder.predict_from_hidden(
                    hidden,
                    input_ids=input_ids,
                    __weather_pad_id__=self.bio_config.bio_token_ids["weather"]["pad"],
                )
                if weather_prediction is None:
                    raise RuntimeError(
                        "weather decoder omitted its forecast prediction"
                    )
                if not bool(torch.isfinite(weather_prediction).all().item()):
                    raise FloatingPointError(
                        "weather decoder produced a non-finite forecast"
                    )
                output["weather_prediction"] = weather_prediction
                encoder = self.modality_router.encoders["weather"]
                if hasattr(encoder, "_step_cache"):
                    encoder._step_cache = {}
                return output
            if generation_decoder == "mol":
                if generation_max_new_tokens is None or generation_max_new_tokens < 1:
                    raise ValueError(
                        "independent decoder generation requires a positive "
                        "_generation_max_new_tokens"
                    )
                decoder_token_ids = decoder.generate_smiles(
                    hidden,
                    max_new_tokens=generation_max_new_tokens,
                    prompt_mask=attention_mask,
                )
                output["decoder_token_ids"] = decoder_token_ids
                output["decoder_generation_finished"] = decoder_token_ids.eq(
                    decoder.sep_id
                ).any(dim=1)
                output["decoder_output_size"] = decoder.output_size
                return output
            decoder_logits = decoder.decode(hidden[:, -1:, :])
            if not bool(torch.isfinite(decoder_logits).all().item()):
                raise FloatingPointError(
                    f"{generation_decoder} decoder produced non-finite generation logits"
                )
            output["decoder_logits"] = decoder_logits
            return output
        if hasattr(decoder, "compute_loss_from_hidden") and not hasattr(decoder, "decode"):
            decoder_loss, _ = decoder.compute_loss_from_hidden(
                hidden,
                input_ids=input_ids,
                **{f"__{decoder_name}_pad_id__": self.bio_config.bio_token_ids[decoder_name]["pad"]},
            )
            if decoder_loss is None:
                raise RuntimeError(f"{decoder_name} decoder omitted its regression loss")
        else:
            decoder_labels = modality_kwargs.get(f"{decoder_name}_labels")
            if decoder_labels is None:
                decoder_labels = torch.full(
                    (hidden.shape[0], 1),
                    -100,
                    dtype=torch.long,
                    device=hidden.device,
                )
            decoder_logits = decoder.decode(hidden, labels=decoder_labels)
            if (
                self._detailed_runtime_audit_enabled()
                and not bool(torch.isfinite(decoder_logits).all().item())
            ):
                raise FloatingPointError(
                    f"{decoder_name} decoder produced non-finite logits"
                )
            decoder_loss = decoder.compute_loss(decoder_logits, decoder_labels)
        if (
            self._detailed_runtime_audit_enabled()
            and not bool(torch.isfinite(decoder_loss).all().item())
        ):
            raise FloatingPointError(f"{decoder_name} decoder produced non-finite loss")

        text_loss = None
        if has_text_labels:
            if output.loss is None:
                raise RuntimeError("Qwen3.5 omitted text loss despite valid labels")
            text_loss, _ = self._local_replicated(output.loss, name="Qwen text loss")
        if mol_objective_batch:
            text_valid_count = (
                int(
                    torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
                    .ne(-100)
                    .sum()
                    .item()
                )
                if has_text_labels
                else 0
            )
            text_loss = self._scale_dp_mean_loss(
                text_loss,
                local_valid_count=text_valid_count,
                name="Mol text loss",
            )
            decoder_valid_count = int(decoder_labels.ne(-100).sum().item())
            decoder_loss = self._scale_dp_mean_loss(
                decoder_loss,
                local_valid_count=decoder_valid_count,
                name="Mol decoder loss",
            )
        total_loss = decoder_loss if text_loss is None else text_loss + decoder_loss
        if not bool(torch.isfinite(total_loss).all().item()):
            raise FloatingPointError(
                f"combined Qwen3.5/{decoder_name} loss is non-finite"
            )
        output.loss = total_loss
        if self._detailed_runtime_audit_enabled():
            self._last_loss_components = {
                "text": 0.0 if text_loss is None else float(text_loss.detach().item()),
                decoder_name: float(decoder_loss.detach().item()),
            }
        else:
            self._last_loss_components = {
                "text": 0.0 if text_loss is None else text_loss.detach(),
                decoder_name: decoder_loss.detach(),
            }
        return output
