"""
ModalityRouter: the central dispatch layer for all non-vision modalities.

Replaces the hard-coded if/elif branches in model forward() with a
generic loop over registered modalities.  Each modality registers its
encoder, projector, and optional decoder head once; the router handles
encode → project → scatter → dummy-gradient bookkeeping automatically.

Usage in model __init__:
    self.modality_router = ModalityRouter()
    self.modality_router.register_modality(
        "rna",
        encoder=RNAConvFormer(config),
        projector=Qwen3VLRNAProjector(config, llm_hidden),
        decoder=RNALMDecoder(llm_hidden),
        pad_token_ids=[rna_pad_id, dna_pad_id],
        is_image_like=True,
    )

Usage in model forward:
    active, image_like_grids = self.modality_router.scatter_all(
        input_ids, inputs_embeds, bio_token_ids, **kwargs
    )
"""

import logging
import os
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
from torch import Tensor

logger = logging.getLogger(__name__)


class ModalityRouter(nn.Module):
    """Dispatches modality inputs to their registered encoder + projector.

    Stores raw encoder/projector/decoder modules directly (not wrapped in
    BaseEncoder/BaseProjector) so that ``state_dict`` paths remain clean
    and backward-compatible with old checkpoints after key remapping.
    """

    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleDict()
        self.projectors = nn.ModuleDict()
        self.decoders = nn.ModuleDict()

        # Non-parameter metadata (not saved in state_dict)
        self._is_image_like: Dict[str, bool] = {}
        self._aliases: Dict[str, str] = {}  # alias → canonical name
        # Cached trainable flags — invalidated on register_modality()
        self._trainable_cache: Dict[str, Tuple[bool, bool]] = {}  # name → (enc, proj)

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_modality(
        self,
        name: str,
        encoder: Optional[nn.Module] = None,
        projector: Optional[nn.Module] = None,
        decoder: Optional[nn.Module] = None,
        is_image_like: bool = True,
        aliases: Optional[List[str]] = None,
    ):
        """Register a modality with its components.

        Args:
            name: Canonical modality name (e.g. "rna", "protein").
            encoder: The encoder nn.Module.  Called as
                     ``encoder(input_ids, attention_mask) → (latent, mask)``.
            projector: Projects encoder output to LLM hidden dim.
                       Called as ``projector(latent) → projected``.
            decoder: Optional decoder head (e.g. for sequence generation).
                     Must implement ``decode(hidden)``, ``compute_loss()``,
                     and ``logits_to_vocab_space()`` (see BaseDecoder).
            is_image_like: If True, this modality's grid_thw is concatenated
                           with image_grid_thw for RoPE (1D sequence modalities).
                           If False, treated as video-like (2D).
            aliases: Other modality names that share this encoder/projector
                     (e.g. ["dna"] for the RNA encoder that handles both).
        """
        if encoder is not None:
            self.encoders[name] = encoder
        if projector is not None:
            self.projectors[name] = projector
        if decoder is not None:
            self.decoders[name] = decoder
        self._is_image_like[name] = is_image_like
        self._trainable_cache.clear()
        if aliases:
            for alias in aliases:
                self._aliases[alias] = name
        logger.info(
            f"[ModalityRouter] Registered '{name}': "
            f"encoder={'yes' if encoder else 'no'}, "
            f"projector={'yes' if projector else 'no'}, "
            f"decoder={'yes' if decoder else 'no'}, "
            f"aliases={aliases or []}"
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def resolve(self, name: str) -> str:
        """Resolve an alias to its canonical modality name."""
        return self._aliases.get(name, name)

    @property
    def modality_names(self) -> List[str]:
        """All canonical modality names (not aliases)."""
        return list(self.encoders.keys())

    @property
    def all_names(self) -> List[str]:
        """All names including aliases."""
        return list(self.encoders.keys()) + list(self._aliases.keys())

    def has_encoder(self, name: str) -> bool:
        return self.resolve(name) in self.encoders

    def has_decoder(self, name: str) -> bool:
        return self.resolve(name) in self.decoders

    def get_decoder(self, name: str) -> Optional[nn.Module]:
        # nn.ModuleDict has no .get() — use explicit membership check.
        resolved = self.resolve(name)
        return self.decoders[resolved] if resolved in self.decoders else None

    def is_image_like(self, name: str) -> bool:
        return self._is_image_like.get(self.resolve(name), True)

    def clear_caches(self):
        """Clear cached trainable flags. Call after freeze policy changes."""
        self._trainable_cache.clear()

    # ------------------------------------------------------------------
    # Core: encode + project
    # ------------------------------------------------------------------

    def encode_and_project(
        self,
        name: str,
        input_ids: Tensor,
        attention_mask: Tensor,
        **extra_kwargs,
    ) -> Tensor:
        """Run encoder + projector for a modality.

        Args:
            name: Modality name (can be an alias).
            input_ids: [num_sequences, max_seq_len]
            attention_mask: [num_sequences, max_seq_len]
            **extra_kwargs: Additional keyword arguments passed to the encoder
                (e.g. edge_index, edge_attr for graph-based encoders).
                Ignored by sequence-based encoders (RNA, protein).

        Returns:
            Flat projected embeddings [total_tokens, D_llm] ready for
            masked_scatter into the LLM input embeddings.
        """
        actual = self.resolve(name)
        encoder = self.encoders[actual]

        # Frozen encoders: skip autograd graph to avoid wasting memory
        # and backward compute (e.g. ESM3's 48 transformer layers).
        # Projector still gets gradients via the LLM backward path.
        if actual not in self._trainable_cache:
            self._trainable_cache[actual] = (
                any(p.requires_grad for p in encoder.parameters()),
                actual in self.projectors and any(
                    p.requires_grad for p in self.projectors[actual].parameters()
                ),
            )
        has_trainable_enc = self._trainable_cache[actual][0]

        if has_trainable_enc:
            latent, _ = encoder(input_ids, attention_mask, **extra_kwargs)  # [B, K, D_enc]
        else:
            with torch.no_grad():
                latent, _ = encoder(input_ids, attention_mask, **extra_kwargs)
            latent = latent.detach()

        if actual in self.projectors:
            projected = self.projectors[actual](latent)  # [B, K, D_llm]
        else:
            projected = latent

        if not torch.isfinite(projected).all():
            raise FloatingPointError(
                f"Modality '{name}' encoder/projector produced non-finite features"
            )

        return projected.reshape(-1, projected.shape[-1])  # [B*K, D_llm]

    # ------------------------------------------------------------------
    # High-level: scatter all modalities into input embeddings
    # ------------------------------------------------------------------

    def scatter_all(
        self,
        input_ids: Tensor,
        inputs_embeds: Tensor,
        bio_token_ids: Dict,
        **kwargs,
    ) -> Tuple[Tensor, Set[str], Optional[Tensor], Dict[str, Tensor]]:
        """Scatter all active modality embeddings into the LLM input.

        Looks up ``{name}_input_ids`` in kwargs for each registered
        modality.  If present, encodes, projects, and scatters the
        embeddings into the corresponding pad-token positions.

        Args:
            input_ids: [B, L] token IDs.
            inputs_embeds: [B, L, D] embeddings (modified in-place).
            bio_token_ids: Dict from config, e.g.
                ``{"rna": {"pad": 151900}, "dna": {"pad": 151903}, ...}``
            **kwargs: Must contain ``{name}_input_ids``,
                      ``{name}_attention_mask``, ``{name}_grid_thw`` for
                      each active modality.

        Returns:
            inputs_embeds: Updated embeddings.
            active_modalities: Set of canonical modality names that were active.
            image_mask: Combined 3D mask of all scattered positions (for
                        deepstack / visual_pos_masks).
            image_like_grids: ``{modality_name -> grid_thw}`` for RoPE.
                Returned as a dict (rather than a list) so callers can
                reorder grids in text-appearance order before feeding
                ``get_rope_index_3`` — see
                :func:`qwenvl.data.rope2d._reorder_image_like_grids_by_text_pos`.
        """
        # First-step diagnostic: log this rank's modality_names.  All ranks
        # must share the same registration order for the dummy-forward
        # synchronisation to keep CUDA kernel sequences aligned across ranks.
        # If you see different lists across ranks, the from_pretrained /
        # config-construction path produced inconsistent state.
        if self.training and not getattr(self, "_modality_names_logged", False):
            logger.info(
                "[ModalityRouter] modality_names on this rank: %s",
                list(self.modality_names),
            )
            self._modality_names_logged = True

        active_modalities: Set[str] = set()
        sync_touched_modalities: Set[str] = set()
        image_mask: Optional[Tensor] = None
        image_like_grids: Dict[str, Tensor] = {}
        for mod_name in self.modality_names:
            mod_input_ids = kwargs.get(f"{mod_name}_input_ids")
            if mod_input_ids is not None:
                # ── Real forward: encode + project + scatter ──
                mod_attn_mask = kwargs.get(f"{mod_name}_attention_mask")
                mod_grid_thw = kwargs.get(f"{mod_name}_grid_thw")

                active_modalities.add(mod_name)
                sync_touched_modalities.add(mod_name)

                # Collect extra kwargs for this modality (e.g. mol_edge_index → edge_index)
                # Skip standard fields (input_ids, attention_mask, grid_thw) and labels
                _standard = {f"{mod_name}_input_ids", f"{mod_name}_attention_mask", f"{mod_name}_grid_thw"}
                _prefix = f"{mod_name}_"
                extra_kwargs = {
                    k[len(_prefix):]: v for k, v in kwargs.items()
                    if k.startswith(_prefix) and k not in _standard and not k.endswith("_labels")
                }

                # Encode + project → flat [total_tokens, D_llm]
                embeds = self.encode_and_project(mod_name, mod_input_ids, mod_attn_mask, **extra_kwargs)
                embeds = embeds.to(inputs_embeds.device, inputs_embeds.dtype)

                # Build scatter mask from all pad tokens for this modality
                # (includes aliases, e.g. both rna_pad and dna_pad)
                pad_ids = self._collect_pad_ids(mod_name, bio_token_ids)
                if pad_ids and input_ids is not None:
                    mask = torch.zeros(
                        input_ids.shape, dtype=torch.bool, device=input_ids.device
                    )
                    for pid in pad_ids:
                        mask = mask | (input_ids == pid)

                    mask_3d = mask.unsqueeze(-1).expand_as(inputs_embeds)
                    n_mask = mask.sum()
                    n_embeds = embeds.shape[0]
                    if n_mask != n_embeds:
                        raise ValueError(
                            f"Modality '{mod_name}': pad tokens ({n_mask}) != "
                            f"encoder features ({n_embeds})"
                        )

                    # Per-sample sanity: each sample's pad-token count must
                    # be a multiple of K (the per-sequence latent count) so
                    # that pad blocks line up with encoder rows 1:1.  Catches
                    # silent collator/processor errors that the global count
                    # check above would let through (e.g. swapped sequences
                    # between samples when K is identical).
                    if mod_grid_thw is not None and mod_grid_thw.numel() > 0:
                        per_seq_pads = (
                            mod_grid_thw[:, 0] * mod_grid_thw[:, 1] * mod_grid_thw[:, 2]
                        )
                        K = int(per_seq_pads[0].item())
                        if K > 0 and not torch.all(per_seq_pads == K):
                            raise ValueError(
                                f"Modality '{mod_name}': non-uniform per-sequence "
                                f"latent count {per_seq_pads.tolist()} not yet "
                                f"supported by scatter_all"
                            )
                        per_sample_pads = mask.sum(dim=-1)
                        if K > 0 and not torch.all(per_sample_pads % K == 0):
                            raise ValueError(
                                f"Modality '{mod_name}': per-sample pad-token "
                                f"count {per_sample_pads.tolist()} not divisible "
                                f"by K={K} (a sample's pad-block count is wrong)"
                            )

                    inputs_embeds = inputs_embeds.masked_scatter(mask_3d, embeds)

                    if image_mask is None:
                        image_mask = mask_3d
                    else:
                        image_mask = image_mask | mask_3d

                # Collect grid_thw for RoPE (image-like modalities only)
                if mod_grid_thw is not None and self._is_image_like.get(mod_name, True):
                    image_like_grids[mod_name] = mod_grid_thw

            elif self.training:
                # ── Dummy forward at SAME graph position ──
                # Ensures trainable encoder/projector params enter the backward
                # graph at the same topological position as the real forward,
                # preventing DeepSpeed ZeRO-2 all-reduce ordering mismatches.
                #
                # ``QWENVL_DISABLE_DUMMY_FORWARD=1`` opts out (diagnostic).
                # Use when you suspect dummy forward is corrupting encoder
                # state (BatchNorm running stats / dropout RNG / cached
                # buffers) — the protection then falls back to whatever
                # ``ddp_find_unused_parameters`` does.
                import os as _os
                if _os.environ.get("QWENVL_DISABLE_DUMMY_FORWARD", "0") != "1":
                    dummy = self._dummy_for_modality(mod_name, inputs_embeds)
                    if dummy is not None:
                        inputs_embeds = inputs_embeds + dummy
                        sync_touched_modalities.add(mod_name)

        # ── Belt-and-suspenders: also dummy-touch every TRAINABLE modality
        # whose params were not touched by either the real path or the inline
        # dummy path above.  Do not key this off active_modalities alone:
        # inactive modalities already got their sync dummy inside the loop,
        # and running a second dummy branch on only those ranks changes the
        # backward graph again.
        import os as _os2
        if self.training and _os2.environ.get("QWENVL_DISABLE_DUMMY_FORWARD", "0") != "1":
            for mod_name in self.modality_names:
                if mod_name in sync_touched_modalities:
                    continue
                dummy = self._dummy_for_modality(mod_name, inputs_embeds)
                if dummy is not None:
                    inputs_embeds = inputs_embeds + dummy
                    sync_touched_modalities.add(mod_name)

        return inputs_embeds, active_modalities, image_mask, image_like_grids

    def _collect_pad_ids(
        self, canonical_name: str, bio_token_ids: Dict
    ) -> List[int]:
        """Collect all pad token IDs for a canonical modality + its aliases."""
        pad_ids = []
        # Canonical pad token
        mod_ids = bio_token_ids.get(canonical_name, {})
        if "pad" in mod_ids:
            pad_ids.append(mod_ids["pad"])
        # Alias pad tokens (e.g. dna_pad for rna encoder)
        for alias, target in self._aliases.items():
            if target == canonical_name:
                alias_ids = bio_token_ids.get(alias, {})
                if "pad" in alias_ids:
                    pad_ids.append(alias_ids["pad"])
        return pad_ids

    # ------------------------------------------------------------------
    # Inline dummy forward for inactive modalities
    # ------------------------------------------------------------------

    def _dummy_for_modality(
        self, name: str, inputs_embeds: Tensor,
    ) -> Optional[Tensor]:
        """Lightweight dummy forward for an inactive modality's encoder/projector.

        Returns a zero-weighted scalar connected to the modality's trainable
        encoder/projector params, so that DeepSpeed's per-parameter backward
        hooks fire at the **same graph position** as the real forward path.

        Must be called inside the ``scatter_all`` loop at the same iteration
        where the real ``encode_and_project`` + ``masked_scatter`` would run.
        This ensures backward-graph topology is identical across all ranks,
        regardless of which ranks have this modality active.

        Returns None if neither encoder nor projector is trainable.
        """
        actual = self.resolve(name)

        if actual not in self._trainable_cache:
            self._trainable_cache[actual] = (
                actual in self.encoders and any(
                    p.requires_grad for p in self.encoders[actual].parameters()
                ),
                actual in self.projectors and any(
                    p.requires_grad for p in self.projectors[actual].parameters()
                ),
            )
        has_trainable_enc, has_trainable_proj = self._trainable_cache[actual]

        # Diagnostic (printed once per rank per modality): exactly which
        # modalities go down the dummy path on each rank, and whether their
        # trainable-cache says enc/proj have any requires_grad params.  When
        # ZeRO-2 hangs at allreduce on bucket size ~150M-300M, this is the
        # ground truth for "did the dummy path even run".
        if not getattr(self, "_dummy_log_done", None):
            self._dummy_log_done = set()
        if actual not in self._dummy_log_done:
            self._dummy_log_done.add(actual)
            try:
                rank = (
                    torch.distributed.get_rank()
                    if torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                    else 0
                )
            except Exception:
                rank = 0
            n_enc = sum(p.numel() for p in self.encoders[actual].parameters()
                        if actual in self.encoders) if actual in self.encoders else 0
            n_enc_grad = sum(p.numel() for p in self.encoders[actual].parameters()
                             if actual in self.encoders and p.requires_grad) if actual in self.encoders else 0
            logger.warning(
                "[DummyProbe] rank=%s mod=%s has_trainable_enc=%s has_trainable_proj=%s "
                "enc_params_total=%s enc_params_requires_grad=%s will_return_none=%s",
                rank, actual, has_trainable_enc, has_trainable_proj,
                n_enc, n_enc_grad, not (has_trainable_enc or has_trainable_proj),
            )

        if not (has_trainable_enc or has_trainable_proj):
            return None

        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        dummy = None

        # --- Encoder dummy ---
        if has_trainable_enc:
            encoder = self.encoders[actual]
            dummy_covers_trainable = False
            # Use lightweight dummy_forward if available (skips frozen backbone)
            if hasattr(encoder, "dummy_forward"):
                dummy_latent, _ = encoder.dummy_forward(device, dtype)
                dummy_latent = dummy_latent.to(dtype=dtype)
                dummy_covers_trainable = bool(
                    getattr(encoder, "dummy_forward_covers_trainable_params", False)
                )
            else:
                dummy_ids = torch.zeros(1, 16, dtype=torch.long, device=device)
                dummy_mask = torch.ones(1, 16, dtype=torch.long, device=device)
                dummy_latent, _ = encoder(dummy_ids, dummy_mask)
                dummy_latent = dummy_latent.to(dtype=dtype)

            # Safety net: ensure ALL trainable encoder params are connected
            # to the backward graph.  dummy_forward / internal dummy paths may
            # skip sub-modules (e.g. frozen GNN that was later unfrozen by
            # freeze_policy).  Adding sum(params)*0 guarantees every
            # requires_grad param gets a gradient, preventing ZeRO-2 deadlock.
            if not dummy_covers_trainable:
                all_enc_trainable = [p for p in encoder.parameters() if p.requires_grad]
                if all_enc_trainable:
                    param_sum = sum(p.sum() for p in all_enc_trainable) * 0
                    dummy_latent = dummy_latent + param_sum
        else:
            dummy_latent = None

        # --- Projector dummy ---
        if has_trainable_proj:
            projector = self.projectors[actual]
            if dummy_latent is None:
                in_dim = self._infer_projector_input_dim(projector)
                dummy_latent = torch.zeros(
                    1, 1, in_dim, device=device, dtype=dtype,
                    requires_grad=True,
                )
            dummy_proj = projector(dummy_latent)
            d = dummy_proj.sum() * 0
            dummy = d if dummy is None else dummy + d
        elif dummy_latent is not None:
            d = dummy_latent.sum() * 0
            dummy = d if dummy is None else dummy + d

        return dummy

    # ------------------------------------------------------------------
    # DeepSpeed / DDP: gradient sync (DEPRECATED — now handled inline)
    # ------------------------------------------------------------------

    def ensure_gradient_sync(
        self,
        _active_modalities: Set[str],
        inputs_embeds: Tensor,
    ) -> Tensor:
        """DEPRECATED: encoder/projector gradient sync is now handled inline
        in ``scatter_all()`` via ``_dummy_for_modality()``.

        Kept as a no-op for backward compatibility with external callers.
        """
        return inputs_embeds

    @staticmethod
    def _infer_projector_input_dim(projector: nn.Module) -> int:
        """Infer the input dimension of a projector module."""
        # Try common patterns: .norm, .linear_fc1, first child Linear/LayerNorm
        if hasattr(projector, "norm") and hasattr(projector.norm, "normalized_shape"):
            return projector.norm.normalized_shape[0]
        if hasattr(projector, "linear_fc1"):
            return projector.linear_fc1.in_features
        # Fallback: walk children
        for child in projector.modules():
            if isinstance(child, nn.Linear):
                return child.in_features
            if isinstance(child, nn.LayerNorm) and hasattr(child, "normalized_shape"):
                return child.normalized_shape[0]
        raise RuntimeError(
            f"Cannot infer input dim for projector {projector.__class__.__name__}"
        )

    # ------------------------------------------------------------------
    # Loss: generic decoder loss computation
    # ------------------------------------------------------------------

    @staticmethod
    def _collect_extras(name: str, kwargs: Dict) -> Dict:
        """Pick up modality-specific extras from kwargs (``{name}_*``).

        Excludes the standard ``_input_ids`` / ``_attention_mask`` /
        ``_grid_thw`` encoder fields and the ``_labels`` field — those are
        handled separately by the encoder/projector pipeline and the loss
        loop. Whatever remains (e.g. ``med_seg_pixel_values_sam3``,
        ``med_seg_input_boxes``, ``med_seg_user_text_mask``,
        ``med_seg_targets``) is passed straight through to
        ``decoder.decode`` / ``decoder.compute_loss`` with the modality
        prefix stripped.
        """
        prefix = f"{name}_"
        skip_suffixes = ("_input_ids", "_attention_mask", "_grid_thw", "_labels")
        extras = {}
        for k, v in kwargs.items():
            if not k.startswith(prefix):
                continue
            if any(k.endswith(s) for s in skip_suffixes):
                continue
            extras[k[len(prefix):]] = v
        return extras

    def compute_decoder_losses(
        self,
        hidden_states: Tensor,
        **kwargs,
    ) -> Tuple[Optional[Tensor], Dict[str, float]]:
        """Compute loss for all registered decoder heads.

        Standard decoders (RNA / Protein / Mol / DNA) run the EXACT same
        forward operations on every rank: ``decode(hidden_states)`` →
        ``compute_loss(logits, labels)``. When a decoder has no real
        labels, synthetic all-ignore labels are used so that
        ``cross_entropy`` still executes (returning 0). This ensures
        identical CUDA kernel sequences across ranks, preventing DeepSpeed
        ZeRO-2 ``overlap_comm`` bucket-ordering deadlocks.

        Decoders requiring extra per-batch tensors (e.g. SAM3 med_seg needs
        ``pixel_values_sam3 / input_boxes / user_text_mask / targets``)
        declare a class attribute ``REQUIRES_EXTRAS = True`` and an
        ``is_active(extras)`` static/classmethod. Those decoders are
        SKIPPED on ranks that do not have the required extras (no real
        input → no useful dummy forward through a 0.5 B-param SAM3); the
        gradient sync responsibility falls on the data sampler (mix-batch
        all ranks see the modality together) or DeepSpeed ZeRO-3.

        Returns:
            total_loss: Sum of all decoder losses, or None.
            loss_dict: Per-decoder loss values for logging.
        """
        total_loss = None
        loss_dict: Dict[str, float] = {}

        for name in self.decoders:
            has_trainable = any(
                p.requires_grad for p in self.decoders[name].parameters()
            )
            if not has_trainable:
                continue

            decoder = self.decoders[name]

            # Regression-style decoder (e.g. weather): owns its own activeness
            # via internal cache (encoder._step_cache) and returns a scalar
            # loss directly.  No CE / synthetic labels involved.  Detected by
            # the absence of ``decode`` — CE-style decoders implement both
            # ``decode`` and ``compute_loss``; regression decoders only
            # implement ``compute_loss_from_hidden``.
            if (
                hasattr(decoder, "compute_loss_from_hidden")
                and not hasattr(decoder, "decode")
            ):
                loss, log_val = decoder.compute_loss_from_hidden(
                    hidden_states, **kwargs,
                )
                if loss is None:
                    continue
                if log_val is not None:
                    loss_dict[name] = log_val
                total_loss = loss if total_loss is None else total_loss + loss
                continue

            # ── Decoders that need per-batch extras (e.g. med_seg / SAM3) ──
            # SAM3 cannot synthesize a meaningful zero-cost dummy forward —
            # its image branch needs real pixels — so we skip the decoder
            # entirely on ranks where the extras are absent. The decoder's
            # own ``is_active(extras)`` decides whether real data is in this
            # batch.
            if bool(getattr(decoder, "REQUIRES_EXTRAS", False)):
                extras = self._collect_extras(name, kwargs)
                labels = kwargs.get(f"{name}_labels")
                is_active_fn = getattr(decoder, "is_active", None)
                is_active = bool(is_active_fn(extras)) if callable(is_active_fn) \
                    else (labels is not None)
                if not is_active:
                    dummy_loss_fn = getattr(decoder, "dummy_loss", None)
                    if callable(dummy_loss_fn):
                        loss = dummy_loss_fn(hidden_states, **extras)
                        scale = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
                        scaled_loss = loss * scale
                        total_loss = scaled_loss if total_loss is None else total_loss + scaled_loss
                    continue
                outputs = decoder.decode(hidden_states, **extras)
                loss = decoder.compute_loss(outputs, labels, **extras)
                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    if os.environ.get("QWENVL_RAISE_ON_NAN", "0") == "1":
                        raise RuntimeError(
                            f"NaN/Inf in '{name}' decoder loss before aggregation. "
                            "Set QWENVL_RAISE_ON_NAN=0 to fall back to nan_to_num clamping."
                        )
                    logger.warning(
                        f"[ModalityRouter] NaN/Inf in '{name}' decoder loss; "
                        "scrubbing to 0 to keep training alive."
                    )
                    loss = torch.nan_to_num(loss, nan=0.0, posinf=0.0, neginf=0.0)
                loss_dict[name] = loss.detach().item()
                total_loss = loss if total_loss is None else total_loss + loss
                continue

            labels = kwargs.get(f"{name}_labels")

            # Determine if this decoder is truly active on this rank
            is_active = labels is not None and (labels != -100).any()

            if not is_active:
                # Build dummy labels so cross_entropy still executes the
                # same CUDA kernels as the active path.
                labels = torch.full(
                    hidden_states.shape[:2],
                    -100,
                    dtype=torch.long,
                    device=hidden_states.device,
                )
                if labels.shape[-1] > 1:
                    labels[0, 1] = 0

            # Always run EXACTLY the same ops on every rank: decode → loss → scale.
            # The scale factor is 1.0 (active) or 0.0 (inactive).  Using
            # multiplication by a *tensor* (not Python branching) ensures the
            # backward graph topology is identical across all ranks — critical
            # for DeepSpeed ZeRO-2 overlap_comm bucket ordering.
            #
            # ``labels`` is passed through so AR decoders (e.g. MolARDecoder)
            # can build teacher-forcing input embeddings.  Linear-head decoders
            # ignore the kwarg.  On inactive ranks ``labels`` is the synthetic
            # all-``-100`` tensor created above, so the AR decoder still runs
            # the same ops without leaking any real signal.
            logits = decoder.decode(hidden_states, labels=labels)

            # Guard against NaN/Inf in decoder logits
            if torch.isnan(logits).any() or torch.isinf(logits).any():
                logger.warning(
                    f"[ModalityRouter] NaN/Inf in '{name}' decoder logits! "
                    f"shape={logits.shape}, nan={torch.isnan(logits).sum()}"
                )
                logits = torch.nan_to_num(logits, nan=0.0, posinf=1e4, neginf=-1e4)

            loss = decoder.compute_loss(logits, labels)

            scale = torch.tensor(
                1.0 if is_active else 0.0,
                device=loss.device, dtype=loss.dtype,
            )
            scaled_loss = loss * scale

            if is_active:
                loss_dict[name] = loss.detach().item()
            total_loss = scaled_loss if total_loss is None else total_loss + scaled_loss

        return total_loss, loss_dict
