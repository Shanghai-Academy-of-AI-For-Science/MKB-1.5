from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping


QWEN35_MODEL_ID = "Qwen/Qwen3.5-397B-A17B"
QWEN35_MODEL_REVISION = "d4d64a22f02ce97ec70acfbce022e270937b88b4"
QWEN35_TRANSFORMERS_REVISION = "378d2f61d3488107a7feff81151d8d50c6cef1dc"
QWEN35_FULL_ATTENTION_TP_PLAN = {
    "layers.*.self_attn.q_proj": "colwise_gather_output",
    "layers.*.self_attn.k_proj": "colwise_gather_output",
    "layers.*.self_attn.v_proj": "colwise_gather_output",
    "layers.*.self_attn.o_proj": "rowwise_split_input",
}


def configure_qwen35_tp_plan(config: Any, tp_size: int) -> dict[str, str]:
    if tp_size < 1:
        raise ValueError("tp_size must be positive")

    text_config = config.text_config
    num_attention_heads = int(text_config.num_attention_heads)
    num_key_value_heads = int(text_config.num_key_value_heads)
    if num_attention_heads % tp_size:
        raise ValueError(
            f"Qwen3.5 attention heads ({num_attention_heads}) must be divisible "
            f"by TP size ({tp_size})"
        )

    plan = dict(text_config.base_model_tp_plan)
    if num_key_value_heads % tp_size:
        missing = set(QWEN35_FULL_ATTENTION_TP_PLAN) - set(plan)
        if missing:
            raise RuntimeError(
                f"Qwen3.5 base TP plan is missing rules: {sorted(missing)}"
            )
        plan.update(QWEN35_FULL_ATTENTION_TP_PLAN)
        text_config.base_model_tp_plan = plan
    return plan


def validate_qwen35_full_attention_tp(model: Any) -> int:
    checked = 0
    mismatches = []
    for module_name, module in model.named_modules():
        if not module_name.endswith("self_attn"):
            continue
        if not all(
            hasattr(module, name)
            for name in ("q_proj", "k_proj", "v_proj", "o_proj")
        ):
            continue
        checked += 1
        for projection_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            key = f"layers.*.self_attn.{projection_name}"
            expected = QWEN35_FULL_ATTENTION_TP_PLAN[key]
            actual = getattr(getattr(module, projection_name), "_hf_tp_plan", None)
            if actual != expected:
                mismatches.append(
                    f"{module_name}.{projection_name}: expected {expected}, found {actual}"
                )
    if not checked:
        raise RuntimeError("Qwen3.5 TP validation found no full-attention modules")
    if mismatches:
        raise RuntimeError(
            "Qwen3.5 full-attention TP plan mismatch: " + "; ".join(mismatches)
        )
    return checked


@dataclass(frozen=True)
class BioQwen35Config:
    base_model_id: str = QWEN35_MODEL_ID
    base_model_revision: str = QWEN35_MODEL_REVISION
    processor_revision: str = QWEN35_MODEL_REVISION
    bio_token_ids: dict[str, dict[str, int]] = field(default_factory=dict)
    bio_token_fingerprint: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "BioQwen35Config":
        expected = {
            "base_model_id",
            "base_model_revision",
            "processor_revision",
            "bio_token_ids",
            "bio_token_fingerprint",
        }
        if set(raw) != expected:
            raise ValueError(f"BioQwen35Config fields differ: {sorted(set(raw) ^ expected)}")
        token_ids = raw["bio_token_ids"]
        if not isinstance(token_ids, Mapping):
            raise TypeError("bio_token_ids must be a mapping")
        normalized = {
            str(name): {str(role): int(token_id) for role, token_id in roles.items()}
            for name, roles in token_ids.items()
        }
        return cls(
            base_model_id=str(raw["base_model_id"]),
            base_model_revision=str(raw["base_model_revision"]),
            processor_revision=str(raw["processor_revision"]),
            bio_token_ids=normalized,
            bio_token_fingerprint=str(raw["bio_token_fingerprint"]),
        )
