"""Model-only config for the 359M Emotion Encoder / Probe release package.

This is a trimmed copy of the training config: only ModelConfig is kept so the
inference code has no training/accounting dependencies or machine paths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json


@dataclass
class ModelConfig:
    vocab_size: int = 32000
    hidden: int = 1024
    n_layers: int = 12
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 64
    ffn: int = 2816
    max_seq: int = 512
    tied_embed: bool = True
    rms_eps: float = 1e-5
    rope_base: float = 10000.0
    init_std: float = 0.02
    dropout: float = 0.0
    # Fields kept only so the copied model definition can construct the same
    # class signature as training; inference here does not use the injection
    # branches.
    cond_inject_at: int = 0
    cond_inject_scale: float = 1.0
    cond_inject_zero: bool = False
    cond_inject_layers: str = ""
    cond_inject_center: bool = False
    grad_ckpt: bool = False

    def __post_init__(self) -> None:
        assert self.hidden == self.n_heads * self.head_dim, (
            f"hidden({self.hidden}) != n_heads({self.n_heads}) * head_dim({self.head_dim})")

    @property
    def n_params(self) -> int:
        d, L, f = self.hidden, self.n_layers, self.ffn
        kv = self.n_kv_heads * self.head_dim
        attn = d * d + 2 * d * kv + d * d
        mlp = 3 * d * f
        norms = 2 * d + d
        per_layer = attn + mlp + norms
        return per_layer * L + self.vocab_size * d

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)

    @classmethod
    def from_json_file(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls(**json.load(fh))
