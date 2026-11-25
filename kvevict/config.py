"""Configuration, seeding and budget accounting (report sections 6, 11.3, 11.3c).

Canonical budget unit = token positions of the shared-mask implementation.
Slots and bytes are derived only for reporting / matching per-head baselines.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class GenCfg:
    temperature: float = 0.6        # R1-Distill recommended
    top_p: float = 0.95
    max_new_tokens: int = 4096
    batch_size: int = 64            # A100-80GB: 64-128 at 1.5B; 40GB: ~32-48
    rebuild_drop_frac: float = 0.125  # drop finished rows once this fraction of the batch is done
    debug_checks: bool = False      # per-step budget/mask assertions (tests only; slow)


@dataclass
class EvictCfg:
    method: str = "fullkv"
    B_gen: Optional[int] = None     # generated-cache budget in token positions (None = unlimited)
    params: dict = field(default_factory=dict)

    def tag(self) -> str:
        """Short, unique cell id: method, budget and a hash of all parameters (also stored in each record)."""
        b = "inf" if self.B_gen is None else str(self.B_gen)
        if not self.params:
            return f"{self.method}_B{b}"
        # sort_keys makes the hash independent of dict insertion order, so the same
        # configuration always maps to the same result file (enables resume).
        h = hashlib.sha1(json.dumps(self.params, sort_keys=True, default=str).encode()).hexdigest()[:8]
        return f"{self.method}_B{b}_{h}"


def stable_int(*parts: Any, bits: int = 62) -> int:
    """Deterministic seed from (global_seed, problem_id, seed_idx, ...)."""
    # Python's built-in hash() is salted per process; SHA-256 gives the same seed
    # on every machine / Colab session, which keeps runs reproducible and shardable.
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h, 16) % (1 << bits)


def model_geometry(model) -> dict:
    """Read KV-cache geometry from the HF config (used for memory accounting)."""
    c = model.config
    L = c.num_hidden_layers                                        # transformer layers (28)
    Hkv = getattr(c, "num_key_value_heads", c.num_attention_heads)  # GQA KV heads (2)
    Hq = c.num_attention_heads                                     # query heads (12)
    d = getattr(c, "head_dim", None) or c.hidden_size // Hq        # head dimension (128)
    b = next(model.parameters()).element_size()                    # bytes per element (BF16 = 2)
    # One cached token position stores a Key AND a Value vector in every layer and
    # KV head: 2 * L * Hkv * d * b bytes (= 28,672 B = 28.0 KiB for R1-Distill-1.5B).
    return dict(L=L, Hkv=Hkv, Hq=Hq, d=d, bytes_per_el=b,
                slots_per_position=L * Hkv,
                bytes_per_position=2 * L * Hkv * d * b)


def buffer_size(B_gen: Optional[int], B_buf_max: int = 128) -> int:
    """Refill buffer reserved at every flush.

    Report: B_buf = min(128, B_gen). Implementation note: with that rule a budget
    B_gen <= 128 would evict the whole generated history at every flush, so we cap
    the buffer at half the budget. This is logged in every result line.
    """
    if B_gen is None:
        return 0
    return max(1, min(B_buf_max, B_gen // 2))


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
