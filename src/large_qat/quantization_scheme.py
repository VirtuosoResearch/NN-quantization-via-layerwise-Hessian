from __future__ import annotations

from collections.abc import Mapping
from typing import Any


LSQ = "lsq"
STRETCHED_ELASTIC = "stretched_elastic"
WEIGHT_QUANTIZERS = (LSQ, STRETCHED_ELASTIC)
_STRETCHED_ELASTIC_COMPAT_NAMES = {STRETCHED_ELASTIC, "legacy_stretched_w2"}


def expected_weight_quantizer(w_bits: int) -> str:
    """Return the repository's fixed quantizer family for a bit width."""
    return STRETCHED_ELASTIC if int(w_bits) in {0, 2} else LSQ


def infer_weight_quantizer(model_args: Any) -> str:
    """Resolve a quantizer family while preserving old checkpoint semantics.

    Historical run configs did not record the family: W2 (and the experimental
    W0 mode) used StretchedElasticQuant, while W1/W3/W4 used the LSQ extension.
    New runs record ``weight_quantizer`` explicitly, but the routing remains
    fixed: W0/W2 use StretchedElasticQuant and the other widths use LSQ.
    """
    if isinstance(model_args, Mapping):
        value = model_args.get("weight_quantizer")
        w_bits = int(model_args.get("w_bits", 16))
    else:
        value = getattr(model_args, "weight_quantizer", None)
        w_bits = int(getattr(model_args, "w_bits", 16))

    if value is None:
        return expected_weight_quantizer(w_bits)
    return normalize_weight_quantizer(value, w_bits)


def normalize_weight_quantizer(value: str, w_bits: int) -> str:
    """Return the canonical quantizer name, accepting old checkpoint metadata."""
    value = str(value).lower()
    if value in _STRETCHED_ELASTIC_COMPAT_NAMES:
        value = STRETCHED_ELASTIC
    _validate_canonical_weight_quantizer(value, w_bits)
    return value


def validate_weight_quantizer(value: str, w_bits: int) -> None:
    normalize_weight_quantizer(value, w_bits)


def _validate_canonical_weight_quantizer(value: str, w_bits: int) -> None:
    if value not in WEIGHT_QUANTIZERS:
        raise ValueError(
            f"Unknown weight quantizer {value!r}; expected one of "
            f"{', '.join(WEIGHT_QUANTIZERS)}"
        )
    expected = expected_weight_quantizer(w_bits)
    if value != expected:
        raise ValueError(
            f"W{w_bits} uses the repository's fixed {expected!r} quantizer; "
            f"{value!r} is not a supported override"
        )


def uses_stretched_quantizer(weight_quantizer: str, w_bits: int) -> bool:
    return normalize_weight_quantizer(weight_quantizer, w_bits) == STRETCHED_ELASTIC
