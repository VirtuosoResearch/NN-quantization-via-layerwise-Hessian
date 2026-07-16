"""Verify the "STE regret = omitted curvature" hypothesis on a trained large_qat checkpoint.

For a quantized weight q at a fixed calibration batch, Taylor's theorem gives
an *exact* identity for a feasible single-coordinate quantization-level crossing
Delta q_i = a_b * s_i (s_i = -sign(g_i), the direction STE always prefers
since it strictly decreases the first-order surrogate g_i * Delta q_i):

    Delta L_i = g_i * Delta q_i + R_i,        R_i = 1/2 * a_b^2 * H_ii

Because STE only sees the first-order term, and the two-action set
{hold, cross} always allows holding (cost 0), the STE regret for this
coordinate is exactly max(0, Delta L_i). No Hessian estimator is required to
measure this: two forward passes (baseline q, and q with one entry nudged by
one quantization level) plus one backward pass (for g) give Delta L_i, the
first-order term, and the implied curvature H_ii = 2*(Delta L_i - g_i*Delta
q_i)/a_b^2 directly. See src/algorithms/cpjs.py for a related cheap secant
curvature estimate this experiment can be compared against, and
The optional path-Hessian integration below supplies an independent
automatic-differentiation cross-check.

Because a single scalar weight's effect on a ~1B-parameter network's loss is
close to fp32's noise floor, the model is loaded and run in float64 with
eager attention (SDPA/flash kernels do not support fp64 or reliable
double-backward) on a small fixed calibration batch.

That alone is not sufficient: transformers' Llama implementation
unconditionally upcasts to float32 inside RMSNorm and attention softmax, and
downcasts logits to float32 before computing the built-in `.loss` -- all
regardless of the model's actual dtype (a reasonable default so bf16/fp16
training stays stable, but it silently caps this analysis's precision at
~float32 ULP, right at the scale of the second-order term being measured).
`_patch_llama_precision_preserving_ops` and `causal_lm_loss` below undo that
for float64 models while leaving bf16/fp16 behavior untouched.

The script deliberately separates two tests:

* ``coordinate`` constructs the draft's exact two-action set {hold, one
  feasible adjacent-level crossing}.  Its reported ``regret`` really is the
  exact oracle regret for that set.
* ``layer`` applies the decomposition to an observed displacement between
  checkpoints.  This captures cross-coordinate terms, but is only a
  checkpoint-displacement diagnostic: Adam, weight decay, the learned clip
  value, and multiple intervening optimizer steps mean it is not in general
  the draft's one-step straight-through gradient update.

For selected probes we also integrate Hessian-vector products along the
entire segment.  This directly checks the draft's path-averaged Hessian;
an HVP only at the starting point is not the same object unless the loss is
locally quadratic (or the displacement is infinitesimal).
"""

from __future__ import annotations

import csv
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import fire
import torch
import transformers

from algorithms.adapters import QuantizedWeightHandle
from analysis.layerwise_analysis import select_handles
from large_qat.data import TextBlockIterableDataset
from large_qat.models import quantize_lm_projection_linears
from large_qat.presets import LARGE_MODEL_PRESETS
from large_qat.train import _configure_winq_config
from large_qat.quantization_scheme import (
    STRETCHED_ELASTIC,
    expected_weight_quantizer,
    infer_weight_quantizer,
)


# --------------------------------------------------------------------------
# Precision: undo transformers' unconditional float32 upcasts/downcasts so a
# float64 model actually gets float64 precision through RMSNorm/attention,
# and compute the loss ourselves to avoid the built-in `.loss`'s float32 cast
# --------------------------------------------------------------------------

_LLAMA_PRECISION_PATCHED = False


def _patch_llama_precision_preserving_ops() -> None:
    """Make RMSNorm/attention-softmax stop discarding float64 precision.

    LlamaRMSNorm.forward does `hidden_states.to(torch.float32)`
    unconditionally, and eager_attention_forward computes softmax with
    `dtype=torch.float32` unconditionally -- both regardless of the model's
    actual dtype. That is the right default for bf16/fp16 stability, but for
    a float64 model it silently rounds every norm/softmax to ~float32 ULP
    (~1e-7 relative), which is comparable to or larger than the ~1e-6-1e-7
    second-order curvature terms this script measures. Patch both to only
    upcast when the input has *less* precision than float32; float32/float64
    inputs pass through untouched. Idempotent; safe to call more than once.
    """

    global _LLAMA_PRECISION_PATCHED
    if _LLAMA_PRECISION_PATCHED:
        return

    import transformers.models.llama.modeling_llama as llama_mod

    def patched_rmsnorm_forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        compute_dtype = input_dtype if input_dtype in (torch.float32, torch.float64) else torch.float32
        hidden_states = hidden_states.to(compute_dtype)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def patched_eager_attention_forward(
        module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs
    ):
        key_states = llama_mod.repeat_kv(key, module.num_key_value_groups)
        value_states = llama_mod.repeat_kv(value, module.num_key_value_groups)

        attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        softmax_dtype = query.dtype if query.dtype in (torch.float32, torch.float64) else torch.float32
        attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=softmax_dtype).to(query.dtype)
        attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    llama_mod.LlamaRMSNorm.forward = patched_rmsnorm_forward
    llama_mod.eager_attention_forward = patched_eager_attention_forward
    _LLAMA_PRECISION_PATCHED = True


def causal_lm_loss(model: torch.nn.Module, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Shifted cross-entropy computed directly from outputs.logits.

    transformers.loss.loss_utils.ForCausalLMLoss (what the built-in
    `outputs.loss` calls) does `logits = logits.float()` unconditionally,
    discarding float64 precision right before the final loss reduction --
    exactly where this script needs it most. `outputs.logits` itself is
    never downcast (the cast happens on a local variable inside the loss
    function), so recomputing cross-entropy from it here keeps the model's
    native dtype throughout.
    """

    outputs = model(input_ids=batch["input_ids"], attention_mask=batch.get("attention_mask"))
    logits = outputs.logits
    labels = batch["labels"]
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    return torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


# --------------------------------------------------------------------------
# Model / checkpoint loading
# --------------------------------------------------------------------------


def _resolve_model_name(model_preset: Optional[str], base_model_name_or_path: Optional[str]) -> str:
    if base_model_name_or_path is not None:
        return base_model_name_or_path
    if model_preset is None or model_preset not in LARGE_MODEL_PRESETS:
        raise ValueError(
            f"Unknown model preset {model_preset!r}. Choices: {', '.join(LARGE_MODEL_PRESETS)}"
        )
    return LARGE_MODEL_PRESETS[model_preset].model_name_or_path


def _load_share_embedding(checkpoint_dir: str) -> bool:
    run_config_path = Path(checkpoint_dir).parent / "large_run_config.json"
    if not run_config_path.exists():
        return False
    with run_config_path.open(encoding="utf-8") as handle:
        run_config = json.load(handle)
    return bool(run_config.get("model_args", {}).get("share_embedding", False))


def load_trained_quant_model(
    checkpoint_dir: str,
    base_model_name_or_path: str,
    w_bits: int,
    dtype: torch.dtype,
    device: str,
    cache_dir: Optional[str] = None,
):
    """Load a large_qat checkpoint for exact fp64 curvature analysis.

    Mirrors large_eval.py:_load_quantized_model's construction order
    (quantize projections -> tie embeddings -> load state dict), but forces
    eager attention and an arbitrary analysis dtype (e.g. float64) instead of
    the bf16 the checkpoint was trained/stored in.
    """

    config = transformers.AutoConfig.from_pretrained(base_model_name_or_path, cache_dir=cache_dir)

    class _Args:
        pass

    model_args = _Args()
    model_args.w_bits = w_bits
    run_config_path = Path(checkpoint_dir).parent / "large_run_config.json"
    if run_config_path.is_file():
        with run_config_path.open("r", encoding="utf-8") as handle:
            saved_model_args = json.load(handle).get("model_args", {})
    else:
        saved_model_args = {"w_bits": w_bits}
    saved_model_args["w_bits"] = w_bits
    model_args.weight_quantizer = infer_weight_quantizer(saved_model_args)
    model_args.share_embedding = _load_share_embedding(checkpoint_dir)
    training_args = _Args()
    training_args.qat_baseline = "ste"
    training_args.winq_noise_sigma = 0.0
    training_args.winq_noise_location = "none"
    training_args.winq_freeze_noise = False
    training_args.winq_clip_noise_sigma = 0.0
    _configure_winq_config(config, model_args, training_args)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        base_model_name_or_path,
        config=config,
        cache_dir=cache_dir,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    quantize_lm_projection_linears(model, w_bits, config)
    if model_args.share_embedding:
        model.tie_weights()

    checkpoint_path = Path(checkpoint_dir)
    safetensors_path = checkpoint_path / "model.safetensors"
    if not safetensors_path.exists():
        raise FileNotFoundError(f"Could not find model.safetensors in {checkpoint_dir}")
    from safetensors.torch import load_file

    state_dict = load_file(str(safetensors_path), device="cpu")
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading {checkpoint_dir}: {unexpected}")
    if missing:
        print(f"[verify_ste_regret] note: {len(missing)} missing keys when loading {checkpoint_dir} "
              f"(expected for tied embeddings): {missing[:5]}{'...' if len(missing) > 5 else ''}")

    model.config.use_cache = False
    model.to(device=device, dtype=dtype)
    model.eval()
    return model


# --------------------------------------------------------------------------
# Calibration batch (matches the checkpoint's own training distribution)
# --------------------------------------------------------------------------


def build_calibration_batch(
    tokenizer,
    dataset_name: str,
    dataset_config_name: Optional[str],
    dataset_split: str,
    eval_holdout_records: int,
    block_size: int,
    num_blocks: int,
    text_field: str,
    device: str,
) -> Dict[str, torch.Tensor]:
    from datasets import load_dataset

    dataset_kwargs = {"path": dataset_name, "split": dataset_split, "streaming": True}
    if dataset_config_name:
        dataset_kwargs["name"] = dataset_config_name
    dataset = load_dataset(**dataset_kwargs)
    # Held-out split, matching load_hf_lm_datasets's own eval convention: the
    # first eval_holdout_records streamed records are never used for training.
    eval_records = dataset.take(eval_holdout_records)
    block_dataset = TextBlockIterableDataset(eval_records, tokenizer, block_size=block_size, text_field=text_field)

    blocks = []
    for block in block_dataset:
        blocks.append(block)
        if len(blocks) >= num_blocks:
            break
    if not blocks:
        raise RuntimeError("Could not build any calibration blocks from the dataset.")

    input_ids = torch.stack([b["input_ids"] for b in blocks]).to(device)
    labels = torch.stack([b["labels"] for b in blocks]).to(device)
    return {"input_ids": input_ids, "labels": labels}


# --------------------------------------------------------------------------
# Quantizer step size (mirrors algorithms/cpjs.py:_layer_bin_width, kept
# per-row since weight_clip_val is a per-output-row parameter)
# --------------------------------------------------------------------------


def row_quantization_geometry(
    module: torch.nn.Module,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-row (adjacent step, minimum level, maximum level).

    The formulas mirror ``large_qat.models.utils_quant`` exactly.  Bounds
    matter here: at an endpoint, the STE-preferred direction may not be an
    admissible single-level crossing and must not be silently evaluated as
    an out-of-codebook weight.
    """

    w_bits = getattr(module, "w_bits", 16)
    weight_quantizer = getattr(
        module, "weight_quantizer", expected_weight_quantizer(w_bits)
    )
    clip_val = getattr(module, "weight_clip_val", None)
    if w_bits >= 16 or clip_val is None:
        raise ValueError("Module has no quantization step size (w_bits >= 16 or missing weight_clip_val)")
    alpha = clip_val.detach().reshape(-1)
    if w_bits == 0 and weight_quantizer == STRETCHED_ELASTIC:
        step = alpha / 1.5
        return step, -step, step
    if w_bits == 1:
        step = 2.0 * alpha
        return step, -alpha, alpha
    if w_bits == 2 and weight_quantizer == STRETCHED_ELASTIC:
        step = alpha / 2.0
        return step, -1.5 * step, 1.5 * step
    if w_bits == 0:
        step = alpha
        return step, -alpha, alpha
    if w_bits <= 4:
        step = alpha
        return step, -(2 ** (w_bits - 1)) * alpha, (2 ** (w_bits - 1) - 1) * alpha
    raise ValueError(f"Unsupported quantized bit width: {w_bits}")


def row_step_sizes(module: torch.nn.Module) -> torch.Tensor:
    """Backward-compatible shorthand used by callers outside this file."""

    return row_quantization_geometry(module)[0]


# --------------------------------------------------------------------------
# Overriding the quantized weight used by a module's forward pass
# --------------------------------------------------------------------------


@contextmanager
def override_quantized_weight(module: torch.nn.Module, replacement: Union[torch.Tensor, "callable"]):
    """Temporarily make module.forward() use `replacement` instead of Q_b(W).

    `replacement` may be a Tensor (returned regardless of call args) or a
    callable with the same signature as QuantizeLinear.quantized_weight.
    """

    if isinstance(replacement, torch.Tensor):
        tensor = replacement
        override_fn = lambda *args, **kwargs: tensor  # noqa: E731
    else:
        override_fn = replacement

    had_override = "quantized_weight" in module.__dict__
    previous = module.__dict__.get("quantized_weight")
    module.quantized_weight = override_fn
    try:
        yield
    finally:
        if had_override:
            module.__dict__["quantized_weight"] = previous
        else:
            del module.__dict__["quantized_weight"]


# --------------------------------------------------------------------------
# Exact gradient w.r.t. the quantized weight, g = grad_q L_hat(q)
# --------------------------------------------------------------------------


def exact_grad_and_baseline_loss(
    model: torch.nn.Module,
    handle: QuantizedWeightHandle,
    loss_fn,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    handle.reset_noise()
    q0 = handle.quantized_weight().detach().clone()
    q_leaf = q0.clone().requires_grad_(True)

    model.zero_grad(set_to_none=True)
    with override_quantized_weight(handle.module, q_leaf):
        loss0 = loss_fn()
        loss0.backward()
    g_full = q_leaf.grad.detach().clone()
    loss0_value = float(loss0.detach().cpu())
    model.zero_grad(set_to_none=True)
    return g_full, q0, loss0_value


# --------------------------------------------------------------------------
# Stratified sampling of coordinates by |g_i| decile
# --------------------------------------------------------------------------


def stratified_sample_coords(
    g_full: torch.Tensor,
    q0: torch.Tensor,
    step_rows: torch.Tensor,
    min_rows: torch.Tensor,
    max_rows: torch.Tensor,
    num_per_decile: int,
    rng: random.Random,
    num_deciles: int = 10,
) -> List[Tuple[int, int, int]]:
    """Sample coordinates within each |g_i| decile bin.

    Covers both near-zero-gradient boundary weights (where the theory
    predicts the largest regret) and larger-gradient ones. Returns
    (row, col, decile_index) tuples.
    """

    out_features, in_features = g_full.shape
    # A coordinate is eligible only when g != 0 and the adjacent codebook
    # level in -sign(g) direction exists.  This enforces the action set in
    # the draft instead of inventing a value beyond the endpoint level.
    direction = -torch.sign(g_full.detach())
    candidate = q0 + direction * step_rows[:, None]
    tolerance = torch.finfo(q0.dtype).eps * torch.maximum(
        torch.ones_like(step_rows), torch.maximum(min_rows.abs(), max_rows.abs())
    )
    feasible = (
        (direction != 0)
        & (candidate >= (min_rows - tolerance)[:, None])
        & (candidate <= (max_rows + tolerance)[:, None])
    )
    eligible = torch.nonzero(feasible.reshape(-1), as_tuple=False).reshape(-1)
    if eligible.numel() == 0:
        return []

    flat_abs_g = g_full.detach().abs().reshape(-1)
    order = eligible[torch.argsort(flat_abs_g[eligible])]  # ascending |g|
    n = order.numel()
    boundaries = torch.linspace(0, n, num_deciles + 1).long()

    coords: List[Tuple[int, int, int]] = []
    for decile in range(num_deciles):
        lo, hi = int(boundaries[decile]), int(boundaries[decile + 1])
        bin_indices = order[lo:hi].tolist()
        if not bin_indices:
            continue
        k = min(num_per_decile, len(bin_indices))
        for flat_idx in rng.sample(bin_indices, k):
            r, c = divmod(flat_idx, in_features)
            coords.append((r, c, decile))
    return coords


# --------------------------------------------------------------------------
# Ground-truth per-coordinate regret via finite differences (exact identity)
# --------------------------------------------------------------------------


def single_coord_regret(
    handle: QuantizedWeightHandle,
    loss_fn,
    q0: torch.Tensor,
    loss0_value: float,
    g_full: torch.Tensor,
    a_b_rows: torch.Tensor,
    min_level_rows: torch.Tensor,
    max_level_rows: torch.Tensor,
    coords: Sequence[Tuple[int, int, int]],
) -> Tuple[List[Dict], float]:
    module = handle.module

    with torch.no_grad(), override_quantized_weight(module, q0):
        loss_repeat = float(loss_fn().detach().cpu())
    baseline_repeat_gap = loss_repeat - loss0_value

    records: List[Dict] = []
    for (r, c, decile) in coords:
        g_i = float(g_full[r, c])
        a_b = float(a_b_rows[r])
        if g_i == 0.0 or a_b == 0.0:
            s_i = 0.0
        else:
            s_i = -1.0 if g_i > 0.0 else 1.0
        delta_i = a_b * s_i

        candidate = float(q0[r, c]) + delta_i
        tolerance = torch.finfo(q0.dtype).eps * max(
            1.0, abs(float(min_level_rows[r])), abs(float(max_level_rows[r]))
        )
        if not (
            float(min_level_rows[r]) - tolerance
            <= candidate
            <= float(max_level_rows[r]) + tolerance
        ):
            raise AssertionError("sampled an infeasible endpoint crossing")

        q_plus = q0.clone()
        q_plus[r, c] = q0[r, c] + delta_i
        with torch.no_grad(), override_quantized_weight(module, q_plus):
            loss_plus = float(loss_fn().detach().cpu())

        delta_L = loss_plus - loss0_value
        first_order = g_i * delta_i
        remainder = delta_L - first_order
        implied_H_ii = (2.0 * remainder / (a_b ** 2)) if a_b != 0.0 else float("nan")
        regret = max(0.0, delta_L)

        records.append(
            {
                "row": r,
                "col": c,
                "g_abs_decile": decile,
                "g_i": g_i,
                "a_b": a_b,
                "delta_q_i": delta_i,
                "q_i": float(q0[r, c]),
                "min_level": float(min_level_rows[r]),
                "max_level": float(max_level_rows[r]),
                "delta_L": delta_L,
                "first_order": first_order,
                "remainder": remainder,
                "implied_H_ii": implied_H_ii,
                "regret": regret,
                "two_action_regret": regret,
                "ste_linear_preference_holds": first_order < 0.0,
                "interpretation": "exact_feasible_coordinate_two_action",
            }
        )
    return records, baseline_repeat_gap


# --------------------------------------------------------------------------
# Independent check of the path-averaged Hessian in the draft
# --------------------------------------------------------------------------


def q_directional_hessian(
    handle: QuantizedWeightHandle,
    loss_fn,
    q: torch.Tensor,
    delta_q: torch.Tensor,
) -> float:
    """Evaluate ``delta_q.T @ Hessian_q L(q) @ delta_q`` exactly by AD."""

    q_leaf = q.detach().clone().requires_grad_(True)
    with override_quantized_weight(handle.module, q_leaf):
        loss = loss_fn()
        (grad,) = torch.autograd.grad(loss, [q_leaf], create_graph=True)
        grad_delta = (grad * delta_q).sum()
        (hvp,) = torch.autograd.grad(grad_delta, [q_leaf])
    return float((hvp.detach() * delta_q).sum().cpu())


def path_averaged_quadratic_form(
    handle: QuantizedWeightHandle,
    loss_fn,
    q0: torch.Tensor,
    delta_q: torch.Tensor,
    num_points: int,
) -> Tuple[float, float]:
    """Numerically evaluate the draft's ``delta.T @ bar_H @ delta``.

    Composite trapezoidal integration is used for
    ``2 * integral_0^1 (1-alpha) delta.T H(q+alpha*delta) delta d alpha``.
    Returns the path-averaged value and the ordinary starting-point HVP so
    results expose, rather than hide, their difference.
    """

    if num_points < 2:
        raise ValueError("path Hessian integration needs at least two points")
    values: List[float] = []
    alphas = torch.linspace(0.0, 1.0, num_points, dtype=torch.float64).tolist()
    for alpha in alphas:
        q_alpha = q0 + float(alpha) * delta_q
        directional = q_directional_hessian(handle, loss_fn, q_alpha, delta_q)
        values.append(2.0 * (1.0 - float(alpha)) * directional)
    spacing = 1.0 / (num_points - 1)
    integral = spacing * (0.5 * values[0] + sum(values[1:-1]) + 0.5 * values[-1])
    return integral, values[0] / 2.0


def path_hessian_cross_check(
    handle: QuantizedWeightHandle,
    loss_fn,
    q0: torch.Tensor,
    g_full: torch.Tensor,
    coords_subset: Sequence[Tuple[int, int, int]],
    a_b_rows: torch.Tensor,
    num_points: int,
) -> Dict[Tuple[int, int], Optional[Tuple[float, float]]]:
    """Path-average and starting-point quadratic forms for coordinate probes."""

    results: Dict[Tuple[int, int], Optional[Tuple[float, float]]] = {}
    for (r, c, _decile) in coords_subset:
        a_b = float(a_b_rows[r])
        delta = torch.zeros_like(q0)
        delta[r, c] = -math.copysign(a_b, float(g_full[r, c]))
        try:
            value = path_averaged_quadratic_form(handle, loss_fn, q0, delta, num_points)
        except RuntimeError as exc:
            print(f"[verify_ste_regret] path-Hessian check failed at ({r},{c}): {exc}")
            value = None
        results[(r, c)] = value
    return results


# --------------------------------------------------------------------------
# Layer-level (aggregate, non-diagonal) STE regret
#
# single_coord_regret above is the diagonal-only special case of Prop. 2.2:
# it isolates one coordinate at a time, so it necessarily discards all
# cross-coordinate curvature terms H_ij (i != j). STE actually moves every
# coordinate in a layer simultaneously, every training step, so the layer's
# *actual* regret is better tested with the general (non-diagonal)
# decomposition applied to Delta q = q(checkpoint B) - q(checkpoint A), the
# real multi-coordinate update STE produced between two checkpoints. This
# sums (and lets interact) contributions from every coordinate at once, so
# it should be far less rare/harder-to-hit than the single-coordinate tail
# event, and it is also cheaper: 2 forward passes + 1 backward + 1 HVP per
# layer per checkpoint pair, versus hundreds of forward passes per layer.
# --------------------------------------------------------------------------


def load_layer_tensors_from_checkpoint(
    checkpoint_dir: str,
    layer_name: str,
    dtype: torch.dtype,
    device: str,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Read one module's weight (+ weight_clip_val, if any) straight out of a
    checkpoint's safetensors file, without instantiating a second full model.
    """

    from safetensors import safe_open

    path = Path(checkpoint_dir) / "model.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"Could not find model.safetensors in {checkpoint_dir}")

    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        weight_key = f"{layer_name}.weight"
        if weight_key not in keys:
            raise KeyError(f"{weight_key!r} not found in {path}")
        weight = handle.get_tensor(weight_key).to(device=device, dtype=dtype)

        clip_key = f"{layer_name}.weight_clip_val"
        clip_val = handle.get_tensor(clip_key).to(device=device, dtype=dtype) if clip_key in keys else None

    return weight, clip_val


def layer_level_regret(
    handle: QuantizedWeightHandle,
    loss_fn,
    other_checkpoint_dir: str,
    device: str,
    dtype: torch.dtype,
    hvp_cross_check_enabled: bool = True,
    path_hessian_points: int = 5,
) -> Dict:
    """Exact Taylor decomposition for one layer's checkpoint displacement.

    q_a is this layer's current (checkpoint A) quantized weight; q_b is what
    it would be using checkpoint B's weight/clip_val (computed directly from
    checkpoint B's tensors via the model's own quantizer, without loading a
    second full model). Delta q = q_b - q_a is the *real* simultaneous,
    multi-coordinate displacement observed over that training interval.  It
    is not labeled a one-step STE update because optimizer state, clip-value
    changes, and other training steps are not represented by this action.
    """

    handle.reset_noise()
    q_a = handle.quantized_weight().detach().clone()

    weight_b, clip_b = load_layer_tensors_from_checkpoint(other_checkpoint_dir, handle.name, dtype, device)
    with torch.no_grad():
        q_b = handle.module._quantize_weight(weight_b, clip_b, dtype).detach()

    delta_q = q_b - q_a

    q_leaf = q_a.clone().requires_grad_(True)
    with override_quantized_weight(handle.module, q_leaf):
        loss_a = loss_fn()
        (g_full,) = torch.autograd.grad(loss_a, [q_leaf])
    g_full = g_full.detach()
    loss_a_value = float(loss_a.detach().cpu())

    with torch.no_grad(), override_quantized_weight(handle.module, q_b):
        loss_b_value = float(loss_fn().detach().cpu())
    with torch.no_grad(), override_quantized_weight(handle.module, q_a):
        loss_a_repeat = float(loss_fn().detach().cpu())

    delta_L = loss_b_value - loss_a_value
    first_order = float((g_full * delta_q).sum().detach().cpu())
    remainder = delta_L - first_order
    two_action_regret = max(0.0, delta_L)

    record: Dict = {
        "layer_name": handle.name,
        "delta_q_l2": float(delta_q.norm().detach().cpu()),
        "loss_a": loss_a_value,
        "loss_b": loss_b_value,
        "delta_L": delta_L,
        "first_order": first_order,
        "remainder": remainder,
        "regret": two_action_regret,
        "two_action_regret": two_action_regret,
        "ste_linear_preference_holds": first_order < 0.0,
        "interpretation": "checkpoint_displacement_diagnostic",
        "baseline_repeat_gap": loss_a_repeat - loss_a_value,
    }

    if hvp_cross_check_enabled:
        try:
            path_value, start_value = path_averaged_quadratic_form(
                handle, loss_fn, q_a, delta_q, path_hessian_points
            )
        except RuntimeError as exc:
            print(f"[verify_ste_regret:layer] path-Hessian check failed for {handle.name}: {exc}")
            path_value = None
            start_value = None
        record["path_avg_delta_q_H_delta_q"] = path_value
        record["start_delta_q_H_delta_q"] = start_value
        record["path_hessian_points"] = path_hessian_points
        record["taylor_identity_residual"] = (
            remainder - 0.5 * path_value if path_value is not None else None
        )

    return record


def vanilla_one_step_regret(
    handle: QuantizedWeightHandle,
    loss_fn,
    learning_rate: float,
    path_hessian_points: int = 5,
    path_hessian_check_enabled: bool = True,
) -> Dict:
    """Test the revised draft's literal vanilla-STE update on one layer.

    The action is constructed as ``Q(W - eta * grad_q L) - Q(W)`` while the
    current ``weight_clip_val`` is held fixed.  Other layers are held fixed,
    so this is an exact one-step test for the selected parameter block.  The
    repository quantizer has a separate step size per output row; therefore
    both the draft's common-step premise and its exact per-row-step
    generalization are reported.
    """

    if learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")

    handle.reset_noise()
    q0 = handle.quantized_weight().detach().clone()
    q_leaf = q0.clone().requires_grad_(True)
    with override_quantized_weight(handle.module, q_leaf):
        loss0 = loss_fn()
        (g_full,) = torch.autograd.grad(loss0, [q_leaf])
    g_full = g_full.detach()
    loss0_value = float(loss0.detach().cpu())

    clip_val = getattr(handle.module, "weight_clip_val", None)
    with torch.no_grad():
        latent_after = handle.weight.detach() - learning_rate * g_full
        q_after = handle.module._quantize_weight(
            latent_after,
            clip_val.detach() if clip_val is not None else None,
            q0.dtype,
        ).detach()
    delta_q = q_after - q0

    step_rows, _min_rows, _max_rows = row_quantization_geometry(handle.module)
    expected_steps = step_rows[:, None].expand_as(delta_q)
    changed = delta_q != 0
    tolerance = torch.finfo(q0.dtype).eps * 32.0 * torch.maximum(
        torch.ones_like(expected_steps), expected_steps.abs()
    )
    single_level_mask = (~changed) | ((delta_q.abs() - expected_steps).abs() <= tolerance)
    direction_mask = (~changed) | (g_full * delta_q < 0)
    changed_count = int(changed.sum().item())
    active_rows = torch.nonzero(changed.any(dim=1), as_tuple=False).reshape(-1)

    with torch.no_grad(), override_quantized_weight(handle.module, q_after):
        loss_after_value = float(loss_fn().detach().cpu())
    with torch.no_grad(), override_quantized_weight(handle.module, q0):
        loss0_repeat = float(loss_fn().detach().cpu())

    delta_loss = loss_after_value - loss0_value
    first_order = float((g_full * delta_q).sum().detach().cpu())
    # For row-wise uniform quantization this is the revised draft's
    # -sum_i a_i |g_i| expression.  It reduces to -a_b ||g_S||_1 when all
    # active coordinates share one step size.
    predicted_first_order = -float(
        (expected_steps[changed] * g_full[changed].abs()).sum().detach().cpu()
    )
    curvature_response = delta_loss - first_order
    hold_regret = max(0.0, delta_loss)

    active_steps = expected_steps[changed]
    common_step_holds = bool(
        active_steps.numel() == 0
        or torch.all((active_steps - active_steps.reshape(-1)[0]).abs() <= tolerance[changed]).item()
    )

    record: Dict = {
        "layer_name": handle.name,
        "learning_rate": learning_rate,
        "changed_coordinates": changed_count,
        "active_rows": int(active_rows.numel()),
        "single_level_crossings_hold": bool(single_level_mask.all().item()),
        "monotone_direction_holds": bool(direction_mask.all().item()),
        "common_step_size_holds": common_step_holds,
        "delta_q_l2": float(delta_q.norm().detach().cpu()),
        "loss_before": loss0_value,
        "loss_after": loss_after_value,
        "delta_L": delta_loss,
        "first_order": first_order,
        "predicted_first_order_rowwise": predicted_first_order,
        "first_order_identity_residual": first_order - predicted_first_order,
        "curvature_response": curvature_response,
        "remainder": curvature_response,
        "hold_regret": hold_regret,
        "regret": hold_regret,
        "baseline_repeat_gap": loss0_repeat - loss0_value,
        "interpretation": "exact_vanilla_ste_one_step_layer_block",
    }

    if path_hessian_check_enabled and changed_count > 0:
        try:
            path_value, start_value = path_averaged_quadratic_form(
                handle, loss_fn, q0, delta_q, path_hessian_points
            )
        except RuntimeError as exc:
            print(f"[verify_ste_regret:one_step] path-Hessian check failed for {handle.name}: {exc}")
            path_value = None
            start_value = None
        record["path_avg_delta_q_H_delta_q"] = path_value
        record["start_delta_q_H_delta_q"] = start_value
        record["path_hessian_points"] = path_hessian_points
        record["finite_jump_identity_residual"] = (
            curvature_response - 0.5 * path_value if path_value is not None else None
        )

    return record


# --------------------------------------------------------------------------
# Orchestration across checkpoints and modules (single-coordinate path)
# --------------------------------------------------------------------------


def run(
    experiment_dir: str,
    checkpoint_steps: Sequence[int],
    model_preset: Optional[str],
    base_model_name_or_path: Optional[str],
    w_bits: int,
    include_regex: str,
    exclude_regex: Optional[str],
    max_modules: Optional[int],
    num_per_decile: int,
    num_deciles: int,
    block_size: int,
    num_calib_blocks: int,
    dataset_name: str,
    dataset_config_name: Optional[str],
    dataset_split: str,
    dataset_text_field: str,
    eval_holdout_records: int,
    cross_check_probes: int,
    path_hessian_points: int,
    device: str,
    cache_dir: Optional[str],
    seed: int,
) -> Tuple[List[Dict], Dict[Tuple[int, str], float]]:
    _patch_llama_precision_preserving_ops()

    base_model = _resolve_model_name(model_preset, base_model_name_or_path)
    dtype = torch.float64

    tokenizer = transformers.AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    calib_batch = build_calibration_batch(
        tokenizer,
        dataset_name,
        dataset_config_name,
        dataset_split,
        eval_holdout_records,
        block_size,
        num_calib_blocks,
        dataset_text_field,
        device,
    )
    print(f"[verify_ste_regret] calibration batch: {tuple(calib_batch['input_ids'].shape)} tokens (fixed across all checkpoints/layers)")

    all_records: List[Dict] = []
    baseline_gaps: Dict[Tuple[int, str], float] = {}

    for step in checkpoint_steps:
        checkpoint_dir = str(Path(experiment_dir) / f"checkpoint-{step}")
        print(f"[verify_ste_regret] loading checkpoint step {step} from {checkpoint_dir}")
        model = load_trained_quant_model(checkpoint_dir, base_model, w_bits, dtype, device, cache_dir)

        def loss_fn(model=model, calib_batch=calib_batch):
            return causal_lm_loss(model, calib_batch)

        handles = select_handles(model, include_regex=include_regex, exclude_regex=exclude_regex, max_modules=max_modules)
        if not handles:
            raise RuntimeError(f"No modules matched include_regex={include_regex!r} at checkpoint {step}")

        rng = random.Random(seed)
        for handle in handles:
            print(f"[verify_ste_regret]   module {handle.name} shape={tuple(handle.weight.shape)}")
            a_b_rows, min_level_rows, max_level_rows = row_quantization_geometry(handle.module)
            g_full, q0, loss0_value = exact_grad_and_baseline_loss(model, handle, loss_fn)
            coords = stratified_sample_coords(
                g_full,
                q0,
                a_b_rows,
                min_level_rows,
                max_level_rows,
                num_per_decile,
                rng,
                num_deciles=num_deciles,
            )

            coord_records, baseline_gap = single_coord_regret(
                handle,
                loss_fn,
                q0,
                loss0_value,
                g_full,
                a_b_rows,
                min_level_rows,
                max_level_rows,
                coords,
            )
            baseline_gaps[(step, handle.name)] = baseline_gap

            if cross_check_probes > 0:
                subset = coords[:cross_check_probes]
                hvp_values = path_hessian_cross_check(
                    handle,
                    loss_fn,
                    q0,
                    g_full,
                    subset,
                    a_b_rows,
                    path_hessian_points,
                )
                for record in coord_records:
                    key = (record["row"], record["col"])
                    if key in hvp_values:
                        value = hvp_values[key]
                        record["path_avg_a_b2_Hii"] = value[0] if value is not None else None
                        record["start_a_b2_Hii"] = value[1] if value is not None else None
                        record["path_hessian_points"] = path_hessian_points
                        record["taylor_identity_residual"] = (
                            record["remainder"] - 0.5 * value[0] if value is not None else None
                        )

            for record in coord_records:
                record["checkpoint_step"] = step
                record["layer_name"] = handle.name
            all_records.extend(coord_records)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_records, baseline_gaps


def run_layerwise(
    experiment_dir: str,
    checkpoint_steps: Sequence[int],
    model_preset: Optional[str],
    base_model_name_or_path: Optional[str],
    w_bits: int,
    include_regex: str,
    exclude_regex: Optional[str],
    max_modules: Optional[int],
    block_size: int,
    num_calib_blocks: int,
    dataset_name: str,
    dataset_config_name: Optional[str],
    dataset_split: str,
    dataset_text_field: str,
    eval_holdout_records: int,
    hvp_cross_check_enabled: bool,
    path_hessian_points: int,
    device: str,
    cache_dir: Optional[str],
) -> List[Dict]:
    _patch_llama_precision_preserving_ops()

    base_model = _resolve_model_name(model_preset, base_model_name_or_path)
    dtype = torch.float64

    tokenizer = transformers.AutoTokenizer.from_pretrained(base_model, cache_dir=cache_dir, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    calib_batch = build_calibration_batch(
        tokenizer,
        dataset_name,
        dataset_config_name,
        dataset_split,
        eval_holdout_records,
        block_size,
        num_calib_blocks,
        dataset_text_field,
        device,
    )
    print(f"[verify_ste_regret:layer] calibration batch: {tuple(calib_batch['input_ids'].shape)} tokens (fixed across all checkpoint pairs/layers)")

    steps = sorted(set(int(step) for step in checkpoint_steps))
    pairs = list(zip(steps[:-1], steps[1:]))
    if not pairs:
        raise ValueError("Need at least two distinct checkpoint_steps to form a checkpoint pair for the layer-level test.")

    all_records: List[Dict] = []

    for step_a, step_b in pairs:
        checkpoint_a_dir = str(Path(experiment_dir) / f"checkpoint-{step_a}")
        checkpoint_b_dir = str(Path(experiment_dir) / f"checkpoint-{step_b}")
        print(f"[verify_ste_regret:layer] pair {step_a} -> {step_b} (loading checkpoint {step_a} as the base model)")
        model = load_trained_quant_model(checkpoint_a_dir, base_model, w_bits, dtype, device, cache_dir)

        def loss_fn(model=model, calib_batch=calib_batch):
            return causal_lm_loss(model, calib_batch)

        handles = select_handles(model, include_regex=include_regex, exclude_regex=exclude_regex, max_modules=max_modules)
        if not handles:
            raise RuntimeError(f"No modules matched include_regex={include_regex!r} at checkpoint {step_a}")

        for handle in handles:
            print(f"[verify_ste_regret:layer]   module {handle.name} shape={tuple(handle.weight.shape)}")
            record = layer_level_regret(
                handle,
                loss_fn,
                checkpoint_b_dir,
                device,
                dtype,
                hvp_cross_check_enabled=hvp_cross_check_enabled,
                path_hessian_points=path_hessian_points,
            )
            record["checkpoint_step_a"] = step_a
            record["checkpoint_step_b"] = step_b
            all_records.append(record)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return all_records


def run_one_step(
    experiment_dir: str,
    checkpoint_steps: Sequence[int],
    model_preset: Optional[str],
    base_model_name_or_path: Optional[str],
    w_bits: int,
    learning_rate: float,
    include_regex: str,
    exclude_regex: Optional[str],
    max_modules: Optional[int],
    block_size: int,
    num_calib_blocks: int,
    dataset_name: str,
    dataset_config_name: Optional[str],
    dataset_split: str,
    dataset_text_field: str,
    eval_holdout_records: int,
    path_hessian_check_enabled: bool,
    path_hessian_points: int,
    device: str,
    cache_dir: Optional[str],
) -> List[Dict]:
    """Construct and evaluate literal vanilla-STE one-step layer actions."""

    _patch_llama_precision_preserving_ops()
    base_model = _resolve_model_name(model_preset, base_model_name_or_path)
    dtype = torch.float64
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model, cache_dir=cache_dir, padding_side="right"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    calib_batch = build_calibration_batch(
        tokenizer,
        dataset_name,
        dataset_config_name,
        dataset_split,
        eval_holdout_records,
        block_size,
        num_calib_blocks,
        dataset_text_field,
        device,
    )
    print(
        f"[verify_ste_regret:one_step] calibration batch: "
        f"{tuple(calib_batch['input_ids'].shape)}; eta={learning_rate:.6g}"
    )

    records: List[Dict] = []
    for step in checkpoint_steps:
        checkpoint_dir = str(Path(experiment_dir) / f"checkpoint-{step}")
        print(f"[verify_ste_regret:one_step] loading checkpoint {step} from {checkpoint_dir}")
        model = load_trained_quant_model(
            checkpoint_dir, base_model, w_bits, dtype, device, cache_dir
        )

        def loss_fn(model=model, calib_batch=calib_batch):
            return causal_lm_loss(model, calib_batch)

        handles = select_handles(
            model,
            include_regex=include_regex,
            exclude_regex=exclude_regex,
            max_modules=max_modules,
        )
        if not handles:
            raise RuntimeError(
                f"No modules matched include_regex={include_regex!r} at checkpoint {step}"
            )
        for handle in handles:
            print(f"[verify_ste_regret:one_step]   module {handle.name}")
            record = vanilla_one_step_regret(
                handle,
                loss_fn,
                learning_rate=learning_rate,
                path_hessian_points=path_hessian_points,
                path_hessian_check_enabled=path_hessian_check_enabled,
            )
            record["checkpoint_step"] = int(step)
            records.append(record)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return records


# --------------------------------------------------------------------------
# Output writing and summary
# --------------------------------------------------------------------------


def write_outputs(records: List[Dict], out_json: Optional[str], out_csv: Optional[str]) -> None:
    if out_json:
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)
        print(f"[verify_ste_regret] wrote {out_json}")

    if out_csv:
        out_path = Path(out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames: List[str] = []
        seen = set()
        for record in records:
            for key in record.keys():
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
        with out_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(records)
        print(f"[verify_ste_regret] wrote {out_csv}")


def _group_summary(records: List[Dict], key: str) -> None:
    groups: Dict = {}
    for record in records:
        groups.setdefault(record[key], []).append(record)
    for group_key in sorted(groups, key=lambda k: (str(type(k)), k)):
        group_records = groups[group_key]
        positive = sum(1 for r in group_records if r["regret"] > 0)
        mean_regret = sum(r["regret"] for r in group_records) / len(group_records)
        print(
            f"    {key}={group_key}: {positive}/{len(group_records)} positive-regret "
            f"({positive / len(group_records):.1%}), mean regret={mean_regret:.3e}"
        )


def summarize(records: List[Dict], baseline_gaps: Dict[Tuple[int, str], float]) -> None:
    if not records:
        print("[verify_ste_regret] no records collected.")
        return

    total = len(records)
    positive = sum(1 for r in records if r["regret"] > 0)
    mean_regret = sum(r["regret"] for r in records) / total
    print(
        f"[verify_ste_regret] overall: {positive}/{total} sampled STE-preferred crossings have "
        f"positive regret ({positive / total:.1%}); mean regret={mean_regret:.3e}"
    )

    print("[verify_ste_regret] by checkpoint step:")
    _group_summary(records, "checkpoint_step")
    print("[verify_ste_regret] by layer:")
    _group_summary(records, "layer_name")
    print("[verify_ste_regret] by |g_i| decile (0=smallest gradient magnitude):")
    _group_summary(records, "g_abs_decile")

    max_gap = max((abs(v) for v in baseline_gaps.values()), default=0.0)
    print(
        f"[verify_ste_regret] determinism sanity check: max |repeated-baseline loss gap| across "
        f"modules = {max_gap:.3e} (should be ~0; a large value means the forward pass is "
        f"non-deterministic and measured Delta L_i cannot be trusted)."
    )

    with_path_hessian = [r for r in records if r.get("path_avg_a_b2_Hii") is not None]
    if with_path_hessian:
        implied = [2.0 * r["remainder"] for r in with_path_hessian]
        integrated = [r["path_avg_a_b2_Hii"] for r in with_path_hessian]
        start = [r["start_a_b2_Hii"] for r in with_path_hessian]
        diffs = [abs(a - b) for a, b in zip(implied, integrated)]
        start_diffs = [abs(a - b) for a, b in zip(implied, start)]
        print(
            f"[verify_ste_regret] path-Hessian check: {len(with_path_hessian)} coordinates; "
            f"mean |2*remainder - integrated path-average| = {sum(diffs) / len(diffs):.3e}; "
            f"mean error if start Hessian were substituted = {sum(start_diffs) / len(start_diffs):.3e}"
        )


def summarize_layerwise(records: List[Dict]) -> None:
    if not records:
        print("[verify_ste_regret:layer] no records collected.")
        return

    total = len(records)
    positive = sum(1 for r in records if r["regret"] > 0)
    mean_regret = sum(r["regret"] for r in records) / total
    print(
        f"[verify_ste_regret:layer] overall (unscoped): {positive}/{total} layer-checkpoint-pairs have "
        f"positive regret ({positive / total:.1%}); mean regret={mean_regret:.3e}"
    )

    # Prop. 2.3's regret story assumes STE's chosen update always looks good
    # under one-step linearization, i.e. first_order = g.Delta_q <= 0 -- that
    # premise is what makes a later positive delta_L "regret" rather than
    # just an optimizer doing something reasonable. Over a *multi-step*
    # checkpoint gap (thousands of real training steps, not one), Delta q is
    # the actual accumulated trajectory, and first_order can easily come out
    # positive simply because the gradient measured at the start of the gap
    # is stale by the end of it (compounded by Adam's adaptive scaling and
    # LR annealing) -- a generic long-horizon-optimization effect that has
    # nothing to do with quantization. Records with first_order > 0 are not
    # a clean test of the hypothesis and are reported separately so they
    # cannot inflate the headline number.
    scoped = [r for r in records if r["first_order"] <= 0]
    unscoped = [r for r in records if r["first_order"] > 0]

    print(
        f"[verify_ste_regret:layer] {len(unscoped)}/{total} pairs have first_order > 0 "
        f"(Delta q does not point in the checkpoint-A gradient's descent direction -- "
        f"likely long-horizon gradient staleness, not STE/curvature regret; excluded below)."
    )

    if scoped:
        scoped_positive = sum(1 for r in scoped if r["regret"] > 0)
        scoped_mean_regret = sum(r["regret"] for r in scoped) / len(scoped)
        print(
            f"[verify_ste_regret:layer] properly-scoped (first_order <= 0, matches the theory's premise): "
            f"{scoped_positive}/{len(scoped)} pairs have positive regret ({scoped_positive / len(scoped):.1%}); "
            f"mean regret={scoped_mean_regret:.3e}"
        )
    else:
        print("[verify_ste_regret:layer] no properly-scoped (first_order <= 0) pairs to report.")

    print("[verify_ste_regret:layer] per layer / checkpoint pair:")
    for record in sorted(records, key=lambda r: (r["layer_name"], r["checkpoint_step_a"])):
        if record["regret"] > 0:
            flag = " <== positive regret"
        elif record["first_order"] > 0:
            flag = " <== excluded: first_order > 0 (likely gradient staleness, not regret)"
        else:
            flag = ""
        print(
            f"    {record['layer_name']} [{record['checkpoint_step_a']}->{record['checkpoint_step_b']}]: "
            f"|Delta q|={record['delta_q_l2']:.3e} first_order={record['first_order']:.3e} "
            f"delta_L={record['delta_L']:.3e} remainder={record['remainder']:.3e}{flag}"
        )

    max_gap = max((abs(r["baseline_repeat_gap"]) for r in records), default=0.0)
    print(
        f"[verify_ste_regret:layer] determinism sanity check: max |repeated-baseline loss gap| = "
        f"{max_gap:.3e} (should be ~0)."
    )

    with_path_hessian = [r for r in records if r.get("path_avg_delta_q_H_delta_q") is not None]
    if with_path_hessian:
        fd = [2.0 * r["remainder"] for r in with_path_hessian]
        integrated = [r["path_avg_delta_q_H_delta_q"] for r in with_path_hessian]
        diffs = [abs(a - b) for a, b in zip(fd, integrated)]
        rel = [abs(a - b) / max(abs(a), abs(b), 1e-15) for a, b in zip(fd, integrated)]
        print(
            f"[verify_ste_regret:layer] path-Hessian check: {len(with_path_hessian)} layer-checkpoint-pairs; "
            f"mean |2*remainder - integrated path-average| = {sum(diffs) / len(diffs):.3e}, "
            f"mean relative diff = {sum(rel) / len(rel):.3f}"
        )


def summarize_one_step(records: List[Dict]) -> None:
    if not records:
        print("[verify_ste_regret:one_step] no records collected.")
        return

    with_crossings = [r for r in records if r["changed_coordinates"] > 0]
    assumptions_hold = [
        r
        for r in with_crossings
        if r["single_level_crossings_hold"] and r["monotone_direction_holds"]
    ]
    common_step = [r for r in assumptions_hold if r["common_step_size_holds"]]
    harmful = [r for r in assumptions_hold if r["hold_regret"] > 0]
    print(
        f"[verify_ste_regret:one_step] {len(with_crossings)}/{len(records)} layer-block actions "
        f"changed at least one quantized coordinate; {len(assumptions_hold)} satisfy the revised "
        f"draft's monotone single-level premise."
    )
    print(
        f"[verify_ste_regret:one_step] {len(common_step)}/{len(assumptions_hold)} valid actions "
        f"also share one global a_b. Others test the exact row-wise-step generalization used by "
        f"this repository's quantizer."
    )
    if assumptions_hold:
        print(
            f"[verify_ste_regret:one_step] {len(harmful)}/{len(assumptions_hold)} valid actions "
            f"have positive hold regret."
        )

    for record in records:
        flags = []
        if record["changed_coordinates"] == 0:
            flags.append("no crossing")
        if not record["single_level_crossings_hold"]:
            flags.append("multi-level crossing: outside assumption")
        if not record["monotone_direction_holds"]:
            flags.append("direction violation")
        if record["hold_regret"] > 0:
            flags.append("positive hold regret")
        suffix = f" ({'; '.join(flags)})" if flags else ""
        print(
            f"    {record['layer_name']} @ {record['checkpoint_step']}: "
            f"changed={record['changed_coordinates']} first={record['first_order']:.3e} "
            f"curvature={record['curvature_response']:.3e} "
            f"delta_L={record['delta_L']:.3e}{suffix}"
        )


def _parse_checkpoint_steps(checkpoint_steps: Union[str, int, Sequence]) -> List[int]:
    if isinstance(checkpoint_steps, (list, tuple)):
        return [int(step) for step in checkpoint_steps]
    if isinstance(checkpoint_steps, int):
        return [checkpoint_steps]
    return [int(step.strip()) for step in str(checkpoint_steps).split(",") if step.strip()]


def main(
    experiment_dir: str = "exps/large-llama-3-1b-ste-w2",
    checkpoint_steps: Union[str, int, Sequence] = "2000,10000,18000",
    model_preset: str = "llama-3-1b",
    base_model_name_or_path: Optional[str] = None,
    w_bits: int = 2,
    include_regex: str = r"layers\.(0|7|15)\.(self_attn\.q_proj|mlp\.down_proj)$",
    exclude_regex: Optional[str] = None,
    max_modules: Optional[int] = None,
    num_per_decile: int = 20,
    num_deciles: int = 10,
    block_size: int = 256,
    num_calib_blocks: int = 2,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config_name: Optional[str] = None,
    dataset_split: str = "train",
    dataset_text_field: str = "text",
    eval_holdout_records: int = 10000,
    cross_check_probes: int = 10,
    path_hessian_points: int = 5,
    device: str = "cuda",
    cache_dir: Optional[str] = None,
    seed: int = 0,
    out_json: Optional[str] = "results/ste_regret_verification.json",
    out_csv: Optional[str] = "results/ste_regret_verification.csv",
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[verify_ste_regret] CUDA unavailable; falling back to CPU")
        device = "cpu"

    steps = _parse_checkpoint_steps(checkpoint_steps)
    records, baseline_gaps = run(
        experiment_dir=experiment_dir,
        checkpoint_steps=steps,
        model_preset=model_preset,
        base_model_name_or_path=base_model_name_or_path,
        w_bits=w_bits,
        include_regex=include_regex,
        exclude_regex=exclude_regex,
        max_modules=max_modules,
        num_per_decile=num_per_decile,
        num_deciles=num_deciles,
        block_size=block_size,
        num_calib_blocks=num_calib_blocks,
        dataset_name=dataset_name,
        dataset_config_name=dataset_config_name,
        dataset_split=dataset_split,
        dataset_text_field=dataset_text_field,
        eval_holdout_records=eval_holdout_records,
        cross_check_probes=cross_check_probes,
        path_hessian_points=path_hessian_points,
        device=device,
        cache_dir=cache_dir,
        seed=seed,
    )

    write_outputs(records, out_json, out_csv)
    summarize(records, baseline_gaps)


def main_layer(
    experiment_dir: str = "exps/large-llama-3-1b-ste-w2",
    checkpoint_steps: Union[str, int, Sequence] = "2000,10000,18000",
    model_preset: str = "llama-3-1b",
    base_model_name_or_path: Optional[str] = None,
    w_bits: int = 2,
    include_regex: str = r"layers\.(0|7|15)\.(self_attn\.q_proj|mlp\.down_proj)$",
    exclude_regex: Optional[str] = None,
    max_modules: Optional[int] = None,
    block_size: int = 256,
    num_calib_blocks: int = 2,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config_name: Optional[str] = None,
    dataset_split: str = "train",
    dataset_text_field: str = "text",
    eval_holdout_records: int = 10000,
    hvp_cross_check_enabled: bool = True,
    path_hessian_points: int = 5,
    device: str = "cuda",
    cache_dir: Optional[str] = None,
    out_json: Optional[str] = "results/ste_regret_verification_layerwise.json",
    out_csv: Optional[str] = "results/ste_regret_verification_layerwise.csv",
):
    """Layer-level (aggregate, non-diagonal) STE regret test.

    checkpoint_steps are sorted and consecutive pairs are formed (e.g.
    "2000,10000,18000" -> pairs (2000,10000) and (10000,18000)); pass more
    steps (e.g. all of "2000,4000,...,18000") for a finer-grained trend.
    Complements `main` (the single-coordinate, diagonal-only test): this one
    tests the whole layer's actual multi-coordinate STE update at once, so
    it captures cross-coordinate curvature terms the coordinate-level test
    discards, and should show a larger, easier-to-detect effect if one is
    there.
    """

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[verify_ste_regret:layer] CUDA unavailable; falling back to CPU")
        device = "cpu"

    steps = _parse_checkpoint_steps(checkpoint_steps)
    records = run_layerwise(
        experiment_dir=experiment_dir,
        checkpoint_steps=steps,
        model_preset=model_preset,
        base_model_name_or_path=base_model_name_or_path,
        w_bits=w_bits,
        include_regex=include_regex,
        exclude_regex=exclude_regex,
        max_modules=max_modules,
        block_size=block_size,
        num_calib_blocks=num_calib_blocks,
        dataset_name=dataset_name,
        dataset_config_name=dataset_config_name,
        dataset_split=dataset_split,
        dataset_text_field=dataset_text_field,
        eval_holdout_records=eval_holdout_records,
        hvp_cross_check_enabled=hvp_cross_check_enabled,
        path_hessian_points=path_hessian_points,
        device=device,
        cache_dir=cache_dir,
    )

    write_outputs(records, out_json, out_csv)
    summarize_layerwise(records)


def main_one_step(
    experiment_dir: str = "exps/large-llama-3-1b-ste-w2",
    checkpoint_steps: Union[str, int, Sequence] = "2000,10000,16000",
    model_preset: str = "llama-3-1b",
    base_model_name_or_path: Optional[str] = None,
    w_bits: int = 2,
    learning_rate: float = 2e-5,
    include_regex: str = r"layers\.(0|7|15)\.(self_attn\.q_proj|mlp\.down_proj)$",
    exclude_regex: Optional[str] = None,
    max_modules: Optional[int] = None,
    block_size: int = 256,
    num_calib_blocks: int = 2,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    dataset_config_name: Optional[str] = None,
    dataset_split: str = "train",
    dataset_text_field: str = "text",
    eval_holdout_records: int = 10000,
    path_hessian_check_enabled: bool = True,
    path_hessian_points: int = 5,
    device: str = "cuda",
    cache_dir: Optional[str] = None,
    out_json: Optional[str] = "results/ste_regret_verification_one_step.json",
    out_csv: Optional[str] = "results/ste_regret_verification_one_step.csv",
):
    """Verify the revised draft using its literal vanilla one-step action."""

    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[verify_ste_regret:one_step] CUDA unavailable; falling back to CPU")
        device = "cpu"
    records = run_one_step(
        experiment_dir=experiment_dir,
        checkpoint_steps=_parse_checkpoint_steps(checkpoint_steps),
        model_preset=model_preset,
        base_model_name_or_path=base_model_name_or_path,
        w_bits=w_bits,
        learning_rate=learning_rate,
        include_regex=include_regex,
        exclude_regex=exclude_regex,
        max_modules=max_modules,
        block_size=block_size,
        num_calib_blocks=num_calib_blocks,
        dataset_name=dataset_name,
        dataset_config_name=dataset_config_name,
        dataset_split=dataset_split,
        dataset_text_field=dataset_text_field,
        eval_holdout_records=eval_holdout_records,
        path_hessian_check_enabled=path_hessian_check_enabled,
        path_hessian_points=path_hessian_points,
        device=device,
        cache_dir=cache_dir,
    )
    write_outputs(records, out_json, out_csv)
    summarize_one_step(records)


if __name__ == "__main__":
    fire.Fire({"one_step": main_one_step, "coordinate": main, "layer": main_layer})
