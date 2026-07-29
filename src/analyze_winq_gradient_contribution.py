"""Measure gradient carried by weights reactivated by one WinQ interpolation.

For a fixed checkpoint and fixed calibration batches this script performs two
backward passes, without an optimizer step:

1. original latent W;
2. W <- r W + (1-r) Q(W), using deterministic Q(W).

If Q(W) is unchanged, both passes have the same forward model.  The difference
in latent-weight gradients then comes from the changed clipped-STE Jacobian.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import torch
import transformers
from safetensors.torch import load_file

from algorithms.adapters import iter_quantized_weight_handles
from analyze_winq_clip_activation import ste_active_mask
from large_qat.data import TextBlockIterableDataset
from large_qat.models import quantize_lm_projection_linears
from large_qat.train import _configure_winq_config, _initialize_weight_clip_values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure gradients on clipped weights reactivated by WinQ."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--reinit_alpha", type=float, default=0.4)
    parser.add_argument("--num_batches", type=int, default=4)
    parser.add_argument("--block_size", type=int, default=1024)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--include_regex", default=None)
    parser.add_argument("--exclude_regex", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.0 <= args.reinit_alpha <= 1.0:
        parser.error("--reinit_alpha must be in [0, 1]")
    if args.num_batches <= 0:
        parser.error("--num_batches must be positive")
    if args.block_size <= 1:
        parser.error("--block_size must be greater than 1")
    return args


def load_run_config(checkpoint_dir: Path) -> tuple[dict, Path]:
    for directory in (checkpoint_dir.parent, *checkpoint_dir.parents):
        path = directory / "large_run_config.json"
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                return json.load(handle), path
    raise FileNotFoundError("Could not find large_run_config.json above checkpoint")


def load_model(
    checkpoint_dir: Path,
    run_config: dict,
    device: str,
    cache_dir: Optional[str],
    dtype_override: Optional[torch.dtype] = None,
    attn_implementation: Optional[str] = None,
    initialize_from_base_model: bool = False,
) -> torch.nn.Module:
    model_args_dict = run_config["model_args"]
    training_args_dict = run_config["training_args"]
    base_model = model_args_dict["input_model_name_or_path"]
    bf16 = bool(training_args_dict.get("bf16", True))
    training_dtype = torch.bfloat16 if bf16 else torch.float32
    dtype = dtype_override or training_dtype
    # A virtual checkpoint-0 must reproduce the dtype in which training built
    # and initialized the model. Convert it to the requested analysis dtype only
    # after QAT scale initialization.
    load_dtype = training_dtype if initialize_from_base_model else dtype

    config = transformers.AutoConfig.from_pretrained(base_model, cache_dir=cache_dir)
    model_args = SimpleNamespace(**model_args_dict)
    qat_args = SimpleNamespace(
        qat_baseline=training_args_dict.get("qat_baseline", "ste"),
        aqg_sigma_step_ratio=training_args_dict.get("aqg_sigma_step_ratio", 0.25),
        aqg_gaussian_truncation=training_args_dict.get(
            "aqg_gaussian_truncation", 6.0
        ),
        aqg_analytic_scale_response=training_args_dict.get(
            "aqg_analytic_scale_response", True
        ),
        aqg_weight_backward=training_args_dict.get(
            "aqg_weight_backward"
        ),
        aqg_scale_backward=training_args_dict.get(
            "aqg_scale_backward"
        ),
        jacquant_group_size=training_args_dict.get("jacquant_group_size", 128),
        # Diagnostics are deterministic even if a source WinQ run used noise.
        winq_noise_sigma=0.0,
        winq_clip_noise_sigma=0.0,
        winq_noise_location="none",
        winq_freeze_noise=False,
    )
    _configure_winq_config(config, model_args, qat_args)
    load_kwargs = dict(
        config=config,
        cache_dir=cache_dir,
        torch_dtype=load_dtype,
        low_cpu_mem_usage=True,
    )
    if attn_implementation is not None:
        load_kwargs["attn_implementation"] = attn_implementation
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base_model, **load_kwargs
    )
    quantize_lm_projection_linears(model, int(model_args.w_bits), config)
    if bool(model_args.share_embedding):
        model.tie_weights()

    if initialize_from_base_model:
        # Match large_qat.train immediately after the pretrained model's Linear
        # layers are replaced by their QAT counterparts and before Trainer
        # performs any optimizer step.
        if not bool(model_args_dict.get("contain_weight_clip_val", False)):
            _initialize_weight_clip_values(model, int(model_args.w_bits))
    else:
        model_path = checkpoint_dir / "model.safetensors"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        state_dict = load_file(str(model_path), device="cpu")
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected checkpoint keys: {unexpected[:10]}")
        non_tied_missing = [name for name in missing if name != "lm_head.weight"]
        if non_tied_missing:
            raise RuntimeError(f"Missing checkpoint keys: {non_tied_missing[:10]}")
        del state_dict
        gc.collect()

    model.config.use_cache = False
    model.to(device=device, dtype=dtype)
    # Evaluation mode removes dropout while retaining autograd.  The QAT
    # quantizers remain active because they are explicit modules/functions.
    model.eval()
    return model


def build_calibration_batches(
    run_config: dict,
    tokenizer,
    block_size: int,
    num_batches: int,
    cache_dir: Optional[str],
) -> list[dict[str, torch.Tensor]]:
    data_args = run_config["data_args"]
    if data_args.get("train_jsonl") is not None:
        raise ValueError(
            "This diagnostic currently expects dataset_name streaming data, not train_jsonl."
        )
    from datasets import load_dataset

    kwargs = {
        "path": data_args["dataset_name"],
        "name": data_args.get("dataset_config_name"),
        "split": data_args.get("dataset_split", "train"),
        "streaming": True,
        "cache_dir": cache_dir,
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    dataset = load_dataset(**kwargs)
    heldout = dataset.take(int(data_args.get("eval_holdout_records", 10000)))
    block_dataset = TextBlockIterableDataset(
        heldout,
        tokenizer,
        block_size=block_size,
        text_field=data_args.get("dataset_text_field", "text"),
    )
    batches = []
    for block in block_dataset:
        batches.append(
            {
                "input_ids": block["input_ids"].unsqueeze(0),
                "labels": block["labels"].unsqueeze(0),
            }
        )
        if len(batches) >= num_batches:
            break
    block_dataset.close()
    if len(batches) != num_batches:
        raise RuntimeError(f"Requested {num_batches} batches, produced {len(batches)}")
    return batches


def select_handles(model, include_regex: Optional[str], exclude_regex: Optional[str]):
    include = re.compile(include_regex) if include_regex else None
    exclude = re.compile(exclude_regex) if exclude_regex else None
    handles = []
    for handle in iter_quantized_weight_handles(model):
        if include and not include.search(handle.name):
            continue
        if exclude and exclude.search(handle.name):
            continue
        handles.append(handle)
    if not handles:
        raise ValueError("No quantized weight modules matched the filters")
    return handles


@torch.no_grad()
def find_rescued_indices(handles, reinit_alpha: float) -> dict[str, torch.Tensor]:
    rescued = {}
    for handle in handles:
        clip = handle.module.weight_clip_val
        q_weight = handle.quantized_weight()
        active_before = ste_active_mask(handle.weight, clip, handle.module.w_bits)
        virtual_after = handle.weight.clone()
        virtual_after.mul_(reinit_alpha).add_(
            q_weight, alpha=1.0 - reinit_alpha
        )
        active_after = ste_active_mask(virtual_after, clip, handle.module.w_bits)
        mask = (~active_before) & active_after
        rescued[handle.name] = torch.nonzero(
            mask.reshape(-1), as_tuple=False
        ).reshape(-1).cpu()
    return rescued


def backward_fixed_batches(
    model: torch.nn.Module,
    batches: list[dict[str, torch.Tensor]],
    device: str,
) -> list[float]:
    model.zero_grad(set_to_none=True)
    losses = []
    scale = 1.0 / len(batches)
    for cpu_batch in batches:
        batch = {key: value.to(device) for key, value in cpu_batch.items()}
        loss = model(**batch).loss
        losses.append(float(loss.detach().float().item()))
        (loss * scale).backward()
        del batch, loss
    return losses


def raw_gradient_stats(
    handles,
    rescued_indices: dict[str, torch.Tensor],
) -> tuple[dict[str, float], list[dict[str, float]]]:
    totals = {
        "numel": 0,
        "rescued_count": 0,
        "grad_sq_all": 0.0,
        "grad_sq_rescued": 0.0,
        "grad_abs_all": 0.0,
        "grad_abs_rescued": 0.0,
        "grad_nonzero_all": 0,
        "grad_nonzero_rescued": 0,
    }
    rows = []
    for handle in handles:
        grad = handle.weight.grad
        if grad is None:
            raise RuntimeError(f"No weight gradient for {handle.name}")
        flat = grad.detach().reshape(-1)
        indices = rescued_indices[handle.name].to(flat.device)
        rescued_grad = flat.index_select(0, indices)
        row = {
            "layer": handle.name,
            "numel": flat.numel(),
            "rescued_count": indices.numel(),
            "grad_sq_all": float(flat.float().square().sum().item()),
            "grad_sq_rescued": float(rescued_grad.float().square().sum().item()),
            "grad_abs_all": float(flat.float().abs().sum().item()),
            "grad_abs_rescued": float(rescued_grad.float().abs().sum().item()),
            "grad_nonzero_all": int(torch.count_nonzero(flat).item()),
            "grad_nonzero_rescued": int(torch.count_nonzero(rescued_grad).item()),
        }
        rows.append(row)
        for key in totals:
            totals[key] += row[key]
    return totals, rows


def safe_fraction(numerator: float, denominator: float) -> Optional[float]:
    return numerator / denominator if denominator else None


def finalize_gradient_stats(raw: dict[str, float]) -> dict[str, object]:
    numel = int(raw["numel"])
    rescued_count = int(raw["rescued_count"])
    other_count = numel - rescued_count
    grad_sq_other = raw["grad_sq_all"] - raw["grad_sq_rescued"]
    grad_abs_other = raw["grad_abs_all"] - raw["grad_abs_rescued"]
    rescued_mean_sq = safe_fraction(raw["grad_sq_rescued"], rescued_count)
    other_mean_sq = safe_fraction(grad_sq_other, other_count)
    rescued_mean_abs = safe_fraction(raw["grad_abs_rescued"], rescued_count)
    other_mean_abs = safe_fraction(grad_abs_other, other_count)
    return {
        **raw,
        "rescued_fraction_all_weights": safe_fraction(rescued_count, numel),
        "rescued_gradient_energy_fraction": safe_fraction(
            raw["grad_sq_rescued"], raw["grad_sq_all"]
        ),
        "rescued_gradient_l1_fraction": safe_fraction(
            raw["grad_abs_rescued"], raw["grad_abs_all"]
        ),
        "rescued_gradient_nonzero_fraction": safe_fraction(
            raw["grad_nonzero_rescued"], rescued_count
        ),
        "rescued_gradient_mean_square": rescued_mean_sq,
        "other_gradient_mean_square": other_mean_sq,
        "rescued_to_other_mean_square_ratio": (
            safe_fraction(rescued_mean_sq, other_mean_sq)
            if rescued_mean_sq is not None and other_mean_sq is not None
            else None
        ),
        "rescued_gradient_mean_abs": rescued_mean_abs,
        "other_gradient_mean_abs": other_mean_abs,
        "rescued_to_other_mean_abs_ratio": (
            safe_fraction(rescued_mean_abs, other_mean_abs)
            if rescued_mean_abs is not None and other_mean_abs is not None
            else None
        ),
    }


@torch.no_grad()
def apply_winq_and_check_codes(handles, reinit_alpha: float) -> dict[str, int]:
    total = 0
    changed = 0
    for handle in handles:
        q_before = handle.quantized_weight()
        handle.weight.mul_(reinit_alpha).add_(
            q_before, alpha=1.0 - reinit_alpha
        )
        handle.reset_noise()
        q_after = handle.quantized_weight()
        total += q_before.numel()
        changed += int(torch.count_nonzero(q_before != q_after).item())
    return {"quantized_numel": total, "quantized_changed": changed}


def combine_layer_rows(pre_rows, post_rows) -> list[dict[str, object]]:
    pre_by_name = {row["layer"]: row for row in pre_rows}
    combined = []
    for post in post_rows:
        name = post["layer"]
        pre = pre_by_name[name]
        pre_final = finalize_gradient_stats(pre)
        post_final = finalize_gradient_stats(post)
        combined.append(
            {
                "layer": name,
                **{f"pre_{key}": value for key, value in pre_final.items() if key != "layer"},
                **{f"post_{key}": value for key, value in post_final.items() if key != "layer"},
            }
        )
    return combined


def compare_gradient_totals(pre: dict[str, float], post: dict[str, float]) -> dict[str, object]:
    pre_other_sq = pre["grad_sq_all"] - pre["grad_sq_rescued"]
    post_other_sq = post["grad_sq_all"] - post["grad_sq_rescued"]
    added_sq = post["grad_sq_all"] - pre["grad_sq_all"]
    return {
        "total_gradient_energy_ratio_post_to_pre": safe_fraction(
            post["grad_sq_all"], pre["grad_sq_all"]
        ),
        "total_gradient_energy_relative_increase": safe_fraction(
            added_sq, pre["grad_sq_all"]
        ),
        "rescued_gradient_energy_vs_pre_total": safe_fraction(
            post["grad_sq_rescued"], pre["grad_sq_all"]
        ),
        "nonrescued_gradient_energy_pre": pre_other_sq,
        "nonrescued_gradient_energy_post": post_other_sq,
        "nonrescued_gradient_energy_relative_delta": safe_fraction(
            post_other_sq - pre_other_sq, pre_other_sq
        ),
        "pre_rescued_gradient_energy": pre["grad_sq_rescued"],
        "post_rescued_gradient_energy": post["grad_sq_rescued"],
    }


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    checkpoint_dir = Path(args.checkpoint).expanduser().resolve()
    run_config, run_config_path = load_run_config(checkpoint_dir)
    cache_dir = args.cache_dir or run_config["training_args"].get("cache_dir")
    model = load_model(checkpoint_dir, run_config, args.device, cache_dir)
    model_args = run_config["model_args"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_args["input_model_name_or_path"],
        cache_dir=cache_dir,
        model_max_length=args.block_size,
        padding_side="right",
        add_bos_token=bool(model_args.get("add_bos_token", False)),
        add_eos_token=bool(model_args.get("add_eos_token", False)),
    )
    batches = build_calibration_batches(
        run_config,
        tokenizer,
        args.block_size,
        args.num_batches,
        cache_dir,
    )
    handles = select_handles(model, args.include_regex, args.exclude_regex)
    rescued_indices = find_rescued_indices(handles, args.reinit_alpha)

    pre_losses = backward_fixed_batches(model, batches, args.device)
    pre_raw, pre_layer_raw = raw_gradient_stats(handles, rescued_indices)
    pre_summary = finalize_gradient_stats(pre_raw)

    code_stats = apply_winq_and_check_codes(handles, args.reinit_alpha)
    post_losses = backward_fixed_batches(model, batches, args.device)
    post_raw, post_layer_raw = raw_gradient_stats(handles, rescued_indices)
    post_summary = finalize_gradient_stats(post_raw)

    loss_deltas = [post - pre for pre, post in zip(pre_losses, post_losses)]
    result = {
        "analysis_version": 1,
        "checkpoint": str(checkpoint_dir),
        "run_config": str(run_config_path),
        "reinit_alpha": args.reinit_alpha,
        "device": args.device,
        "model_mode": "eval_with_grad",
        "num_batches": args.num_batches,
        "block_size": args.block_size,
        "denominator": "gradients of selected quantized latent weights",
        "pre_losses": pre_losses,
        "post_losses": post_losses,
        "loss_deltas": loss_deltas,
        "max_absolute_loss_delta": max(abs(value) for value in loss_deltas),
        **code_stats,
        "quantized_changed_fraction": safe_fraction(
            code_stats["quantized_changed"], code_stats["quantized_numel"]
        ),
        "pre_winq_gradient": pre_summary,
        "post_winq_gradient": post_summary,
        "gradient_comparison": compare_gradient_totals(pre_raw, post_raw),
        "layers": combine_layer_rows(pre_layer_raw, post_layer_raw),
    }

    alpha_label = format(args.reinit_alpha, "g").replace(".", "p")
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else checkpoint_dir / f"winq_gradient_contribution_alpha_{alpha_label}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "winq_gradient_contribution.json"
    csv_path = output_dir / "winq_gradient_contribution_layers.csv"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result["layers"][0].keys()))
        writer.writeheader()
        writer.writerows(result["layers"])

    print(json.dumps({
        "max_absolute_loss_delta": result["max_absolute_loss_delta"],
        "quantized_changed_fraction": result["quantized_changed_fraction"],
        "pre_winq_gradient": pre_summary,
        "post_winq_gradient": post_summary,
        "gradient_comparison": result["gradient_comparison"],
    }, indent=2))
    print(f"Wrote {json_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
