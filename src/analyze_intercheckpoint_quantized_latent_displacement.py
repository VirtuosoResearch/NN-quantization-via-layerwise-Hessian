"""Measure net latent and actual quantized displacement between checkpoints."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path

import torch

from analyze_minibatch_quantized_jump_coherence import restore_checkpoint_alpha_dtypes
from analyze_one_step_qat_optimization_fidelity import checkpoint_step, selected_handles
from analyze_one_step_residual_directional_exposure import snapshot_selected_endpoints
from analyze_winq_gradient_contribution import load_model, load_run_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint_a", required=True)
    p.add_argument("--checkpoint_b", required=True)
    p.add_argument("--include_regex", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--cache_dir", default=None)
    p.add_argument("--output_dir", required=True)
    return p.parse_args()


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


@torch.no_grad()
def measure(handles, old_w, old_q, device):
    dimension = 0
    w_sq = q_sq = e_sq = dot = 0.0
    rows = []
    for handle in handles:
        name = handle.name
        if name not in old_w:
            raise KeyError(f"Layer {name} absent from first checkpoint")
        handle.reset_noise()
        w0 = old_w[name].to(device=device).float()
        q0 = old_q[name].to(device=device).float()
        w1 = handle.weight.detach().float()
        q1 = handle.quantized_weight().detach().float()
        dw, dq = w1 - w0, q1 - q0
        residual = dq - dw
        n = dw.numel()
        lw = float(dw.square().sum(dtype=torch.float64).item())
        lq = float(dq.square().sum(dtype=torch.float64).item())
        le = float(residual.square().sum(dtype=torch.float64).item())
        ld = float((dw * dq).sum(dtype=torch.float64).item())
        dimension += n; w_sq += lw; q_sq += lq; e_sq += le; dot += ld
        rows.append({
            "layer_name": name,
            "numel": n,
            "latent_displacement_energy": lw / n,
            "quantized_displacement_energy": lq / n,
            "raw_residual_energy": le / n,
            "latent_displacement_rms": math.sqrt(lw / n),
            "quantized_displacement_rms": math.sqrt(lq / n),
            "raw_residual_rms": math.sqrt(le / n),
            "quantized_to_latent_rms_ratio": math.sqrt(lq / lw) if lw else None,
            "delta_q_delta_w_cosine": ld / math.sqrt(lw * lq) if lw and lq else None,
        })
    if dimension == 0:
        raise RuntimeError("No selected quantized weights")
    ew, eq, ee = w_sq / dimension, q_sq / dimension, e_sq / dimension
    return {
        "dimension": dimension,
        "latent_displacement_energy": ew,
        "quantized_displacement_energy": eq,
        "raw_residual_energy": ee,
        "latent_displacement_rms": math.sqrt(ew),
        "quantized_displacement_rms": math.sqrt(eq),
        "raw_residual_rms": math.sqrt(ee),
        "quantized_to_latent_energy_ratio": eq / ew if ew else None,
        "quantized_to_latent_rms_ratio": math.sqrt(eq / ew) if ew else None,
        "residual_to_latent_energy_ratio": ee / ew if ew else None,
        "residual_to_latent_rms_ratio": math.sqrt(ee / ew) if ew else None,
        "delta_q_delta_w_cosine": dot / math.sqrt(w_sq * q_sq) if w_sq and q_sq else None,
        "rms_magnitude_gap": abs(math.sqrt(eq) - math.sqrt(ew)),
    }, rows


def main():
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    a = Path(args.checkpoint_a).expanduser().resolve()
    b = Path(args.checkpoint_b).expanduser().resolve()
    step_a, step_b = checkpoint_step(a), checkpoint_step(b)
    if step_b <= step_a:
        raise ValueError("checkpoint_b must be later than checkpoint_a")
    if a.parent.name != b.parent.name:
        raise ValueError("Both checkpoints must belong to the same experiment")
    config_a, config_path_a = load_run_config(a)
    config_b, config_path_b = load_run_config(b)
    cache_dir = args.cache_dir or config_a["training_args"].get("cache_dir")

    model_a = load_model(a, config_a, args.device, cache_dir)
    all_a = selected_handles(model_a, None)
    alpha_dtype_a = restore_checkpoint_alpha_dtypes(a, all_a)
    handles_a = selected_handles(model_a, args.include_regex)
    names_a = [h.name for h in handles_a]
    old_w, old_q = snapshot_selected_endpoints(handles_a)
    del handles_a, all_a, model_a
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model_b = load_model(b, config_b, args.device, cache_dir)
    all_b = selected_handles(model_b, None)
    alpha_dtype_b = restore_checkpoint_alpha_dtypes(b, all_b)
    handles_b = selected_handles(model_b, args.include_regex)
    if [h.name for h in handles_b] != names_a:
        raise RuntimeError("Quantized layer order differs between checkpoints")
    metrics, layer_rows = measure(handles_b, old_w, old_q, device)
    gap = step_b - step_a
    metrics["latent_displacement_rms_per_optimizer_step"] = metrics["latent_displacement_rms"] / gap
    metrics["quantized_displacement_rms_per_optimizer_step"] = metrics["quantized_displacement_rms"] / gap
    metrics["raw_residual_rms_per_optimizer_step"] = metrics["raw_residual_rms"] / gap

    out = Path(args.output_dir).expanduser().resolve(); out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "intercheckpoint_displacement_layers.csv", layer_rows)
    result = {
        "analysis_version": 1,
        "definition": "Delta W=W_b-W_a; Delta Q=Q_alpha_b(W_b)-Q_alpha_a(W_a); e_raw=Delta Q-Delta W",
        "interpretation": "Endpoint displacement over saved checkpoints; no additional optimizer step is executed",
        "experiment": a.parent.name,
        "checkpoint_a": str(a), "checkpoint_b": str(b),
        "checkpoint_step_a": step_a, "checkpoint_step_b": step_b,
        "optimizer_step_gap": gap,
        "run_config_a": str(config_path_a), "run_config_b": str(config_path_b),
        "native_qat_baseline": config_a["training_args"].get("qat_baseline", "ste"),
        "w_bits": config_a["model_args"]["w_bits"],
        "alpha_endpoint": "each checkpoint uses its own saved learned alpha",
        "checkpoint_alpha_dtypes_a": alpha_dtype_a,
        "checkpoint_alpha_dtypes_b": alpha_dtype_b,
        "metrics": metrics,
        "selected_quantized_layers": len(handles_b),
    }
    path = out / "intercheckpoint_quantized_latent_displacement.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"experiment": a.parent.name, "steps": [step_a, step_b], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
