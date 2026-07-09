from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from algorithms.adapters import configure_small_model_winq_noise
from analysis.bit_config import apply_layerwise_bit_config
from data.utils import DataReader, get_dataset
from models.quantization import SLQ
from config.model_sizes import MODEL_SIZE_PRESETS
from models.utils import get_model
from optim.utils import load_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_CONFIG_KEYS = (
    "dataset",
    "datasets_dir",
    "hf_cache_dir",
    "data_seed",
    "batch_size",
    "acc_steps",
    "model",
    "model_size",
    "n_head",
    "n_layer",
    "n_embd",
    "multiple_of",
    "vocab_size",
    "tokenizer",
    "parallel_block",
    "rmsnorm_eps",
    "bias",
    "mlp_dim_exp_factor",
    "qat_baseline",
    "w_bits",
    "a_bits",
    "w_quant",
    "a_quant",
    "w_quant_kwargs",
    "a_quant_kwargs",
    "dtype",
    "sequence_length",
)

DATASET_NAMES = (
    "slimpajama_chunk1",
    "shakespeare-char",
    "openwebtext2",
    "redpajamav2",
    "slimpajama",
    "redpajama",
    "arxiv2000",
    "wikitext",
    "arxiv+wiki",
    "arxiv",
    "c4",
)

QAT_BASELINES = ("quest", "ste", "cage", "winq", "lotion", "rat")
MODEL_SIZE_TOKENS = tuple(
    sorted(MODEL_SIZE_PRESETS.keys(), key=len, reverse=True)
)
MODEL_NAMES = ("llama", "base")


class LanguageModelLogits(nn.Module):
    """Expose all-token logits for SLQ's model matvec helpers."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        logits = self.model(idx, all_logits=True)["logits"]
        return logits.reshape(-1, logits.shape[-1])


def language_model_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, targets.reshape(-1), ignore_index=-1)


def training_language_model_loss(
    model: nn.Module,
    idx: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    return model(idx, targets=targets)["loss"]


def training_type_context(cfg: argparse.Namespace, device: str):
    if "cuda" not in str(device):
        return nullcontext()
    return torch.amp.autocast(
        device_type="cuda",
        dtype={
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[cfg.dtype],
    )


def configure_training_forward_state(model: nn.Module, cfg: argparse.Namespace) -> None:
    layerwise_bit_config = getattr(cfg, "layerwise_bit_config", None)
    if layerwise_bit_config:
        apply_layerwise_bit_config(
            model,
            layerwise_bit_config,
            strict=getattr(cfg, "layerwise_bit_config_strict", False),
        )
    if getattr(cfg, "qat_baseline", None) == "winq":
        configure_small_model_winq_noise(
            model,
            sigma=cfg.winq_noise_sigma,
            location=cfg.winq_noise_location,
            freeze=cfg.winq_freeze_noise,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Estimate checkpoint Fisher/Hessian eigen spectrum with SLQ."
    )
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "spectrum")
    parser.add_argument("--mode", choices=["hessian", "fisher"], default="hessian")
    parser.add_argument("--num-lanczos", type=int, default=100)
    parser.add_argument("--num-probes", type=int, default=3)
    parser.add_argument(
        "--num-batches",
        type=int,
        default=None,
        help="Number of training microbatches used for curvature. Defaults to checkpoint cfg.acc_steps.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Microbatch size. Defaults to checkpoint cfg.batch_size.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=None,
        help="Sequence length. Defaults to checkpoint cfg.sequence_length.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reorthogonalize", action="store_true")
    parser.add_argument("--plot-bins", type=int, default=50)

    parser.add_argument("--dataset", default="slimpajama")
    parser.add_argument("--datasets-dir", type=Path, default=REPO_ROOT.parent / "dataset")
    parser.add_argument(
        "--hf-cache-dir",
        type=Path,
        default=REPO_ROOT.parent / "dataset" / ".hf_cache",
    )
    parser.add_argument("--data-seed", type=int, default=1337)
    parser.add_argument("--split", choices=["train", "val"], default="val")

    parser.add_argument("--model", choices=["base", "llama"], default="llama")
    parser.add_argument("--model-size", default="30M")
    parser.add_argument("--qat-baseline", default="ste")
    parser.add_argument("--w-bits", type=int, default=1)
    parser.add_argument("--a-bits", type=int, default=8)
    parser.add_argument("--w-quant", default=None)
    parser.add_argument("--a-quant", default=None)
    parser.add_argument("--dtype", default="bfloat16")
    return parser.parse_args()


def make_model_config(
    args: argparse.Namespace,
    checkpoint_values: dict[str, Any],
) -> argparse.Namespace:
    import config

    def value(name: str, default: Any = None) -> Any:
        candidate = checkpoint_values.get(name)
        if candidate is not None:
            return candidate
        candidate = getattr(args, name, None)
        if candidate is not None:
            return candidate
        return default

    config_args = [
        "--dataset",
        str(value("dataset", "slimpajama")),
        "--datasets-dir",
        str(value("datasets_dir", REPO_ROOT.parent / "dataset")),
        "--hf-cache-dir",
        str(value("hf_cache_dir", REPO_ROOT.parent / "dataset" / ".hf_cache")),
        "--data-seed",
        str(value("data_seed", args.data_seed)),
        "--model",
        str(value("model", "llama")),
        "--qat-baseline",
        str(value("qat_baseline", "ste")),
        "--w-bits",
        str(value("w_bits", args.w_bits)),
        "--a-bits",
        str(value("a_bits", args.a_bits)),
        "--batch-size",
        str(effective_batch_size_from_values(args, checkpoint_values)),
        "--sequence-length",
        str(value("sequence_length", args.sequence_length or 512)),
        "--dtype",
        str(value("dtype", args.dtype)),
        "--device",
        _config_device_index(args.device),
    ]

    optional_args = {
        "model_size": "--model-size",
        "n_head": "--n-head",
        "n_layer": "--n-layer",
        "n_embd": "--n-embd",
        "multiple_of": "--multiple-of",
        "vocab_size": "--vocab-size",
        "tokenizer": "--tokenizer",
        "rmsnorm_eps": "--rmsnorm-eps",
        "mlp_dim_exp_factor": "--mlp-dim-exp-factor",
        "w_quant": "--w-quant",
        "a_quant": "--a-quant",
        "w_quant_kwargs": "--w-quant-kwargs",
        "a_quant_kwargs": "--a-quant-kwargs",
    }
    for key, option in optional_args.items():
        if key not in checkpoint_values:
            continue
        raw_value = checkpoint_values[key]
        if raw_value is None:
            continue
        if key.endswith("_kwargs") and not isinstance(raw_value, str):
            raw_value = json.dumps(raw_value)
        config_args.extend([option, str(raw_value)])

    if checkpoint_values.get("parallel_block"):
        config_args.append("--parallel-block")
    if checkpoint_values.get("bias"):
        config_args.extend(["--bias", "True"])

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--config_format", default="base", choices=config.registered_formats())
    namespace, remaining = parser.parse_known_args([])
    cfg = config.parse_args_with_format(
        format=namespace.config_format,
        base_parser=parser,
        args=config_args + remaining,
        namespace=namespace,
    )
    cfg._checkpoint_config_values = checkpoint_values
    return cfg


def _apply_quantizer_overrides(cfg: argparse.Namespace, args: argparse.Namespace) -> None:
    """Explicit --w-quant/--a-quant CLI values win over checkpoint config.

    Needed to measure e.g. a LOTION checkpoint (identity forward in train
    mode) in the same STE fake-quant loss landscape as the other baselines.
    """
    if getattr(args, "w_quant", None):
        cfg.w_quant = args.w_quant
    if getattr(args, "a_quant", None):
        cfg.a_quant = args.a_quant


def make_checkpoint_config(
    ckpt_path: Path,
    args: argparse.Namespace,
) -> tuple[argparse.Namespace, dict[str, Any]]:
    summary_args, summary_path = load_checkpoint_summary_args(ckpt_path)
    if summary_args is not None:
        cfg = argparse.Namespace(**summary_args)
        cfg.device = args.device
        cfg._checkpoint_config_values = summary_args
        metadata = {
            "config_sources": {"training_cfg": "summary.json", "device": "runtime"},
            "summary_path": str(summary_path),
            "inferred_from_path": infer_config_from_checkpoint_path(ckpt_path),
        }
        _apply_quantizer_overrides(cfg, args)
        return cfg, metadata

    checkpoint_values, metadata = checkpoint_config_values(ckpt_path, args)
    cfg = make_model_config(args, checkpoint_values)
    _apply_quantizer_overrides(cfg, args)
    return cfg, metadata


def checkpoint_config_values(
    ckpt_path: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    values: dict[str, Any] = {}
    sources: dict[str, str] = {}

    summary_args, summary_path = load_checkpoint_summary_args(ckpt_path)
    if summary_args is not None:
        for key in CHECKPOINT_CONFIG_KEYS:
            if key in summary_args and summary_args[key] is not None:
                values[key] = summary_args[key]
                sources[key] = "summary.json"

    inferred = infer_config_from_checkpoint_path(ckpt_path)
    for key, inferred_value in inferred.items():
        if key not in values and inferred_value is not None:
            values[key] = inferred_value
            sources[key] = "checkpoint_path"

    cli_fallbacks = {
        "dataset": args.dataset,
        "datasets_dir": str(args.datasets_dir),
        "hf_cache_dir": str(args.hf_cache_dir),
        "data_seed": args.data_seed,
        "batch_size": args.batch_size,
        "model": args.model,
        "model_size": args.model_size,
        "qat_baseline": args.qat_baseline,
        "w_bits": args.w_bits,
        "a_bits": args.a_bits,
        "w_quant": args.w_quant,
        "a_quant": args.a_quant,
        "dtype": args.dtype,
        "sequence_length": args.sequence_length,
    }
    for key, fallback_value in cli_fallbacks.items():
        if key == "model_size" and any(
            arch_key in values for arch_key in ("n_head", "n_layer", "n_embd")
        ):
            continue
        if key not in values and fallback_value is not None:
            values[key] = fallback_value
            sources[key] = "cli_fallback"

    metadata = {
        "config_sources": sources,
        "summary_path": str(summary_path) if summary_path is not None else None,
        "inferred_from_path": inferred,
    }
    return values, metadata


def load_checkpoint_summary_args(ckpt_path: Path) -> tuple[dict[str, Any] | None, Path | None]:
    for summary_path in checkpoint_summary_candidates(ckpt_path):
        if not summary_path.exists():
            continue
        with open(summary_path) as f:
            summary = json.load(f)
        summary_args = summary.get("args")
        if isinstance(summary_args, dict):
            return summary_args, summary_path
    return None, None


def checkpoint_summary_candidates(ckpt_path: Path) -> list[Path]:
    exp_dir = checkpoint_experiment_dir(ckpt_path)
    exp_name = exp_dir.name
    candidates = [
        exp_dir / "summary.json",
        REPO_ROOT / "exps" / exp_name / "summary.json",
        REPO_ROOT / "src" / "exps" / exp_name / "summary.json",
    ]
    seen = set()
    unique_candidates = []
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        unique_candidates.append(candidate)
    return unique_candidates


def checkpoint_experiment_dir(ckpt_path: Path) -> Path:
    if ckpt_path.name == "main.pt" and (
        ckpt_path.parent.name == "latest" or ckpt_path.parent.name.isdigit()
    ):
        return ckpt_path.parent.parent
    if ckpt_path.name == "main.pt":
        return ckpt_path.parent
    return ckpt_path


def infer_config_from_checkpoint_path(ckpt_path: Path) -> dict[str, Any]:
    exp_name = checkpoint_experiment_dir(ckpt_path).name
    inferred: dict[str, Any] = {}

    quant_match = re.search(r"(?:^|[_-])W(\d+)A(\d+)(?:[_-]|$)", exp_name, re.IGNORECASE)
    if quant_match:
        inferred["w_bits"] = int(quant_match.group(1))
        inferred["a_bits"] = int(quant_match.group(2))

    model_size_match = re.search(
        rf"(?:^|[_-])({'|'.join(re.escape(t) for t in MODEL_SIZE_TOKENS)})(?:[_-]|$)",
        exp_name,
    )
    if model_size_match:
        inferred["model_size"] = model_size_match.group(1)

    for dataset in DATASET_NAMES:
        if _name_token_present(exp_name, dataset):
            inferred["dataset"] = dataset
            break

    for baseline in QAT_BASELINES:
        if _name_token_present(exp_name, baseline):
            inferred["qat_baseline"] = baseline
            break

    for model_name in MODEL_NAMES:
        if _name_token_present(exp_name, model_name):
            inferred["model"] = model_name
            break

    return inferred


def _name_token_present(text: str, token: str) -> bool:
    pattern = rf"(^|[_-]){re.escape(token)}($|[_-])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _config_device_index(device: str) -> str:
    match = re.fullmatch(r"cuda:(\d+)", device)
    if match:
        return match.group(1)
    if device.isdigit():
        return device
    raise ValueError("This script's config loader expects a CUDA device like 'cuda:0' or '0'.")


def make_batches(cfg: argparse.Namespace, args: argparse.Namespace) -> list[tuple[torch.Tensor, torch.Tensor]]:
    batch_size = effective_batch_size(cfg, args)
    sequence_length = effective_sequence_length(cfg, args)
    num_batches = effective_num_batches(cfg, args)
    data_srcs = get_dataset(cfg)
    reader = DataReader(
        data_src=data_srcs[args.split],
        batch_size=batch_size,
        sequence_length=sequence_length,
        seed=cfg.data_seed,
        with_replacement=False,
        auto_shard=False,
        keep_in_ram=False,
    )
    reader.set_step(0)
    batches = []
    for _ in range(num_batches):
        x, y = reader.sample_batch()
        batches.append((x, y))
    return batches


def batch_cache_key(cfg: argparse.Namespace, args: argparse.Namespace) -> tuple[object, ...]:
    return (
        cfg.dataset,
        str(cfg.datasets_dir),
        getattr(cfg, "hf_cache_dir", None),
        cfg.data_seed,
        args.split,
        effective_batch_size(cfg, args),
        effective_sequence_length(cfg, args),
        effective_num_batches(cfg, args),
    )


def effective_batch_size_from_values(
    args: argparse.Namespace,
    checkpoint_values: dict[str, Any],
) -> int:
    if args.batch_size is not None:
        return args.batch_size
    value = checkpoint_values.get("batch_size")
    return int(value if value is not None else 50)


def effective_batch_size(cfg: argparse.Namespace, args: argparse.Namespace) -> int:
    if args.batch_size is not None:
        return args.batch_size
    return int(cfg.batch_size)


def effective_sequence_length(cfg: argparse.Namespace, args: argparse.Namespace) -> int:
    if args.sequence_length is not None:
        return args.sequence_length
    return int(cfg.sequence_length)


def effective_num_batches(cfg: argparse.Namespace, args: argparse.Namespace) -> int:
    if args.num_batches is not None:
        return args.num_batches
    return int(getattr(cfg, "acc_steps", 1))


def force_math_attention(model: nn.Module, sequence_length: int) -> None:
    """Forward-mode AD used by Fisher SLQ does not support efficient attention."""

    device = next(model.parameters()).device
    for module in model.modules():
        if not hasattr(module, "flash"):
            continue
        module.flash = False
        if not hasattr(module, "bias"):
            bias = torch.tril(
                torch.ones(sequence_length, sequence_length, device=device)
            ).view(1, 1, sequence_length, sequence_length)
            module.register_buffer("bias", bias, persistent=False)


def checkpoint_main_path(path: Path) -> Path:
    if path.is_dir():
        path = path / "main.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def result_stem(ckpt_path: Path, mode: str, num_lanczos: int, num_probes: int) -> str:
    ckpt_dir = ckpt_path.parent
    exp_name = ckpt_dir.parent.name
    step = ckpt_dir.name
    return f"{exp_name}_{step}_{mode}_nl{num_lanczos}_np{num_probes}"


def summarize_spectrum(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    dim: int,
    ckpt_path: Path,
    itr: int,
    args: argparse.Namespace,
    pt_path: Path,
    json_path: Path,
    plot_path: Path,
    cfg: argparse.Namespace,
    config_metadata: dict[str, Any],
) -> dict[str, object]:
    nodes_cpu = nodes.detach().float().cpu()
    weights_cpu = weights.detach().float().cpu()
    trace_estimate = float(dim * torch.dot(weights_cpu, nodes_cpu).item())
    return {
        "checkpoint": str(ckpt_path),
        "iteration": int(itr),
        "mode": args.mode,
        "num_lanczos": args.num_lanczos,
        "num_probes": args.num_probes,
        "num_batches": effective_num_batches(cfg, args),
        "batch_size": effective_batch_size(cfg, args),
        "sequence_length": effective_sequence_length(cfg, args),
        "split": args.split,
        "model_sequence_length": int(cfg.sequence_length),
        "dataset": cfg.dataset,
        "data_seed": int(cfg.data_seed),
        "model": cfg.model,
        "model_size": getattr(cfg, "model_size", None),
        "qat_baseline": cfg.qat_baseline,
        "w_bits": int(cfg.w_bits),
        "a_bits": int(cfg.a_bits),
        "w_quant": cfg.w_quant,
        "a_quant": cfg.a_quant,
        "w_quant_kwargs": getattr(cfg, "w_quant_kwargs", None),
        "a_quant_kwargs": getattr(cfg, "a_quant_kwargs", None),
        "checkpoint_config_summary_path": config_metadata["summary_path"],
        "checkpoint_config_sources": config_metadata["config_sources"],
        "dim": int(dim),
        "num_nodes": int(nodes_cpu.numel()),
        "weight_sum": float(weights_cpu.sum().item()),
        "min_eigenvalue": float(nodes_cpu.min().item()),
        "max_eigenvalue": float(nodes_cpu.max().item()),
        "spectral_norm_from_nodes": float(nodes_cpu.abs().max().item()),
        "trace_estimate_from_density": trace_estimate,
        "pt_path": str(pt_path),
        "json_path": str(json_path),
        "plot_path": str(plot_path),
    }


def save_result(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    summary: dict[str, object],
    pt_path: Path,
    json_path: Path,
) -> None:
    pt_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path = Path(str(summary["plot_path"]))
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "nodes": nodes.detach().cpu(),
            "weights": weights.detach().cpu(),
            "summary": summary,
        },
        pt_path,
    )
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    try:
        plot_spectrum_histogram(nodes, weights, summary, plot_path)
    except Exception as exc:
        print(
            f"[spectrum] warning: failed to write plot to {plot_path}: {exc}",
            flush=True,
        )


def plot_spectrum_histogram(
    nodes: torch.Tensor,
    weights: torch.Tensor,
    summary: dict[str, object],
    plot_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nodes_np = nodes.detach().float().cpu().numpy()
    weights_np = weights.detach().float().cpu().numpy()
    order = np.argsort(nodes_np)
    nodes_np = nodes_np[order]
    weights_np = weights_np[order]

    x_grid = _spectrum_grid(nodes_np)
    bandwidth = _spectrum_bandwidth(nodes_np)
    density = _gaussian_broadened_density(x_grid, nodes_np, weights_np, bandwidth)
    density = np.maximum(density, np.finfo(np.float64).tiny)
    density_floor = float(density.max()) * 1e-12

    fig, (ax_density, ax_nodes) = plt.subplots(
        2,
        1,
        figsize=(9, 6),
        dpi=160,
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    fig.suptitle(
        f"{Path(str(summary['checkpoint'])).parent.name} "
        f"{summary['mode']} spectrum",
        y=0.98,
    )

    ax_density.plot(x_grid, density, color="#245c9a", linewidth=1.7)
    ax_density.fill_between(x_grid, density, color="#5b8ec1", alpha=0.22)
    ax_density.axvline(0.0, color="#b42318", linewidth=1.0, linestyle="--")
    ax_density.set_ylabel("Smoothed spectral density")
    ax_density.set_yscale("log")
    ax_density.set_ylim(bottom=density_floor, top=float(density.max()) * 10)
    ax_density.grid(axis="both", alpha=0.25)

    positive_weight_mask = weights_np > 0
    markerline, stemlines, baseline = ax_nodes.stem(
        nodes_np[positive_weight_mask],
        weights_np[positive_weight_mask],
        linefmt="#8aa4bf",
        markerfmt="o",
        basefmt=" ",
    )
    plt.setp(markerline, markersize=3.0, markerfacecolor="#245c9a", markeredgewidth=0)
    plt.setp(stemlines, linewidth=0.7, alpha=0.75)
    ax_nodes.axvline(0.0, color="#b42318", linewidth=1.0, linestyle="--")
    ax_nodes.set_ylabel("SLQ weight")
    ax_nodes.set_xlabel("Eigenvalue")
    ax_nodes.set_yscale("log")
    max_weight = float(weights_np[positive_weight_mask].max())
    ax_nodes.set_ylim(bottom=max(max_weight * 1e-12, 1e-20), top=max_weight * 10)
    ax_nodes.grid(axis="both", alpha=0.25)

    linthresh = max(1e-6, np.percentile(np.abs(nodes_np), 20))
    for ax in (ax_density, ax_nodes):
        ax.set_xscale("symlog", linthresh=linthresh)

    text = (
        f"min={summary['min_eigenvalue']:.4g}\n"
        f"max={summary['max_eigenvalue']:.4g}\n"
        f"trace={summary['trace_estimate_from_density']:.4g}\n"
        f"bandwidth={bandwidth:.4g}"
    )
    ax_density.text(
        0.98,
        0.95,
        text,
        transform=ax_density.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )

    fig.tight_layout()
    fig.savefig(plot_path)
    plt.close(fig)


def _spectrum_grid(nodes: np.ndarray, num_points: int = 2048) -> np.ndarray:
    min_node = float(nodes.min())
    max_node = float(nodes.max())
    if min_node == max_node:
        span = max(1.0, abs(min_node))
        min_node -= span
        max_node += span
    span = max_node - min_node
    pad = 0.05 * span
    return np.linspace(min_node - pad, max_node + pad, num_points)


def _spectrum_bandwidth(nodes: np.ndarray) -> float:
    if nodes.size <= 1:
        return 1.0

    unique_nodes = np.unique(nodes)
    if unique_nodes.size > 1:
        spacings = np.diff(unique_nodes)
        positive_spacings = spacings[spacings > 0]
        if positive_spacings.size:
            median_spacing = float(np.median(positive_spacings))
        else:
            median_spacing = 0.0
    else:
        median_spacing = 0.0

    span = float(nodes.max() - nodes.min())
    std = float(np.std(nodes))
    silverman = 1.06 * std * nodes.size ** (-1 / 5) if std > 0 else 0.0
    candidates = [value for value in (median_spacing, silverman, span / 200) if value > 0]
    if not candidates:
        return 1.0
    return max(min(candidates), span * 1e-6, 1e-8)


def _gaussian_broadened_density(
    grid: np.ndarray,
    nodes: np.ndarray,
    weights: np.ndarray,
    bandwidth: float,
) -> np.ndarray:
    z = (grid[:, None] - nodes[None, :]) / bandwidth
    kernels = np.exp(-0.5 * z * z) / (bandwidth * np.sqrt(2 * np.pi))
    return kernels @ weights


def run_checkpoint(
    ckpt_path: Path,
    cfg: argparse.Namespace,
    config_metadata: dict[str, Any],
    args: argparse.Namespace,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, object]:
    device = torch.device(args.device)
    model = get_model(cfg).to(device)
    itr = load_checkpoint(model, None, None, ckpt_path, device)
    configure_training_forward_state(model, cfg)
    if args.mode == "hessian":
        model.train()
    else:
        model.eval()
    force_math_attention(model, effective_sequence_length(cfg, args))

    wrapped_model = LanguageModelLogits(model)
    slq_model = model if args.mode == "hessian" else wrapped_model
    def hessian_training_loss(
        current_model: nn.Module,
        idx: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        with training_type_context(cfg, args.device):
            return training_language_model_loss(current_model, idx, targets)

    loss_fn = (
        hessian_training_loss
        if args.mode == "hessian"
        else language_model_cross_entropy
    )
    slq = SLQ(
        model=slq_model,
        data_loader=batches,
        loss_fn=loss_fn,
        device=device,
        mode=args.mode,
        loss_reduction="mean",
        loss_uses_model=args.mode == "hessian",
    )
    nodes, weights = slq.spectral_density(
        num_lanczos=args.num_lanczos,
        num_probes=args.num_probes,
        reorthogonalize=args.reorthogonalize,
    )

    stem = result_stem(ckpt_path, args.mode, args.num_lanczos, args.num_probes)
    pt_path = args.output_dir / f"{stem}.pt"
    json_path = args.output_dir / "json" / f"{stem}.json"
    plot_path = args.output_dir / "images" / f"{stem}.png"
    summary = summarize_spectrum(
        nodes,
        weights,
        slq.dim,
        ckpt_path,
        itr,
        args,
        pt_path,
        json_path,
        plot_path,
        cfg,
        config_metadata,
    )
    summary["plot_bins"] = args.plot_bins
    save_result(nodes, weights, summary, pt_path, json_path)
    return summary


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))

    ckpt_paths = [checkpoint_main_path(path) for path in args.checkpoints]
    batches_cache: dict[tuple[object, ...], list[tuple[torch.Tensor, torch.Tensor]]] = {}

    summaries = []
    for ckpt_path in ckpt_paths:
        cfg, config_metadata = make_checkpoint_config(ckpt_path, args)
        cache_key = batch_cache_key(cfg, args)
        if cache_key not in batches_cache:
            batches_cache[cache_key] = make_batches(cfg, args)
        summary = run_checkpoint(
            ckpt_path,
            cfg,
            config_metadata,
            args,
            batches_cache[cache_key],
        )
        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    (args.output_dir / "json").mkdir(parents=True, exist_ok=True)
    index_path = args.output_dir / "json" / "latest_run.json"
    with open(index_path, "w") as f:
        json.dump(summaries, f, indent=2)


if __name__ == "__main__":
    main()
