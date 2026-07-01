#!/usr/bin/env python3
"""Plot ranking drift and |omega| magnitude over QAT from layerwise_track snapshots."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Mapping, Sequence, Tuple

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import importlib.util
import types


def _load_drift_module():
    """Import drift without pulling torch via analysis/__init__.py."""
    pkg_name = "analysis"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(SRC_ROOT / "analysis")]
        sys.modules[pkg_name] = pkg

    io_name = "analysis.io"
    if io_name not in sys.modules:
        io_spec = importlib.util.spec_from_file_location(
            io_name,
            SRC_ROOT / "analysis" / "io.py",
            submodule_search_locations=[str(SRC_ROOT / "analysis")],
        )
        io_mod = importlib.util.module_from_spec(io_spec)
        io_mod.__package__ = pkg_name
        sys.modules[io_name] = io_mod
        io_spec.loader.exec_module(io_mod)

    drift_name = "analysis.drift"
    if drift_name in sys.modules:
        return sys.modules[drift_name]
    drift_spec = importlib.util.spec_from_file_location(
        drift_name,
        SRC_ROOT / "analysis" / "drift.py",
        submodule_search_locations=[str(SRC_ROOT / "analysis")],
    )
    drift_mod = importlib.util.module_from_spec(drift_spec)
    drift_mod.__package__ = pkg_name
    sys.modules[drift_name] = drift_mod
    drift_spec.loader.exec_module(drift_mod)
    return drift_mod


_drift = _load_drift_module()
compare_snapshot_to_reference = _drift.compare_snapshot_to_reference
scores_by_module = _drift.scores_by_module
ranks_from_records = _drift.ranks_from_records

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 6 transformer blocks × 5 linear modules per block.
MODULE_TYPES = ("attn.c_attn", "attn.c_proj", "mlp.w1", "mlp.w2", "mlp.c_proj")
NUM_BLOCKS = 6
MODULE_TYPE_LABELS = {
    "attn.c_attn": "attn\nqkv",
    "attn.c_proj": "attn\nproj",
    "mlp.w1": "mlp\nw1",
    "mlp.w2": "mlp\nw2",
    "mlp.c_proj": "mlp\nproj",
}
RUN_COLORS = {"cage": "#d62728", "winq": "#1f77b4"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot two_point drift curves from exps/.../layerwise_track/."
    )
    parser.add_argument(
        "--track-dir",
        action="append",
        required=True,
        metavar="LABEL=PATH",
        help="Repeat for multiple runs, e.g. cage=exps/cage_uniform_track500_w4_1ep/layerwise_track",
    )
    parser.add_argument("--out-dir", default="exps/layerwise/track_plots")
    parser.add_argument("--topk", type=int, default=5)
    return parser.parse_args()


def _parse_label_path(raw: str) -> Tuple[str, Path]:
    if "=" not in raw:
        raise ValueError(f"Expected LABEL=PATH, got {raw!r}")
    label, path_str = raw.split("=", 1)
    return label.strip(), Path(path_str.strip())


def _load_snapshots(track_dir: Path) -> List[Tuple[int, Dict]]:
    rows: List[Tuple[int, Dict]] = []
    for path in sorted(track_dir.glob("iter_*.json")):
        iter_idx = int(path.stem.split("_", 1)[1])
        with path.open(encoding="utf-8") as handle:
            rows.append((iter_idx, json.load(handle)))
    return rows


def _parse_module_name(name: str) -> Tuple[int, str]:
    parts = name.split(".")
    if len(parts) < 5 or parts[0] != "transformer" or parts[1] != "h":
        raise ValueError(f"Unexpected module name: {name!r}")
    return int(parts[2]), ".".join(parts[3:])


def _module_grid(modules: Sequence[str]) -> List[List[str]]:
    lookup = {_parse_module_name(name): name for name in modules}
    grid: List[List[str]] = []
    for block in range(NUM_BLOCKS):
        row = []
        for mod_type in MODULE_TYPES:
            key = (block, mod_type)
            if key not in lookup:
                raise ValueError(f"Missing module for block={block}, type={mod_type}")
            row.append(lookup[key])
        grid.append(row)
    return grid


def _omega_by_module(
    records: Sequence[Mapping[str, object]],
    *,
    normalize_by_weight: bool = False,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for record in records:
        if record.get("error"):
            continue
        omega = record.get("two_point_omega")
        if omega is None:
            continue
        value = float(omega)
        if not math.isfinite(value):
            continue
        if normalize_by_weight:
            weight_norm = record.get("weight_norm_l2")
            if weight_norm is None:
                continue
            norm = float(weight_norm)
            if norm <= 0.0 or not math.isfinite(norm):
                continue
            value = value / norm
        out[str(record["name"])] = value
    return out


def _ranks_from_scores(scores: Mapping[str, float]) -> Dict[str, int]:
    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return {name: rank for rank, (name, _) in enumerate(ordered, start=1)}


def _load_module_trajectories(
    track_dir: Path,
    *,
    normalize_by_weight: bool = False,
) -> Tuple[List[int], List[str], Dict[str, List[float]]]:
    snapshots = _load_snapshots(track_dir)
    if not snapshots:
        raise FileNotFoundError(f"No iter_*.json under {track_dir}")

    modules = sorted(
        _omega_by_module(
            snapshots[0][1].get("records", []),
            normalize_by_weight=normalize_by_weight,
        )
    )
    iters: List[int] = []
    trajectories: Dict[str, List[float]] = {name: [] for name in modules}
    for iter_idx, payload in snapshots:
        scores = _omega_by_module(
            payload.get("records", []),
            normalize_by_weight=normalize_by_weight,
        )
        iters.append(iter_idx)
        for name in modules:
            trajectories[name].append(float(scores.get(name, float("nan"))))
    return iters, modules, trajectories


def _load_rank_trajectories(
    track_dir: Path,
    *,
    normalize_by_weight: bool = False,
) -> Tuple[List[int], List[str], Dict[str, List[int]]]:
    snapshots = _load_snapshots(track_dir)
    modules = sorted(
        _ranks_from_scores(
            _omega_by_module(
                snapshots[0][1].get("records", []),
                normalize_by_weight=normalize_by_weight,
            )
        ).keys()
    )
    iters: List[int] = []
    trajectories: Dict[str, List[int]] = {name: [] for name in modules}
    for iter_idx, payload in snapshots:
        ranks = _ranks_from_scores(
            _omega_by_module(
                payload.get("records", []),
                normalize_by_weight=normalize_by_weight,
            )
        )
        iters.append(iter_idx)
        for name in modules:
            trajectories[name].append(int(ranks[name]))
    return iters, modules, trajectories


def _l2_contribution_summary(
    modules: Sequence[str],
    trajectories: Mapping[str, Sequence[float]],
) -> Dict:
    ref = {name: trajectories[name][0] for name in modules}
    num_steps = len(next(iter(trajectories.values())))
    contrib_matrix = []
    for t_idx in range(num_steps):
        sq = []
        for name in modules:
            delta = trajectories[name][t_idx] - ref[name]
            sq.append(delta * delta)
        total = float(sum(sq))
        if total <= 0.0:
            contrib_matrix.append([0.0 for _ in modules])
        else:
            contrib_matrix.append([value / total for value in sq])
    contrib = np.asarray(contrib_matrix, dtype=float).T
    mean_contrib = contrib.mean(axis=1)
    order = np.argsort(mean_contrib)[::-1]
    sorted_modules = [modules[i] for i in order]
    sorted_contrib = contrib[order, :]
    top_names = sorted_modules[:5]
    return {
        "top5_mean_share": {
            name: float(mean_contrib[modules.index(name)]) for name in top_names
        },
        "top5_modules": top_names,
        "top1_peak_share": {
            sorted_modules[i]: float(sorted_contrib[i, :].max())
            for i in range(min(3, len(sorted_modules)))
        },
        "block0_in_top5": sum(1 for name in top_names if _parse_module_name(name)[0] == 0),
    }


def _rank_volatility_summary(
    modules: Sequence[str],
    rank_traj: Mapping[str, Sequence[int]],
    *,
    topk: int = 5,
) -> Dict:
    ref_rank = {name: rank_traj[name][0] for name in modules}
    max_abs_delta: Dict[str, float] = {}
    mean_abs_delta: Dict[str, float] = {}
    for name in modules:
        deltas = [abs(rank - ref_rank[name]) for rank in rank_traj[name]]
        max_abs_delta[name] = float(max(deltas))
        mean_abs_delta[name] = float(sum(deltas) / len(deltas))

    ranked = sorted(max_abs_delta.items(), key=lambda item: item[1], reverse=True)
    top = ranked[:topk]
    bottom = ranked[-topk:][::-1]
    top_modules = [name for name, _ in top]
    return {
        "top_volatile": [
            {
                "module": name,
                "max_abs_rank_delta": value,
                "mean_abs_rank_delta": mean_abs_delta[name],
                "block": _parse_module_name(name)[0],
            }
            for name, value in top
        ],
        "most_stable": [
            {
                "module": name,
                "max_abs_rank_delta": value,
                "mean_abs_rank_delta": mean_abs_delta[name],
                "block": _parse_module_name(name)[0],
            }
            for name, value in bottom
        ],
        "top5_modules": top_modules,
        "block0_in_top5": sum(1 for name in top_modules if _parse_module_name(name)[0] == 0),
    }


def _block_cmap(num_blocks: int = NUM_BLOCKS):
    return plt.cm.plasma(np.linspace(0.12, 0.92, num_blocks))


def _plot_omega_small_multiples(
    run_tracks: Dict[str, Path],
    out_path: Path,
) -> None:
    """Fig 1: 6 blocks × 5 module types grid; CAGE + WinQ ω(t) overlaid."""
    grid_ref = None
    all_series: Dict[str, Tuple[List[int], Dict[str, List[float]]]] = {}
    for label, track_dir in run_tracks.items():
        iters, modules, trajectories = _load_module_trajectories(track_dir)
        grid_ref = grid_ref or _module_grid(modules)
        all_series[label] = (iters, trajectories)

    fig, axes = plt.subplots(NUM_BLOCKS, len(MODULE_TYPES), figsize=(16, 14), sharex=True)
    if NUM_BLOCKS == 1 and len(MODULE_TYPES) == 1:
        axes = np.array([[axes]])

    for row, block in enumerate(range(NUM_BLOCKS)):
        for col, mod_type in enumerate(MODULE_TYPES):
            ax = axes[row, col]
            module_name = grid_ref[row][col]
            for label, (iters, trajectories) in all_series.items():
                ax.plot(
                    iters,
                    trajectories[module_name],
                    marker="o",
                    markersize=2.5,
                    linewidth=1.2,
                    color=RUN_COLORS.get(label, None),
                    label=label,
                )
            ax.axhline(0.0, color="0.75", linewidth=0.6, zorder=0)
            if row == 0:
                ax.set_title(MODULE_TYPE_LABELS.get(mod_type, mod_type), fontsize=9)
            if col == 0:
                ax.set_ylabel(f"block {block}", fontsize=9)
            if row == NUM_BLOCKS - 1:
                ax.set_xlabel("iter", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(True, alpha=0.25)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(run_tracks), frameon=False)
    fig.suptitle(
        "Per-module two_point_omega trajectories (6 blocks × 5 module types)",
        y=0.995,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_omega_overlay(run_label: str, track_dir: Path, out_path: Path) -> None:
    """Fig 2: 30 thin layer traces + bold mean; color gradient by block depth."""
    iters, modules, trajectories = _load_module_trajectories(track_dir)
    block_colors = _block_cmap()
    matrix = np.asarray([trajectories[name] for name in modules], dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name in modules:
        block, _ = _parse_module_name(name)
        ax.plot(
            iters,
            trajectories[name],
            color=block_colors[block],
            alpha=0.45,
            linewidth=0.9,
        )

    mean_trace = np.nanmean(matrix, axis=0)
    std_trace = np.nanstd(matrix, axis=0)
    ax.plot(iters, mean_trace, color="black", linewidth=2.8, label="mean", zorder=5)
    ax.fill_between(
        iters,
        mean_trace - std_trace,
        mean_trace + std_trace,
        color="0.35",
        alpha=0.15,
        label="mean ± std",
        zorder=4,
    )
    ax.axhline(0.0, color="0.75", linewidth=0.8, zorder=0)
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("two_point_omega")
    ax.set_title(f"{run_label}: all-module ω(t) overlay (color = block depth)")
    ax.grid(True, alpha=0.3)

    sm = plt.cm.ScalarMappable(cmap=plt.cm.plasma, norm=plt.Normalize(vmin=0, vmax=NUM_BLOCKS - 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("block index")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _weight_norm_by_block(track_dir: Path) -> Dict[str, float]:
    snapshots = _load_snapshots(track_dir)
    by_block: Dict[int, List[float]] = {block: [] for block in range(NUM_BLOCKS)}
    for record in snapshots[0][1].get("records", []):
        if record.get("error"):
            continue
        weight_norm = record.get("weight_norm_l2")
        if weight_norm is None:
            continue
        block, _ = _parse_module_name(str(record["name"]))
        by_block[block].append(float(weight_norm))
    return {
        f"block{block}_mean_weight_norm": float(np.mean(values))
        for block, values in by_block.items()
        if values
    }


def _topk_overlap(modules_a: Sequence[str], modules_b: Sequence[str]) -> int:
    return len(set(modules_a) & set(modules_b))


def _plot_l2_contribution_stack(
    run_label: str,
    track_dir: Path,
    out_path: Path,
    *,
    normalize_by_weight: bool = False,
) -> Dict:
    """Fig 3: stacked area of per-layer squared-delta contribution to L2(Δω)."""
    iters, modules, trajectories = _load_module_trajectories(
        track_dir,
        normalize_by_weight=normalize_by_weight,
    )
    summary = _l2_contribution_summary(modules, trajectories)
    ref = {name: trajectories[name][0] for name in modules}
    contrib_matrix = []
    for t_idx in range(len(iters)):
        sq = []
        for name in modules:
            delta = trajectories[name][t_idx] - ref[name]
            sq.append(delta * delta)
        total = float(sum(sq))
        if total <= 0.0:
            contrib_matrix.append([0.0 for _ in modules])
        else:
            contrib_matrix.append([value / total for value in sq])
    contrib = np.asarray(contrib_matrix, dtype=float).T

    mean_contrib = contrib.mean(axis=1)
    order = np.argsort(mean_contrib)[::-1]
    sorted_modules = [modules[i] for i in order]
    sorted_contrib = contrib[order, :]

    block_colors = _block_cmap()
    colors = [block_colors[_parse_module_name(name)[0]] for name in sorted_modules]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.stackplot(iters, sorted_contrib, colors=colors, alpha=0.88, linewidth=0.0)
    ax.set_xlim(iters[0], iters[-1])
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Training iteration")
    ylabel = (
        "Layer contribution to ||Δ(ω/||W||)||²"
        if normalize_by_weight
        else "Layer contribution to ||Δω||²"
    )
    ax.set_ylabel(ylabel)
    title_suffix = " [ω / ||W||_F]" if normalize_by_weight else ""
    ax.set_title(f"{run_label}: per-layer share of squared omega drift vs iter-0{title_suffix}")
    ax.grid(True, alpha=0.2, axis="x")

    top_names = summary["top5_modules"]
    top_share = [summary["top5_mean_share"][name] for name in top_names]
    summary_lines = [
        f"{name.split('transformer.h.')[-1]}: {share * 100:.1f}%"
        for name, share in zip(top_names, top_share)
    ]
    ax.text(
        0.01,
        0.02,
        "Top-5 mean share:\n" + "\n".join(summary_lines),
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "run": run_label,
        "normalize_by_weight": normalize_by_weight,
        **summary,
        "uniform_share": 1.0 / len(modules),
        "top1_peak_share": {
            sorted_modules[i]: float(sorted_contrib[i, :].max())
            for i in range(min(3, len(sorted_modules)))
        },
    }


def _plot_rank_volatility(
    run_label: str,
    track_dir: Path,
    out_path: Path,
    topk: int = 5,
    *,
    normalize_by_weight: bool = False,
) -> Dict:
    """Fig 4: rank-change attribution — top/bottom modules by |Δrank| vs iter-0."""
    _, modules, rank_traj = _load_rank_trajectories(
        track_dir,
        normalize_by_weight=normalize_by_weight,
    )
    summary = _rank_volatility_summary(modules, rank_traj, topk=topk)
    top = [(item["module"], item["max_abs_rank_delta"]) for item in summary["top_volatile"]]
    bottom = [(item["module"], item["max_abs_rank_delta"]) for item in summary["most_stable"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [name.replace("transformer.", "") for name, _ in top + bottom]
    values = [value for _, value in top + bottom]
    colors = ["#c0392b"] * topk + ["#2980b9"] * topk
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, values, color=colors, alpha=0.85)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("max |rank(t) - rank(0)| over tracked snapshots")
    title_suffix = " [rank by ω/||W||_F]" if normalize_by_weight else ""
    ax.set_title(f"{run_label}: rank volatility attribution (top/bottom {topk}){title_suffix}")
    mean_vol = np.mean(
        [max(abs(rank - rank_traj[name][0]) for rank in rank_traj[name]) for name in modules]
    )
    ax.axvline(mean_vol, color="0.4", linestyle="--", linewidth=1.0, label="mean")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25, axis="x")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "run": run_label,
        "normalize_by_weight": normalize_by_weight,
        **summary,
    }


def _plot_weight_norm_comparison(
    run_label: str,
    track_dir: Path,
    out_path: Path,
    *,
    topk: int = 5,
) -> Dict:
    """Compare raw vs ||W||_F-normalized top contributors and rank volatility."""
    _, modules, raw_traj = _load_module_trajectories(track_dir, normalize_by_weight=False)
    _, _, norm_traj = _load_module_trajectories(track_dir, normalize_by_weight=True)
    _, _, raw_rank = _load_rank_trajectories(track_dir, normalize_by_weight=False)
    _, _, norm_rank = _load_rank_trajectories(track_dir, normalize_by_weight=True)

    raw_l2 = _l2_contribution_summary(modules, raw_traj)
    norm_l2 = _l2_contribution_summary(modules, norm_traj)
    raw_vol = _rank_volatility_summary(modules, raw_rank, topk=topk)
    norm_vol = _rank_volatility_summary(modules, norm_rank, topk=topk)
    weight_stats = _weight_norm_by_block(track_dir)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    panels = [
        (
            axes[0],
            "L2(Δω) top-5 contributors",
            raw_l2["top5_modules"],
            [raw_l2["top5_mean_share"][name] for name in raw_l2["top5_modules"]],
            norm_l2["top5_modules"],
            [norm_l2["top5_mean_share"][name] for name in norm_l2["top5_modules"]],
            "mean share",
        ),
        (
            axes[1],
            f"Rank volatility top-{topk}",
            raw_vol["top5_modules"],
            [item["max_abs_rank_delta"] for item in raw_vol["top_volatile"]],
            norm_vol["top5_modules"],
            [item["max_abs_rank_delta"] for item in norm_vol["top_volatile"]],
            "max |Δrank|",
        ),
    ]
    block_colors = _block_cmap()
    for ax, title, raw_names, raw_vals, norm_names, norm_vals, ylabel in panels:
        labels = [name.replace("transformer.", "") for name in raw_names + norm_names]
        x = np.arange(len(labels))
        width = 0.38
        raw_colors = [block_colors[_parse_module_name(name)[0]] for name in raw_names]
        norm_colors = [block_colors[_parse_module_name(name)[0]] for name in norm_names]
        ax.bar(x[:topk] - width / 2, raw_vals, width, color=raw_colors, alpha=0.9, label="raw ω")
        ax.bar(x[topk:] + width / 2, norm_vals, width, color=norm_colors, alpha=0.55, label="ω/||W||_F")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.25, axis="y")
        ax.legend(fontsize=8)

    ratio = weight_stats.get("block0_mean_weight_norm", float("nan")) / max(
        weight_stats.get("block5_mean_weight_norm", 1.0), 1e-12
    )
    fig.suptitle(
        f"{run_label}: raw vs weight-norm sensitivity "
        f"(block0/block5 mean ||W||_F ≈ {ratio:.2f}x at iter-0)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)

    return {
        "run": run_label,
        "weight_norm_by_block_iter0": weight_stats,
        "block0_to_block5_weight_norm_ratio": float(ratio),
        "l2_top5_overlap": _topk_overlap(raw_l2["top5_modules"], norm_l2["top5_modules"]),
        "l2_block0_in_top5": {"raw": raw_l2["block0_in_top5"], "normalized": norm_l2["block0_in_top5"]},
        "rank_volatility_top5_overlap": _topk_overlap(raw_vol["top5_modules"], norm_vol["top5_modules"]),
        "rank_volatility_block0_in_top5": {
            "raw": raw_vol["block0_in_top5"],
            "normalized": norm_vol["block0_in_top5"],
        },
        "raw_l2_top5": raw_l2,
        "normalized_l2_top5": norm_l2,
        "raw_rank_volatility_top5": raw_vol["top_volatile"],
        "normalized_rank_volatility_top5": norm_vol["top_volatile"],
    }


def _omega_delta_stats(
    ref_scores: Dict[str, float],
    snap_scores: Dict[str, float],
) -> Dict[str, float]:
    shared = sorted(set(ref_scores) & set(snap_scores))
    if not shared:
        return {}
    deltas = [snap_scores[name] - ref_scores[name] for name in shared]
    abs_deltas = [abs(value) for value in deltas]
    return {
        "omega_mean_abs_delta": float(sum(abs_deltas) / len(abs_deltas)),
        "omega_max_abs_delta": float(max(abs_deltas)),
        "omega_l2_delta": float(math.sqrt(sum(value * value for value in deltas))),
    }


def _series_for_run(track_dir: Path, topk: int) -> Dict:
    snapshots = _load_snapshots(track_dir)
    if not snapshots:
        raise FileNotFoundError(f"No iter_*.json under {track_dir}")

    ref_iter, ref_payload = snapshots[0]
    ref_records = ref_payload.get("records", [])
    ref_scores = scores_by_module(ref_records, "two_point_omega")

    iters: List[int] = []
    spearman: List[float] = []
    top_overlap: List[float] = []
    mean_rank_delta: List[float] = []
    omega_mean_abs: List[float] = []
    omega_max_abs: List[float] = []
    omega_l2: List[float] = []
    mean_abs_delta: List[float] = []
    max_abs_delta: List[float] = []
    l2_delta: List[float] = []

    for iter_idx, payload in snapshots:
        records = payload.get("records", [])
        snap_scores = scores_by_module(records, "two_point_omega")
        drift = compare_snapshot_to_reference(
            reference_records=ref_records,
            snapshot_records=records,
            reference_label=f"iter_{ref_iter}",
            snapshot_label=f"iter_{iter_idx}",
            topk=topk,
        )
        delta_stats = _omega_delta_stats(ref_scores, snap_scores)
        summary = payload.get("omega_summary") or {}

        iters.append(iter_idx)
        spearman.append(float(drift["spearman_rho"] or float("nan")))
        top_overlap.append(float(drift.get(f"top{topk}_overlap") or float("nan")))
        mean_rank_delta.append(float(drift["mean_abs_rank_delta"] or float("nan")))
        omega_mean_abs.append(float(summary.get("omega_mean_abs", float("nan"))))
        omega_max_abs.append(float(summary.get("omega_max_abs", float("nan"))))
        omega_l2.append(float(summary.get("omega_l2", float("nan"))))
        mean_abs_delta.append(float(delta_stats.get("omega_mean_abs_delta", float("nan"))))
        max_abs_delta.append(float(delta_stats.get("omega_max_abs_delta", float("nan"))))
        l2_delta.append(float(delta_stats.get("omega_l2_delta", float("nan"))))

    return {
        "ref_iter": ref_iter,
        "iters": iters,
        "spearman": spearman,
        "top_overlap": top_overlap,
        "mean_rank_delta": mean_rank_delta,
        "omega_mean_abs": omega_mean_abs,
        "omega_max_abs": omega_max_abs,
        "omega_l2": omega_l2,
        "mean_abs_delta": mean_abs_delta,
        "max_abs_delta": max_abs_delta,
        "l2_delta": l2_delta,
    }


def _plot_ranking_curves(runs: Dict[str, Dict], out_path: Path, topk: int) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    metrics = [
        ("spearman", "Spearman rho vs iter-0", (-1.05, 1.05)),
        ("top_overlap", f"Top-{topk} overlap vs iter-0", (-0.05, 1.05)),
        ("mean_rank_delta", "Mean |rank delta| vs iter-0", None),
    ]
    for ax, (key, ylabel, ylim) in zip(axes, metrics):
        for label, series in runs.items():
            ax.plot(series["iters"], series[key], marker="o", linewidth=1.5, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if ylim is not None:
            ax.set_ylim(*ylim)
    axes[-1].set_xlabel("Training iteration")
    axes[0].set_title("Ranking drift over QAT (reference = first track snapshot)")
    axes[0].legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_omega_curves(runs: Dict[str, Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    panels = [
        ("omega_mean_abs", "Mean |two_point_omega|"),
        ("omega_max_abs", "Max |two_point_omega|"),
        ("omega_l2", "L2 norm of omega vector"),
    ]
    for ax, (key, ylabel) in zip(axes, panels):
        for label, series in runs.items():
            ax.plot(series["iters"], series[key], marker="o", linewidth=1.5, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Training iteration")
    axes[0].set_title("Absolute two_point_omega magnitude over QAT")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_omega_delta_curves(runs: Dict[str, Dict], out_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    panels = [
        ("mean_abs_delta", "Mean |Δomega| vs iter-0"),
        ("max_abs_delta", "Max |Δomega| vs iter-0"),
        ("l2_delta", "L2(Δomega) vs iter-0"),
    ]
    for ax, (key, ylabel) in zip(axes, panels):
        for label, series in runs.items():
            ax.plot(series["iters"], series[key], marker="o", linewidth=1.5, label=label)
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Training iteration")
    axes[0].set_title("Omega change relative to iter-0")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_module_heatmap(run_label: str, track_dir: Path, out_path: Path) -> None:
    snapshots = _load_snapshots(track_dir)
    if not snapshots:
        return
    ref_iter, ref_payload = snapshots[0]
    ref_scores = scores_by_module(ref_payload.get("records", []), "two_point_omega")
    modules = sorted(ref_scores)
    if not modules:
        return

    matrix = []
    iters = []
    for iter_idx, payload in snapshots:
        snap_scores = scores_by_module(payload.get("records", []), "two_point_omega")
        row = [snap_scores.get(name, float("nan")) - ref_scores.get(name, 0.0) for name in modules]
        matrix.append(row)
        iters.append(iter_idx)

    data = np.asarray(matrix, dtype=float)
    fig_h = max(4.0, 0.18 * len(modules))
    fig, ax = plt.subplots(figsize=(10, fig_h))
    im = ax.imshow(data, aspect="auto", cmap="coolwarm")
    ax.set_yticks(range(len(modules)))
    ax.set_yticklabels([name.split(".")[-1] for name in modules], fontsize=8)
    ax.set_xticks(range(len(iters)))
    ax.set_xticklabels([str(value) for value in iters], rotation=45, ha="right")
    ax.set_title(f"{run_label}: Δomega vs iter-{ref_iter}")
    fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    runs: Dict[str, Dict] = {}
    track_dirs: Dict[str, Path] = {}
    attribution: Dict[str, object] = {
        "l2_contribution": {},
        "rank_volatility": {},
        "weight_norm_check": {},
    }

    for raw in args.track_dir:
        label, track_dir = _parse_label_path(raw)
        if not track_dir.exists():
            raise FileNotFoundError(track_dir)
        track_dirs[label] = track_dir
        runs[label] = _series_for_run(track_dir, args.topk)
        summary_path = out_dir / f"{label}_track_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(runs[label], handle, indent=2)
        _plot_module_heatmap(label, track_dir, out_dir / f"{label}_omega_delta_heatmap.png")
        _plot_omega_overlay(label, track_dir, out_dir / f"{label}_omega_trajectories_overlay.png")
        attribution["l2_contribution"][label] = _plot_l2_contribution_stack(
            label,
            track_dir,
            out_dir / f"{label}_l2_contribution_stack.png",
        )
        attribution["l2_contribution"][f"{label}_weight_norm"] = _plot_l2_contribution_stack(
            label,
            track_dir,
            out_dir / f"{label}_l2_contribution_stack_weight_norm.png",
            normalize_by_weight=True,
        )
        attribution["rank_volatility"][label] = _plot_rank_volatility(
            label,
            track_dir,
            out_dir / f"{label}_rank_volatility.png",
            topk=args.topk,
        )
        attribution["rank_volatility"][f"{label}_weight_norm"] = _plot_rank_volatility(
            label,
            track_dir,
            out_dir / f"{label}_rank_volatility_weight_norm.png",
            topk=args.topk,
            normalize_by_weight=True,
        )
        attribution["weight_norm_check"][label] = _plot_weight_norm_comparison(
            label,
            track_dir,
            out_dir / f"{label}_weight_norm_comparison.png",
            topk=args.topk,
        )

    _plot_omega_small_multiples(track_dirs, out_dir / "omega_small_multiples.png")
    _plot_ranking_curves(runs, out_dir / "ranking_drift.png", args.topk)
    _plot_omega_curves(runs, out_dir / "omega_magnitude.png")
    _plot_omega_delta_curves(runs, out_dir / "omega_delta_vs_start.png")

    attribution_path = out_dir / "layer_attribution_summary.json"
    with attribution_path.open("w", encoding="utf-8") as handle:
        json.dump(attribution, handle, indent=2)

    print(f"[plot-track] wrote plots to {out_dir}")
    for label, series in runs.items():
        print(
            f"  {label}: iters={series['iters']} "
            f"final_spearman={series['spearman'][-1]:.3f} "
            f"final_mean|domega|={series['mean_abs_delta'][-1]:.6f}"
        )


if __name__ == "__main__":
    main()
