"""Shared helpers for layerwise CLI runners."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import torch

from config.layerwise import ALLOWED_METRICS
from data.utils import configure_hf_cache
from optim.utils import get_batch


def parse_bits(raw: Optional[str]) -> List[Optional[float]]:
    if raw is None or raw.strip() == "":
        return []
    out: List[Optional[float]] = []
    for item in raw.split(","):
        item = item.strip()
        if item.lower() in {"current", "none"}:
            out.append(None)
        elif "." in item:
            out.append(float(item))
        else:
            out.append(int(item))
    return out


def strip_argv_separator(argv: List[str]) -> List[str]:
    if argv and argv[0] == "--":
        return list(argv[1:])
    return list(argv)


def needs_batches(metrics: List[str]) -> bool:
    return any(metric in ALLOWED_METRICS for metric in metrics)


def load_model_checkpoint(model, ckpt_path: Path, device: str) -> None:
    checkpoint = torch.load(ckpt_path, map_location=device)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state)


def autocast_context(device: str, dtype_name: str):
    if "cuda" not in str(device):
        return nullcontext()
    return torch.amp.autocast(
        device_type="cuda",
        dtype={
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[dtype_name],
    )


def prepare_small_model_for_analysis(
    cfg,
    *,
    checkpoint: Optional[str | Path] = None,
    num_batches: int,
    metrics: List[str],
) -> Tuple[torch.nn.Module, list, Callable, object]:
    """Load a small model and validation batches for layerwise analysis."""

    from data.utils import DataReader, get_dataset
    from models.utils import get_model

    if checkpoint is not None:
        cfg.resume_from = str(checkpoint)
    if needs_batches(metrics):
        configure_hf_cache(cfg, fallback_tmp=True)
    if str(cfg.device).startswith("cuda") and not torch.cuda.is_available():
        print(f"[layerwise] CUDA is unavailable; using CPU instead of {cfg.device}")
        cfg.device = "cpu"
    if needs_batches(metrics) and int(cfg.batch_size) > 4:
        print(
            f"[layerwise] warning: batch_size={cfg.batch_size} is large; "
            "try --batch-size 1 or 2."
        )

    torch.manual_seed(cfg.seed)
    model = get_model(cfg).to(cfg.device)
    if cfg.resume_from:
        ckpt_path = Path(cfg.resume_from)
        if ckpt_path.is_dir():
            ckpt_path = ckpt_path / "main.pt"
        print(f"[layerwise] loading checkpoint for analysis: {ckpt_path}")
        load_model_checkpoint(model, ckpt_path, cfg.device)
    model.eval()

    batches = []
    if needs_batches(metrics):
        data_srcs = get_dataset(cfg)
        val_reader = DataReader(
            data_src=data_srcs["val"],
            batch_size=cfg.batch_size,
            sequence_length=cfg.sequence_length,
            seed=cfg.data_seed,
            with_replacement=False,
            auto_shard=False,
            keep_in_ram=cfg.data_in_ram,
        )
        print(f"Num validation tokens: {val_reader.num_tokens}")
        val_reader.set_step(0)
        batches = [get_batch(val_reader, device=cfg.device) for _ in range(num_batches)]

    ctx = autocast_context(cfg.device, cfg.dtype)

    def loss_from_batch(eval_model, batch):
        x, y = batch
        with ctx:
            return eval_model(x, targets=y)["loss"]

    return model, batches, loss_from_batch, cfg
