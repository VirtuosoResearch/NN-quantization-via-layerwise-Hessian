from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import fire
import torch
import transformers
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM

from large_qat.models import quantize_lm_projection_linears
from large_qat.presets import DOWNSTREAM_EVAL_TASKS, LARGE_MODEL_PRESETS
from large_qat.train import _configure_winq_config, _initialize_weight_clip_values


def _resolve_model_name(model_preset: Optional[str], model_name_or_path: Optional[str]) -> str:
    if model_name_or_path is not None:
        return model_name_or_path
    if model_preset is None:
        raise ValueError("--model_preset or --base_model_name_or_path is required")
    if model_preset not in LARGE_MODEL_PRESETS:
        raise ValueError(
            f"Unknown model preset: {model_preset}. Choices: {', '.join(LARGE_MODEL_PRESETS)}"
        )
    return LARGE_MODEL_PRESETS[model_preset].model_name_or_path


def _load_quantized_model(
    base_model_name_or_path: str,
    checkpoint_dir: str,
    w_bits: int,
    dtype: torch.dtype,
    cache_dir: Optional[str],
):
    config = transformers.AutoConfig.from_pretrained(
        base_model_name_or_path,
        cache_dir=cache_dir,
    )

    class _Args:
        pass

    model_args = _Args()
    model_args.w_bits = w_bits
    model_args.share_embedding = _load_share_embedding(checkpoint_dir)
    training_args = _Args()
    training_args.qat_baseline = "winq"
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
    )
    quantize_lm_projection_linears(model, w_bits, config)
    if model_args.share_embedding:
        model.tie_weights()
    _initialize_weight_clip_values(model, w_bits)

    checkpoint_path = Path(checkpoint_dir)
    index_paths = (
        checkpoint_path / "model.safetensors.index.json",
        checkpoint_path / "pytorch_model.bin.index.json",
    )
    if any(path.exists() for path in index_paths):
        from transformers.modeling_utils import load_sharded_checkpoint

        try:
            load_sharded_checkpoint(model, checkpoint_dir, strict=False, prefer_safe=True)
        except TypeError:
            load_sharded_checkpoint(model, checkpoint_dir, strict=False)
        model.config.use_cache = False
        return model

    loaded = False
    safetensors_path = checkpoint_path / "model.safetensors"
    pytorch_path = checkpoint_path / "pytorch_model.bin"
    if safetensors_path.exists():
        from safetensors.torch import load_file

        state_dict = load_file(str(safetensors_path), device="cpu")
        loaded = True
    elif pytorch_path.exists():
        state_dict = torch.load(pytorch_path, map_location="cpu")
        loaded = True
    else:
        state_dict = None

    if not loaded:
        raise FileNotFoundError(
            f"Could not find model.safetensors or pytorch_model.bin in {checkpoint_dir}"
        )
    model.load_state_dict(state_dict, strict=False)
    model.config.use_cache = False
    return model


def _load_share_embedding(checkpoint_dir: str) -> bool:
    run_config_path = Path(checkpoint_dir).parent / "large_run_config.json"
    if not run_config_path.exists():
        return False
    with run_config_path.open(encoding="utf-8") as handle:
        run_config = json.load(handle)
    return bool(run_config.get("model_args", {}).get("share_embedding", False))


def main(
    checkpoint_dir: str,
    model_preset: Optional[str] = None,
    base_model_name_or_path: Optional[str] = None,
    w_bits: int = 4,
    tasks: str = ",".join(DOWNSTREAM_EVAL_TASKS),
    output_path: Optional[str] = None,
    cache_dir: Optional[str] = None,
    device: str = "cuda",
    bf16: bool = True,
    batch_size: str = "auto",
    limit: Optional[int] = None,
    num_fewshot: int = 0,
    log_samples: bool = False,
):
    base_model = _resolve_model_name(model_preset, base_model_name_or_path)
    dtype = torch.bfloat16 if bf16 else torch.float32
    model = _load_quantized_model(
        base_model_name_or_path=base_model,
        checkpoint_dir=checkpoint_dir,
        w_bits=w_bits,
        dtype=dtype,
        cache_dir=cache_dir,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model,
        cache_dir=cache_dir,
        padding_side="right",
    )
    eval_model = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
    )
    task_list = [task.strip() for task in tasks.split(",") if task.strip()]
    results = evaluator.simple_evaluate(
        model=eval_model,
        tasks=task_list,
        num_fewshot=num_fewshot,
        limit=limit,
        bootstrap_iters=100000,
        log_samples=log_samples,
        verbosity="INFO",
    )

    result_path = Path(output_path) if output_path else Path(checkpoint_dir) / "large_eval_results.json"
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results.get("results", results), indent=2))


if __name__ == "__main__":
    fire.Fire(main)
