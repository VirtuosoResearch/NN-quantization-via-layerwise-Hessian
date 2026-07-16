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
from large_qat.quantization_scheme import infer_weight_quantizer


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
    a_bits: Optional[int],
    qat_baseline: Optional[str],
    quest_hadamard_block_size: Optional[int],
    quest_weight_trust: Optional[float],
    quest_activation_trust: Optional[float],
    dtype: torch.dtype,
    cache_dir: Optional[str],
):
    config = transformers.AutoConfig.from_pretrained(
        base_model_name_or_path,
        cache_dir=cache_dir,
    )

    class _Args:
        pass

    run_config = _load_run_config(checkpoint_dir)
    saved_model_args = run_config.get("model_args", {})
    saved_training_args = run_config.get("training_args", {})

    model_args = _Args()
    model_args.w_bits = w_bits
    quantizer_args = dict(saved_model_args)
    quantizer_args["w_bits"] = w_bits
    model_args.weight_quantizer = infer_weight_quantizer(quantizer_args)
    model_args.a_bits = int(
        a_bits if a_bits is not None else saved_model_args.get("a_bits", 4)
    )
    model_args.quest_hadamard_block_size = int(
        quest_hadamard_block_size
        if quest_hadamard_block_size is not None
        else saved_model_args.get("quest_hadamard_block_size", 128)
    )
    model_args.quest_weight_trust = (
        quest_weight_trust
        if quest_weight_trust is not None
        else saved_model_args.get("quest_weight_trust")
    )
    model_args.quest_activation_trust = (
        quest_activation_trust
        if quest_activation_trust is not None
        else saved_model_args.get("quest_activation_trust")
    )
    model_args.share_embedding = bool(saved_model_args.get("share_embedding", False))
    training_args = _Args()
    training_args.qat_baseline = (
        qat_baseline or saved_training_args.get("qat_baseline") or "winq"
    )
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


def _load_run_config(checkpoint_dir: str) -> dict:
    checkpoint_path = Path(checkpoint_dir)
    candidates = (
        checkpoint_path / "large_run_config.json",
        checkpoint_path.parent / "large_run_config.json",
        checkpoint_path.parent.parent / "large_run_config.json",
    )
    for run_config_path in candidates:
        if run_config_path.exists():
            with run_config_path.open(encoding="utf-8") as handle:
                return json.load(handle)
    return {}


def main(
    checkpoint_dir: str,
    model_preset: Optional[str] = None,
    base_model_name_or_path: Optional[str] = None,
    w_bits: int = 4,
    a_bits: Optional[int] = None,
    qat_baseline: Optional[str] = None,
    quest_hadamard_block_size: Optional[int] = None,
    quest_weight_trust: Optional[float] = None,
    quest_activation_trust: Optional[float] = None,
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
        a_bits=a_bits,
        qat_baseline=qat_baseline,
        quest_hadamard_block_size=quest_hadamard_block_size,
        quest_weight_trust=quest_weight_trust,
        quest_activation_trust=quest_activation_trust,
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
