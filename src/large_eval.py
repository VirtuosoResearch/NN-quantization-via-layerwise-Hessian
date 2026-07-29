from __future__ import annotations

import gc
import json
from numbers import Real
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import fire
import torch
import transformers
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from large_qat.models import quantize_lm_projection_linears
from large_qat.presets import DOWNSTREAM_EVAL_TASKS, LARGE_MODEL_PRESETS
from large_qat.train import _configure_winq_config, _initialize_weight_clip_values
from large_qat.quantization_scheme import infer_weight_quantizer


QA_EVAL_TASKS: Tuple[str, ...] = tuple(
    task for task in DOWNSTREAM_EVAL_TASKS if task != "wikitext"
)
CUSTOM_TASKS_DIR = Path(__file__).resolve().parent / "lm_eval_tasks"
TASK_RESULT_MAPPING_KEYS: Tuple[str, ...] = (
    "results",
    "groups",
    "group_subtasks",
    "configs",
    "versions",
    "n-shot",
    "higher_is_better",
    "n-samples",
    "samples",
)
WEIGHT_CLIP_SUFFIX = ".weight_clip_val"
QUANTIZATION_SCALE_DTYPE_POLICY = "checkpoint_state_v1"


def _torch_load_state_dict(path: Path) -> Mapping[str, torch.Tensor]:
    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state_dict = torch.load(path, map_location="cpu")
    if not isinstance(state_dict, Mapping):
        raise TypeError(
            f"Expected a state-dict mapping in {path}, got "
            f"{type(state_dict).__name__}"
        )
    return state_dict


def _load_sharded_weight_clip_state(
    checkpoint_path: Path,
    index_path: Path,
) -> Dict[str, torch.Tensor]:
    """Load only quantization scales needed to reproduce checkpoint dtypes."""
    with index_path.open(encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise ValueError(f"Checkpoint index has no weight_map: {index_path}")

    keys_by_shard: Dict[str, list[str]] = {}
    for key, shard_name in weight_map.items():
        if key.endswith(WEIGHT_CLIP_SUFFIX):
            keys_by_shard.setdefault(shard_name, []).append(key)

    scale_state: Dict[str, torch.Tensor] = {}
    for shard_name, keys in keys_by_shard.items():
        shard_path = checkpoint_path / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Checkpoint shard not found: {shard_path}")
        if shard_path.suffix == ".safetensors":
            from safetensors import safe_open

            with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
                for key in keys:
                    scale_state[key] = handle.get_tensor(key)
        else:
            shard_state = _torch_load_state_dict(shard_path)
            for key in keys:
                if key not in shard_state:
                    raise KeyError(f"{key} is missing from checkpoint shard {shard_path}")
                scale_state[key] = shard_state[key]
    return scale_state


def _align_weight_clip_dtypes(
    model: torch.nn.Module,
    checkpoint_state: Mapping[str, torch.Tensor],
) -> Tuple[str, ...]:
    """Match scale parameter dtypes before loading a QAT checkpoint.

    Historical BF16 QAT runs used BF16 ``weight_clip_val`` parameters, while
    current runs train these scales in FP32.  Loading a BF16 scale into a newly
    constructed FP32 parameter silently changes W2 quantization boundaries.
    Preserve the dtype stored by each checkpoint instead.
    """
    model_parameters = dict(model.named_parameters())
    checkpoint_scales = {
        name: tensor
        for name, tensor in checkpoint_state.items()
        if name.endswith(WEIGHT_CLIP_SUFFIX)
    }
    model_scale_names = {
        name for name in model_parameters if name.endswith(WEIGHT_CLIP_SUFFIX)
    }
    missing_model_parameters = sorted(
        name for name in checkpoint_scales if name not in model_parameters
    )
    if missing_model_parameters:
        preview = ", ".join(missing_model_parameters[:3])
        raise KeyError(
            "Checkpoint quantization scales do not match the reconstructed model: "
            f"{preview}"
        )
    missing_checkpoint_scales = sorted(model_scale_names - checkpoint_scales.keys())
    if missing_checkpoint_scales:
        preview = ", ".join(missing_checkpoint_scales[:3])
        raise KeyError(
            "Reconstructed quantized model scales are missing from the checkpoint: "
            f"{preview}"
        )

    for name, tensor in checkpoint_scales.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"Checkpoint value {name} must be a tensor, got "
                f"{type(tensor).__name__}"
            )
        parameter = model_parameters[name]
        if parameter.dtype != tensor.dtype:
            parameter.data = parameter.data.to(dtype=tensor.dtype)

    dtype_names = tuple(
        sorted({str(tensor.dtype) for tensor in checkpoint_scales.values()})
    )
    if checkpoint_scales:
        print(
            "Restored checkpoint quantization-scale dtype: "
            f"{len(checkpoint_scales)} weight_clip_val parameters; "
            f"dtype={','.join(dtype_names)}",
            flush=True,
        )
    return dtype_names


def _weight_clip_dtype_names(model: torch.nn.Module) -> Tuple[str, ...]:
    return tuple(
        sorted(
            {
                str(parameter.dtype)
                for name, parameter in model.named_parameters()
                if name.endswith(WEIGHT_CLIP_SUFFIX)
            }
        )
    )


def _json_default(value):
    """Convert lm-eval config objects that the standard JSON encoder rejects."""
    if callable(value):
        module = getattr(value, "__module__", None)
        qualname = getattr(value, "__qualname__", getattr(value, "__name__", None))
        if module and qualname:
            return f"{module}.{qualname}"
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except (TypeError, ValueError):
            pass
    return str(value)


def _write_json_atomic(path: Path, value: Dict) -> None:
    serialized = json.dumps(value, indent=2, default=_json_default)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        handle.write(serialized)
        handle.write("\n")
    temporary_path.replace(path)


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
    resolved_a_bits = a_bits
    if resolved_a_bits is None:
        resolved_a_bits = saved_model_args.get("a_bits")
    if resolved_a_bits is None:
        resolved_a_bits = 16
    model_args.a_bits = int(resolved_a_bits)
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
    safe_index_path = checkpoint_path / "model.safetensors.index.json"
    pytorch_index_path = checkpoint_path / "pytorch_model.bin.index.json"
    index_path = next(
        (
            path
            for path in (safe_index_path, pytorch_index_path)
            if path.exists()
        ),
        None,
    )
    if index_path is not None:
        from transformers.modeling_utils import load_sharded_checkpoint

        scale_state = _load_sharded_weight_clip_state(
            checkpoint_path,
            index_path,
        )
        _align_weight_clip_dtypes(model, scale_state)
        del scale_state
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
        state_dict = _torch_load_state_dict(pytorch_path)
        loaded = True
    else:
        state_dict = None

    if not loaded:
        raise FileNotFoundError(
            f"Could not find model.safetensors or pytorch_model.bin in {checkpoint_dir}"
        )
    _align_weight_clip_dtypes(model, state_dict)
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


def _resolve_eval_settings(
    checkpoint_dir: str,
    model_preset: Optional[str],
    base_model_name_or_path: Optional[str],
    w_bits: Optional[int],
    a_bits: Optional[int],
    qat_baseline: Optional[str],
    cache_dir: Optional[str],
) -> Tuple[dict, str, int, int, str, Optional[str]]:
    run_config = _load_run_config(checkpoint_dir)
    saved_model_args = run_config.get("model_args", {})
    saved_training_args = run_config.get("training_args", {})

    if base_model_name_or_path is not None:
        resolved_base_model = _resolve_model_name(
            None,
            base_model_name_or_path,
        )
    elif model_preset is not None:
        resolved_base_model = _resolve_model_name(model_preset, None)
    else:
        resolved_base_model = _resolve_model_name(
            saved_model_args.get("model_preset"),
            saved_model_args.get("input_model_name_or_path"),
        )

    resolved_w_bits = (
        w_bits if w_bits is not None else saved_model_args.get("w_bits")
    )
    if resolved_w_bits is None:
        raise ValueError(
            "Could not infer the checkpoint weight bit width; pass --w_bits."
        )
    resolved_a_bits = a_bits
    if resolved_a_bits is None:
        resolved_a_bits = saved_model_args.get("a_bits")
    if resolved_a_bits is None:
        resolved_a_bits = 16
    resolved_baseline = (
        qat_baseline
        or saved_training_args.get("qat_baseline")
        or "winq"
    )
    resolved_cache_dir = cache_dir or saved_training_args.get("cache_dir")
    return (
        run_config,
        resolved_base_model,
        int(resolved_w_bits),
        int(resolved_a_bits),
        resolved_baseline,
        resolved_cache_dir,
    )


def _first_metric(
    task_metrics: Dict,
    metric_names: Sequence[str],
) -> Tuple[Optional[str], Optional[float]]:
    for metric_name in metric_names:
        value = task_metrics.get(metric_name)
        if isinstance(value, Real):
            return metric_name, float(value)
    return None, None


def _parse_task_list(tasks: Union[str, Sequence[str]]) -> list[str]:
    if isinstance(tasks, str):
        values = (tasks,)
    elif isinstance(tasks, (tuple, list)):
        values = tasks
    else:
        raise TypeError(
            "--tasks must be a comma-separated string or a sequence of task names, "
            f"got {type(tasks).__name__}"
        )

    task_list = []
    for value in values:
        if not isinstance(value, str):
            raise TypeError(
                "Every --tasks value must be a string, "
                f"got {type(value).__name__}"
            )
        task_list.extend(
            task.strip()
            for task in value.split(",")
            if task.strip()
        )
    if not task_list:
        raise ValueError("--tasks must contain at least one task")
    return task_list


def _summarize_benchmark_results(results: Dict) -> Dict:
    task_results = results.get("results", {})
    summary = {
        "perplexity": None,
        "test_accuracy": None,
        "qa_accuracy": {},
        "qa_accuracy_metric": {},
    }

    wikitext_metrics = task_results.get("wikitext", {})
    _, perplexity = _first_metric(
        wikitext_metrics,
        (
            "word_perplexity,none",
            "word_perplexity",
            "perplexity,none",
            "perplexity",
        ),
    )
    summary["perplexity"] = perplexity

    qa_values = []
    for task in QA_EVAL_TASKS:
        if task not in task_results:
            continue
        metric_name, accuracy = _first_metric(
            task_results[task],
            (
                "acc_norm,none",
                "acc_norm",
                "acc,none",
                "acc",
            ),
        )
        if accuracy is None:
            continue
        summary["qa_accuracy"][task] = accuracy
        summary["qa_accuracy_metric"][task] = metric_name
        qa_values.append(accuracy)

    if qa_values:
        summary["test_accuracy"] = sum(qa_values) / len(qa_values)
    summary["num_qa_tasks"] = len(qa_values)
    return summary


def _evaluate_tasks_sequentially(
    eval_model: HFLM,
    task_list: Sequence[str],
    task_manager: TaskManager,
    num_fewshot: int,
    limit: Optional[int],
    bootstrap_iters: int,
    log_samples: bool,
) -> Dict:
    """Evaluate task specifications one at a time to bound host RAM usage."""
    merged_results: Optional[Dict] = None
    for task_index, task_name in enumerate(task_list, start=1):
        print(
            f"Evaluating task {task_index}/{len(task_list)}: {task_name}",
            flush=True,
        )
        task_results = evaluator.simple_evaluate(
            model=eval_model,
            tasks=[task_name],
            task_manager=task_manager,
            num_fewshot=num_fewshot,
            limit=limit,
            bootstrap_iters=bootstrap_iters,
            log_samples=log_samples,
            verbosity="INFO",
        )
        if task_results is None:
            raise RuntimeError(
                f"lm-eval returned no results for task {task_name}"
            )

        if merged_results is None:
            merged_results = {
                key: (
                    dict(value)
                    if key in TASK_RESULT_MAPPING_KEYS
                    and isinstance(value, dict)
                    else value
                )
                for key, value in task_results.items()
            }
        else:
            for key in TASK_RESULT_MAPPING_KEYS:
                value = task_results.get(key)
                if isinstance(value, dict):
                    merged_results.setdefault(key, {}).update(value)

        del task_results
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if merged_results is None:
        raise ValueError("No evaluation tasks were provided")
    return merged_results


def _log_results_to_wandb(
    summary: Dict,
    checkpoint_dir: str,
    base_model: str,
    w_bits: int,
    a_bits: int,
    qat_baseline: str,
    max_length: int,
    tasks: Sequence[str],
    project: str,
    entity: Optional[str],
    run_name: Optional[str],
) -> None:
    try:
        import wandb
    except ImportError as exc:
        raise ImportError(
            "wandb is required when --log_to_wandb=True"
        ) from exc

    run = wandb.init(
        project=project,
        entity=entity,
        name=run_name,
        job_type="evaluation",
        config={
            "checkpoint_dir": str(Path(checkpoint_dir).expanduser().resolve()),
            "base_model_name_or_path": base_model,
            "w_bits": w_bits,
            "a_bits": a_bits,
            "qat_baseline": qat_baseline,
            "max_length": max_length,
            "tasks": list(tasks),
        },
    )
    payload = {
        "eval/perplexity": summary["perplexity"],
        "eval/test_accuracy": summary["test_accuracy"],
        "eval/num_qa_tasks": summary["num_qa_tasks"],
    }
    payload.update(
        {
            f"eval/{task}/accuracy": accuracy
            for task, accuracy in summary["qa_accuracy"].items()
        }
    )
    run.log(
        {
            key: value
            for key, value in payload.items()
            if value is not None
        }
    )
    run.summary.update(
        {
            key: value
            for key, value in payload.items()
            if value is not None
        }
    )
    run.finish()


def main(
    checkpoint_dir: str,
    model_preset: Optional[str] = None,
    base_model_name_or_path: Optional[str] = None,
    w_bits: Optional[int] = None,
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
    batch_size: str = "16",
    max_length: Optional[int] = None,
    limit: Optional[int] = None,
    num_fewshot: int = 0,
    bootstrap_iters: int = 0,
    log_samples: bool = False,
    log_to_wandb: bool = False,
    wandb_project: Optional[str] = None,
    wandb_entity: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
):
    checkpoint_path = Path(checkpoint_dir).expanduser()
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(
            f"Checkpoint directory not found: {checkpoint_path}"
        )

    target_device = torch.device(device)
    if target_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "--device=cuda was requested, but this process could not "
                "initialize the allocated GPU"
            )
        if target_device.index is None:
            target_device = torch.device("cuda", 0)
        torch.cuda.set_device(target_device)
        torch.empty(1, device=target_device)
        print(
            "CUDA context initialized before checkpoint loading: "
            f"{target_device} ({torch.cuda.get_device_name(target_device)})",
            flush=True,
        )

    (
        run_config,
        base_model,
        resolved_w_bits,
        resolved_a_bits,
        resolved_baseline,
        resolved_cache_dir,
    ) = _resolve_eval_settings(
        checkpoint_dir=checkpoint_dir,
        model_preset=model_preset,
        base_model_name_or_path=base_model_name_or_path,
        w_bits=w_bits,
        a_bits=a_bits,
        qat_baseline=qat_baseline,
        cache_dir=cache_dir,
    )
    dtype = torch.bfloat16 if bf16 else torch.float32
    model = _load_quantized_model(
        base_model_name_or_path=base_model,
        checkpoint_dir=checkpoint_dir,
        w_bits=resolved_w_bits,
        a_bits=resolved_a_bits,
        qat_baseline=resolved_baseline,
        quest_hadamard_block_size=quest_hadamard_block_size,
        quest_weight_trust=quest_weight_trust,
        quest_activation_trust=quest_activation_trust,
        dtype=dtype,
        cache_dir=resolved_cache_dir,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        base_model,
        cache_dir=resolved_cache_dir,
        padding_side="right",
        add_bos_token=bool(
            run_config.get("model_args", {}).get("add_bos_token", False)
        ),
        add_eos_token=bool(
            run_config.get("model_args", {}).get("add_eos_token", False)
        ),
    )
    saved_training_args = run_config.get("training_args", {})
    resolved_max_length = (
        int(max_length)
        if max_length is not None
        else int(saved_training_args.get("model_max_length", 2048))
    )
    if resolved_max_length <= 0:
        raise ValueError(
            f"--max_length must be a positive integer, got {resolved_max_length}"
        )

    model.eval()
    model.to(target_device)
    model_device = next(model.parameters()).device
    if model_device.type != target_device.type:
        raise RuntimeError(
            f"Failed to move the evaluation model to {target_device}; "
            f"the first parameter is on {model_device}"
        )
    device_description = str(model_device)
    if model_device.type == "cuda":
        device_description += f" ({torch.cuda.get_device_name(model_device)})"
    print(f"Evaluation model device: {device_description}", flush=True)
    print(f"Evaluation maximum sequence length: {resolved_max_length}", flush=True)

    eval_model = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device,
        max_length=resolved_max_length,
    )
    task_list = _parse_task_list(tasks)
    task_manager = TaskManager(include_path=str(CUSTOM_TASKS_DIR))
    results = _evaluate_tasks_sequentially(
        eval_model=eval_model,
        task_list=task_list,
        task_manager=task_manager,
        num_fewshot=num_fewshot,
        limit=limit,
        bootstrap_iters=bootstrap_iters,
        log_samples=log_samples,
    )

    summary = _summarize_benchmark_results(results)
    results["summary"] = summary
    results["checkpoint"] = {
        "checkpoint_dir": str(Path(checkpoint_dir).expanduser().resolve()),
        "base_model_name_or_path": base_model,
        "w_bits": resolved_w_bits,
        "a_bits": resolved_a_bits,
        "qat_baseline": resolved_baseline,
        "max_length": resolved_max_length,
        "quantization_scale_dtype_policy": QUANTIZATION_SCALE_DTYPE_POLICY,
        "weight_clip_val_dtypes": list(_weight_clip_dtype_names(model)),
    }
    result_path = (
        Path(output_path)
        if output_path
        else Path(checkpoint_dir) / "large_eval_results.json"
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(result_path, results)

    print(json.dumps(results.get("results", results), indent=2))
    if summary["perplexity"] is not None:
        print(f"WikiText2 perplexity: {summary['perplexity']:.6f}")
    else:
        print("WikiText2 perplexity: not evaluated")
    for task, accuracy in summary["qa_accuracy"].items():
        metric_name = summary["qa_accuracy_metric"][task]
        print(f"{task} accuracy ({metric_name}): {accuracy:.6f}")
    if summary["test_accuracy"] is not None:
        print(
            "QA mean test accuracy: "
            f"{summary['test_accuracy']:.6f} "
            f"over {summary['num_qa_tasks']} tasks"
        )
    else:
        print("QA mean test accuracy: not evaluated")
    print(f"Evaluation results: {result_path}")

    if log_to_wandb:
        resolved_wandb_project = (
            wandb_project
            or saved_training_args.get("wandb_project")
            or "NN-quantization-large"
        )
        resolved_wandb_run_name = wandb_run_name
        if resolved_wandb_run_name is None and saved_training_args.get("run_name"):
            resolved_wandb_run_name = f"{saved_training_args['run_name']}-eval"
        _log_results_to_wandb(
            summary=summary,
            checkpoint_dir=checkpoint_dir,
            base_model=base_model,
            w_bits=resolved_w_bits,
            a_bits=resolved_a_bits,
            qat_baseline=resolved_baseline,
            max_length=resolved_max_length,
            tasks=task_list,
            project=resolved_wandb_project,
            entity=wandb_entity,
            run_name=resolved_wandb_run_name,
        )


if __name__ == "__main__":
    fire.Fire(main)
