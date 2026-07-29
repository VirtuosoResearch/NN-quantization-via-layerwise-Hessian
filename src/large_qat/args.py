from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import transformers

from .presets import (
    FINEWEB_EDU_DATASET,
    LARGE_MODEL_PRESETS,
)
from .quantization_scheme import (
    WEIGHT_QUANTIZERS,
    infer_weight_quantizer,
    validate_weight_quantizer,
)


@dataclass
class LargeModelArguments:
    model_preset: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Named large-model preset. Choices: "
                f"{', '.join(LARGE_MODEL_PRESETS)}."
            )
        },
    )
    input_model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained HF checkpoint to load for large-model QAT."},
    )
    output_model_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Optional final model output directory."},
    )
    w_bits: int = field(default=4)
    weight_quantizer: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Recorded weight quantizer family. Routing is fixed to "
                "stretched_elastic for W2/W0 and lsq otherwise; incompatible "
                "overrides are rejected. W0 is the internal ternary "
                "specialization corresponding to effective W1.58."
            ),
            "choices": WEIGHT_QUANTIZERS,
        },
    )
    a_bits: int = field(
        default=16,
        metadata={
            "help": (
                "Activation bit width used by QuEST and optional STE W/A QAT. "
                "The default 16 leaves activations unquantized."
            )
        },
    )
    quest_hadamard_block_size: int = field(
        default=128,
        metadata={"help": "Power-of-two block size for QuEST Hadamard transforms."},
    )
    quest_weight_trust: Optional[float] = field(
        default=None,
        metadata={"help": "Optional QuEST weight trust threshold in standard deviations."},
    )
    quest_activation_trust: Optional[float] = field(
        default=None,
        metadata={"help": "Optional QuEST activation trust threshold in standard deviations."},
    )
    contain_weight_clip_val: bool = field(
        default=False,
        metadata={"help": "Set for checkpoints already containing WinQ clip values."},
    )
    share_embedding: bool = field(default=False)
    add_bos_token: bool = field(default=False)
    add_eos_token: bool = field(default=False)


@dataclass
class LargeDataArguments:
    dataset_name: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Optional Hugging Face language-modeling dataset. "
                f"Use {FINEWEB_EDU_DATASET} for the paper large setting."
            )
        },
    )
    dataset_config_name: Optional[str] = field(default=None)
    dataset_split: str = field(default="train")
    dataset_text_field: str = field(default="text")
    streaming: bool = field(default=True)
    preprocessing_num_workers: Optional[int] = field(default=None)
    train_jsonl: Optional[str] = field(
        default=None,
        metadata={"help": "JSONL file with one {'text': ...} record per line."},
    )
    eval_jsonl: Optional[str] = field(default=None)
    eval_holdout_records: int = field(
        default=10000,
        metadata={"help": "Prefix records held out when eval_jsonl is omitted."},
    )


@dataclass
class LargeTrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = field(default=None)
    model_max_length: int = field(default=2048)
    train_tokens: int = field(
        default=0,
        metadata={"help": "Target train-token budget used for logging/configuration."},
    )
    wandb_project: str = field(
        default="NN-quantization-large",
        metadata={"help": "Weights & Biases project used when --report_to includes wandb."},
    )
    resume_from_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "Checkpoint directory passed to Trainer.train(...)."},
    )
    resume_streaming_state: bool = field(
        default=True,
        metadata={
            "help": (
                "Restore the checkpoint's exact streaming cursor. Disable when "
                "intentionally changing distributed topology for diagnostics."
            )
        },
    )
    auto_resume: bool = field(
        default=True,
        metadata={
            "help": (
                "When training and resume_from_checkpoint_path is omitted, resume "
                "from the latest checkpoint under output_dir if one exists."
            )
        },
    )
    save_final_model: bool = field(
        default=True,
        metadata={
            "help": (
                "Save the final model after training. Disable for short smoke tests "
                "that only need to verify the training path."
            )
        },
    )
    track_qweight_jumps: bool = field(
        default=False,
        metadata={
            "help": (
                "Track sampled W and Q(W) changes after adjacent optimizer steps. "
                "Only world-process zero performs this diagnostic."
            )
        },
    )
    qweight_jump_start_step: int = field(
        default=0,
        metadata={"help": "First global step retained as the baseline snapshot."},
    )
    qweight_jump_interval: int = field(
        default=1,
        metadata={"help": "Optimizer-step interval between jump snapshots."},
    )
    qweight_jump_stop_after_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Stop training after this many steps beyond qweight_jump_start_step. "
                "Zero leaves the normal Trainer stopping condition unchanged."
            )
        },
    )
    qweight_jump_samples_per_layer: int = field(
        default=65536,
        metadata={
            "help": (
                "Deterministic samples per quantized layer. Use 0 for all weights "
                "only when host-memory and transfer cost is acceptable."
            )
        },
    )
    qweight_jump_include_regex: Optional[str] = field(
        default=None,
        metadata={"help": "Optional regex selecting quantized module names."},
    )
    qweight_jump_log_by_layer: bool = field(
        default=False,
        metadata={"help": "Include per-layer metrics in the diagnostic JSONL."},
    )
    qweight_jump_output_file: Optional[str] = field(
        default=None,
        metadata={
            "help": "Defaults to OUTPUT_DIR/qweight_jump_metrics.jsonl."
        },
    )
    qweight_jump_oscillation_ema_decay: float = field(
        default=0.99,
        metadata={
            "help": (
                "EMA decay for per-weight direction-reversal frequency. "
                "Use qweight_jump_interval=1 for optimizer-step frequency."
            )
        },
    )
    qweight_jump_oscillation_threshold: float = field(
        default=0.005,
        metadata={
            "help": (
                "A sampled weight is EMA-classified as oscillating when its "
                "direction-reversal frequency exceeds this threshold."
            )
        },
    )

    track_boundary_update_distribution: bool = field(
        default=False,
        metadata={
            "help": (
                "Bin sampled real latent-weight updates by the coordinates' "
                "pre-update distance to the nearest quantization boundary. "
                "Only world-process zero performs this diagnostic."
            )
        },
    )
    boundary_update_start_step: int = field(
        default=0,
        metadata={"help": "First global step retained as the baseline snapshot."},
    )
    boundary_update_interval: int = field(
        default=1,
        metadata={"help": "Optimizer-step interval between boundary snapshots."},
    )
    boundary_update_stop_after_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Stop training after this many steps beyond "
                "boundary_update_start_step. Zero disables diagnostic stopping."
            )
        },
    )
    boundary_update_samples_per_layer: int = field(
        default=65536,
        metadata={
            "help": (
                "Deterministic samples per quantized layer for the boundary "
                "diagnostic. Zero retains every coordinate."
            )
        },
    )
    boundary_update_include_regex: Optional[str] = field(
        default=None,
        metadata={"help": "Optional regex selecting quantized module names."},
    )
    boundary_update_log_by_layer: bool = field(
        default=False,
        metadata={"help": "Include per-layer boundary-bin rows in JSONL."},
    )
    boundary_update_output_file: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Defaults to OUTPUT_DIR/boundary_update_distribution.jsonl."
            )
        },
    )
    boundary_update_distance_edges: str = field(
        default="0,0.05,0.1,0.2,0.4,0.8,inf",
        metadata={
            "help": (
                "Comma-separated left-closed bin edges for "
                "d=min_j|W/alpha-m_j|; the first edge must be 0 and the last inf."
            )
        },
    )

    # Large-model QAT baseline and method-specific training parameters.
    qat_baseline: str = field(
        default="winq",
        metadata={
            "choices": [
                "ste",
                "aqg",
                "jacquant",
                "quest",
                "cage",
                "winq",
                "cpjs",
                "qtrust",
            ]
        },
    )
    aqg_sigma_step_ratio: float = field(
        default=0.25,
        metadata={
            "help": (
                "Gaussian smoothing sigma in units of one quantization-level "
                "spacing for Analytic Quantized Gradient (AQG)."
            )
        },
    )
    aqg_gaussian_truncation: float = field(
        default=6.0,
        metadata={
            "help": (
                "Omit AQG decision-boundary terms beyond this many Gaussian "
                "standard deviations."
            )
        },
    )
    aqg_analytic_scale_response: bool = field(
        default=True,
        metadata={
            "help": (
                "Use the analytic smoothed-quantizer response for learned "
                "scales. Disabling this freezes the scales and is intended "
                "only as a response-cost ablation."
            )
        },
    )
    aqg_weight_backward: Optional[str] = field(
        default=None,
        metadata={
            "choices": ["ste", "aqg"],
            "help": (
                "Backward Jacobian for latent quantized weights. When omitted, "
                "AQG uses its Gaussian-smoothed Jacobian."
            ),
        },
    )
    aqg_scale_backward: Optional[str] = field(
        default=None,
        metadata={
            "choices": ["ste", "aqg", "frozen"],
            "help": (
                "Backward Jacobian for learned quantization scales. When "
                "omitted, aqg_analytic_scale_response preserves the legacy "
                "AQG behavior."
            ),
        },
    )
    jacquant_group_size: int = field(
        default=128,
        metadata={
            "help": (
                "Number of consecutive input-dimension weights sharing one "
                "JacQuant surrogate-Jacobian scalar."
            )
        },
    )
    jacquant_update_interval: int = field(
        default=100,
        metadata={"help": "Optimizer steps between JacQuant probe refreshes."},
    )
    jacquant_probe_sigma: float = field(
        default=1e-3,
        metadata={"help": "Standard deviation of JacQuant Gaussian probes."},
    )
    jacquant_beta: float = field(
        default=0.9,
        metadata={
            "help": (
                "Weight of the new clipped slope in the JacQuant EMA update."
            )
        },
    )
    jacquant_eps: float = field(
        default=1e-8,
        metadata={"help": "Least-squares denominator epsilon for JacQuant."},
    )
    cpjs_gamma: float = field(
        default=1.0,
        metadata={"help": "Curvature penalty strength gamma for CPJS."},
    )
    cpjs_eps: float = field(
        default=1e-8,
        metadata={"help": "Numerical-stability constant eps for CPJS."},
    )
    cpjs_granularity: str = field(
        default="layer",
        metadata={
            "help": "CPJS secant granularity.",
            "choices": ["layer", "group"],
        },
    )
    cpjs_group_size: int = field(
        default=128,
        metadata={
            "help": "CPJS group size along each linear layer's input dimension."
        },
    )
    cpjs_beta: float = field(
        default=0.9,
        metadata={"help": "EMA decay for the group-wise CPJS secant states."},
    )
    qtrust_samples_per_layer: int = field(
        default=8192,
        metadata={
            "help": (
                "Fixed sampled coordinates per quantized matrix used to estimate "
                "actual quantized-weight update energy. Use 0 for every weight."
            )
        },
    )
    qtrust_calibration_steps: int = field(
        default=100,
        metadata={
            "help": (
                "Initial unmodified optimizer steps used to estimate each layer's "
                "reference E_Q/E_W ratio."
            )
        },
    )
    qtrust_tolerance: float = field(
        default=2.0,
        metadata={
            "help": (
                "Allowed multiple of the calibrated layerwise E_Q/E_W ratio."
            )
        },
    )
    qtrust_ema_decay: float = field(
        default=0.95,
        metadata={"help": "EMA decay used during qtrust calibration."},
    )
    qtrust_backtrack_factor: float = field(
        default=0.5,
        metadata={
            "help": "Multiplicative factor between qtrust backtracking candidates."
        },
    )
    qtrust_max_backtracks: int = field(
        default=7,
        metadata={
            "help": (
                "Number of positive qtrust candidates, starting at 1; a zero-step "
                "fallback is always included."
            )
        },
    )
    qtrust_stop_after_steps: int = field(
        default=0,
        metadata={
            "help": (
                "Stop training after this many optimizer steps under qtrust. "
                "This leaves max_steps unchanged, so a resumed cosine scheduler "
                "keeps the original training horizon. Zero disables early stop."
            )
        },
    )
    cage_lambda: float = field(default=0.1)
    cage_silence_ratio: float = field(default=0.9)
    cage_schedule: str = field(
        default="linear_ramp",
        metadata={"choices": ["linear_ramp", "constant"]},
    )
    winq_reinit_steps: int = field(default=200)
    winq_reinit_alpha: float = field(default=0.2)
    winq_reinit_checkpoint_count: int = field(
        default=10,
        metadata={
            "help": (
                "When starting WinQ from winq_ste_checkpoint_path, save and "
                "permanently retain this many consecutive post-interpolation "
                "optimizer-step checkpoints before returning to save_steps. "
                "Set to 0 to disable."
            )
        },
    )
    winq_ste_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={
            "help": (
                "Full STE Trainer checkpoint used to start a new WinQ run. The "
                "checkpoint's model/optimizer/scheduler/global step are restored, "
                "then one WinQ interpolation is applied before training continues. "
                "An existing checkpoint in output_dir takes precedence on restart."
            )
        },
    )
    winq_noise_sigma: float = field(default=0.0)
    winq_clip_noise_sigma: float = field(default=0.0)
    winq_noise_location: str = field(
        default="none",
        metadata={"choices": ["none", "pre", "post", "both"]},
    )
    winq_freeze_noise: bool = field(default=False)


def parse_large_args():
    parser = transformers.HfArgumentParser(
        (LargeModelArguments, LargeDataArguments, LargeTrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    _apply_large_model_preset(model_args)
    if model_args.weight_quantizer is None:
        model_args.weight_quantizer = infer_weight_quantizer(model_args)
    if model_args.input_model_name_or_path is None:
        raise ValueError("--input_model_name_or_path or --model_preset is required")
    if data_args.train_jsonl is None and data_args.dataset_name is None and training_args.do_train:
        raise ValueError(
            "--train_jsonl or --dataset_name is required when --do_train is enabled"
        )
    if training_args.qat_baseline not in {
        "ste",
        "aqg",
        "jacquant",
        "quest",
        "cage",
        "winq",
        "cpjs",
        "qtrust",
    }:
        raise ValueError(f"Unknown QAT baseline: {training_args.qat_baseline}")
    validate_weight_quantizer(model_args.weight_quantizer, model_args.w_bits)
    if training_args.qat_baseline == "aqg":
        if (
            not math.isfinite(training_args.aqg_sigma_step_ratio)
            or training_args.aqg_sigma_step_ratio <= 0
        ):
            raise ValueError("--aqg_sigma_step_ratio must be finite and positive")
        if (
            not math.isfinite(training_args.aqg_gaussian_truncation)
            or training_args.aqg_gaussian_truncation <= 0
        ):
            raise ValueError("--aqg_gaussian_truncation must be finite and positive")
        if training_args.aqg_weight_backward not in {None, "ste", "aqg"}:
            raise ValueError("--aqg_weight_backward must be ste or aqg")
        if training_args.aqg_scale_backward not in {
            None,
            "ste",
            "aqg",
            "frozen",
        }:
            raise ValueError(
                "--aqg_scale_backward must be ste, aqg, or frozen"
            )
    if training_args.qat_baseline == "jacquant":
        if training_args.jacquant_group_size <= 0:
            raise ValueError("--jacquant_group_size must be positive")
        if training_args.jacquant_update_interval <= 0:
            raise ValueError("--jacquant_update_interval must be positive")
        if (
            not math.isfinite(training_args.jacquant_probe_sigma)
            or training_args.jacquant_probe_sigma <= 0
        ):
            raise ValueError("--jacquant_probe_sigma must be finite and positive")
        if (
            not math.isfinite(training_args.jacquant_beta)
            or not 0 < training_args.jacquant_beta <= 1
        ):
            raise ValueError("--jacquant_beta must be finite and in (0, 1]")
        if (
            not math.isfinite(training_args.jacquant_eps)
            or training_args.jacquant_eps <= 0
        ):
            raise ValueError("--jacquant_eps must be finite and positive")
    if training_args.qat_baseline == "cpjs":
        if training_args.cpjs_gamma < 0:
            raise ValueError("--cpjs_gamma must be non-negative")
        if not math.isfinite(training_args.cpjs_gamma):
            raise ValueError("--cpjs_gamma must be finite")
        if training_args.cpjs_eps <= 0 or not math.isfinite(training_args.cpjs_eps):
            raise ValueError("--cpjs_eps must be finite and positive")
        if training_args.cpjs_granularity not in {"layer", "group"}:
            raise ValueError("--cpjs_granularity must be layer or group")
        if training_args.cpjs_group_size <= 0:
            raise ValueError("--cpjs_group_size must be positive")
        if (
            not math.isfinite(training_args.cpjs_beta)
            or not 0 < training_args.cpjs_beta < 1
        ):
            raise ValueError("--cpjs_beta must be finite and in (0, 1)")
    if training_args.qat_baseline == "qtrust":
        if training_args.qtrust_samples_per_layer < 0:
            raise ValueError("--qtrust_samples_per_layer must be non-negative")
        if training_args.qtrust_calibration_steps <= 0:
            raise ValueError("--qtrust_calibration_steps must be positive")
        if (
            not math.isfinite(training_args.qtrust_tolerance)
            or training_args.qtrust_tolerance <= 0
        ):
            raise ValueError("--qtrust_tolerance must be finite and positive")
        if (
            not math.isfinite(training_args.qtrust_ema_decay)
            or not 0 <= training_args.qtrust_ema_decay < 1
        ):
            raise ValueError("--qtrust_ema_decay must be in [0, 1)")
        if (
            not math.isfinite(training_args.qtrust_backtrack_factor)
            or not 0 < training_args.qtrust_backtrack_factor < 1
        ):
            raise ValueError("--qtrust_backtrack_factor must be in (0, 1)")
        if training_args.qtrust_max_backtracks <= 0:
            raise ValueError("--qtrust_max_backtracks must be positive")
        if training_args.qtrust_stop_after_steps < 0:
            raise ValueError("--qtrust_stop_after_steps must be non-negative")
    if training_args.cage_schedule not in {"linear_ramp", "constant"}:
        raise ValueError(f"Unknown CAGE schedule: {training_args.cage_schedule}")
    if training_args.winq_noise_location not in {"none", "pre", "post", "both"}:
        raise ValueError(f"Unknown WinQ noise location: {training_args.winq_noise_location}")
    if training_args.winq_reinit_checkpoint_count < 0:
        raise ValueError("--winq_reinit_checkpoint_count must be non-negative")
    if training_args.winq_ste_checkpoint_path and training_args.qat_baseline != "winq":
        raise ValueError("--winq_ste_checkpoint_path requires --qat_baseline winq")
    if training_args.qat_baseline == "quest":
        if not (model_args.w_bits == 0 or model_args.w_bits in range(1, 9)):
            raise ValueError(
                "QuEST requires --w_bits=0 for effective W1.58, or --w_bits "
                "between 1 and 8"
            )
        if not (model_args.a_bits in range(1, 9) or model_args.a_bits == 16):
            raise ValueError(
                "QuEST requires --a_bits between 1 and 8, or 16 to disable "
                "activation quantization"
            )
        block_size = model_args.quest_hadamard_block_size
        if block_size <= 0 or block_size & (block_size - 1):
            raise ValueError("--quest_hadamard_block_size must be a power of two")
    if training_args.qat_baseline in {"ste", "aqg", "jacquant", "qtrust"} and not (
        model_args.a_bits in range(1, 9) or model_args.a_bits == 16
    ):
        raise ValueError(
            "STE/AQG/JacQuant/qtrust requires --a_bits between 1 and 8, or 16 to disable "
            "activation quantization"
        )
    if training_args.qweight_jump_start_step < 0:
        raise ValueError("--qweight_jump_start_step must be non-negative")
    if training_args.qweight_jump_interval <= 0:
        raise ValueError("--qweight_jump_interval must be positive")
    if training_args.qweight_jump_stop_after_steps < 0:
        raise ValueError("--qweight_jump_stop_after_steps must be non-negative")
    if training_args.qweight_jump_samples_per_layer < 0:
        raise ValueError("--qweight_jump_samples_per_layer must be non-negative")
    if not 0 <= training_args.qweight_jump_oscillation_ema_decay < 1:
        raise ValueError(
            "--qweight_jump_oscillation_ema_decay must be in [0, 1)"
        )
    if training_args.qweight_jump_oscillation_threshold < 0:
        raise ValueError(
            "--qweight_jump_oscillation_threshold must be non-negative"
        )
    if training_args.boundary_update_start_step < 0:
        raise ValueError("--boundary_update_start_step must be non-negative")
    if training_args.boundary_update_interval <= 0:
        raise ValueError("--boundary_update_interval must be positive")
    if training_args.boundary_update_stop_after_steps < 0:
        raise ValueError(
            "--boundary_update_stop_after_steps must be non-negative"
        )
    if training_args.boundary_update_samples_per_layer < 0:
        raise ValueError(
            "--boundary_update_samples_per_layer must be non-negative"
        )
    from .boundary_update_distribution import parse_boundary_distance_edges

    parse_boundary_distance_edges(training_args.boundary_update_distance_edges)
    return model_args, data_args, training_args


def _apply_large_model_preset(model_args: LargeModelArguments) -> None:
    if model_args.model_preset is None:
        return
    if model_args.model_preset not in LARGE_MODEL_PRESETS:
        raise ValueError(
            f"Unknown model preset: {model_args.model_preset}. "
            f"Choices: {', '.join(LARGE_MODEL_PRESETS)}"
        )
    if model_args.input_model_name_or_path is None:
        model_args.input_model_name_or_path = LARGE_MODEL_PRESETS[
            model_args.model_preset
        ].model_name_or_path
