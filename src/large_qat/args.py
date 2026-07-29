from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import transformers

from .presets import FINEWEB_EDU_DATASET, LARGE_MODEL_PRESETS
from .quantization_scheme import (
    WEIGHT_QUANTIZERS,
    infer_weight_quantizer,
    validate_weight_quantizer,
)


@dataclass
class LargeModelArguments:
    model_preset: Optional[str] = field(
        default=None,
        metadata={"help": f"Named model preset. Choices: {', '.join(LARGE_MODEL_PRESETS)}."},
    )
    input_model_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Pretrained Hugging Face checkpoint used for QAT."},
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
                "Weight quantizer family. W0/W2 use stretched_elastic and all "
                "other supported widths use lsq. W0 is ternary quantization."
            ),
            "choices": WEIGHT_QUANTIZERS,
        },
    )
    a_bits: int = field(
        default=16,
        metadata={
            "help": "Activation bit width from 1 to 8; 16 disables activation quantization."
        },
    )
    initialize_quantization_scales: bool = field(
        default=True,
        metadata={
            "help": "Initialize learned quantization scales from pretrained weights."
        },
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
                f"Use {FINEWEB_EDU_DATASET} for the large-scale setting."
            )
        },
    )
    dataset_config_name: Optional[str] = field(default=None)
    dataset_split: str = field(default="train")
    dataset_text_field: str = field(default="text")
    streaming: bool = field(default=True)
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
    wandb_project: str = field(
        default="large-qat",
        metadata={"help": "Weights & Biases project used when report_to includes wandb."},
    )
    resume_from_checkpoint_path: Optional[str] = field(
        default=None,
        metadata={"help": "Checkpoint directory passed to Trainer.train()."},
    )
    resume_streaming_state: bool = field(
        default=True,
        metadata={"help": "Restore the checkpoint's exact streaming-data cursor."},
    )
    auto_resume: bool = field(
        default=True,
        metadata={"help": "Resume the latest checkpoint in output_dir when available."},
    )
    save_final_model: bool = field(default=True)
    qat_algorithm: str = field(
        default="ste",
        metadata={"choices": ["ste", "bagrad"]},
    )
    bagrad_sigma_step_ratio: float = field(
        default=0.25,
        metadata={
            "help": (
                "Gaussian smoothing standard deviation in units of one "
                "quantization-level spacing."
            )
        },
    )
    bagrad_gaussian_truncation: float = field(
        default=6.0,
        metadata={
            "help": "Omit Gaussian boundary terms beyond this many standard deviations."
        },
    )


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
    if (
        training_args.do_train
        and data_args.train_jsonl is None
        and data_args.dataset_name is None
    ):
        raise ValueError("--train_jsonl or --dataset_name is required for training")

    validate_weight_quantizer(model_args.weight_quantizer, model_args.w_bits)
    if model_args.w_bits not in {0, 1, 2, 3, 4, 16}:
        raise ValueError("--w_bits must be 0, 1, 2, 3, 4, or 16")
    if training_args.qat_algorithm not in {"ste", "bagrad"}:
        raise ValueError(f"Unknown QAT algorithm: {training_args.qat_algorithm}")
    if training_args.qat_algorithm == "bagrad":
        if (
            not math.isfinite(training_args.bagrad_sigma_step_ratio)
            or training_args.bagrad_sigma_step_ratio <= 0
        ):
            raise ValueError("--bagrad_sigma_step_ratio must be finite and positive")
        if (
            not math.isfinite(training_args.bagrad_gaussian_truncation)
            or training_args.bagrad_gaussian_truncation <= 0
        ):
            raise ValueError("--bagrad_gaussian_truncation must be finite and positive")
    if not (model_args.a_bits in range(1, 9) or model_args.a_bits == 16):
        raise ValueError("--a_bits must be between 1 and 8, or 16 to disable it")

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
