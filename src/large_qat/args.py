from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import transformers

from .presets import (
    FINEWEB_EDU_DATASET,
    LARGE_MODEL_PRESETS,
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
    auto_resume: bool = field(
        default=True,
        metadata={
            "help": (
                "When training and resume_from_checkpoint_path is omitted, resume "
                "from the latest checkpoint under output_dir if one exists."
            )
        },
    )

    # Use the same baseline surface as the small-model path.
    qat_baseline: str = field(
        default="winq",
        metadata={"choices": ["ste", "quest", "cage", "winq"]},
    )
    cage_lambda: float = field(default=0.1)
    cage_silence_ratio: float = field(default=0.9)
    cage_schedule: str = field(
        default="linear_ramp",
        metadata={"choices": ["linear_ramp", "constant"]},
    )
    winq_reinit_steps: int = field(default=200)
    winq_reinit_alpha: float = field(default=0.2)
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
    if model_args.input_model_name_or_path is None:
        raise ValueError("--input_model_name_or_path or --model_preset is required")
    if data_args.train_jsonl is None and data_args.dataset_name is None and training_args.do_train:
        raise ValueError(
            "--train_jsonl or --dataset_name is required when --do_train is enabled"
        )
    if training_args.qat_baseline not in {"ste", "quest", "cage", "winq"}:
        raise ValueError(f"Unknown QAT baseline: {training_args.qat_baseline}")
    if training_args.cage_schedule not in {"linear_ramp", "constant"}:
        raise ValueError(f"Unknown CAGE schedule: {training_args.cage_schedule}")
    if training_args.winq_noise_location not in {"none", "pre", "post", "both"}:
        raise ValueError(f"Unknown WinQ noise location: {training_args.winq_noise_location}")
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
