"""Strictly isolated training entry for the exploratory grid-phase ablation.

The standard ``large_qat.train`` entry remains unchanged.  This module installs
an in-process replacement only after explicit environment acknowledgement,
then delegates the rest of data loading, Trainer construction, checkpointing,
and clip initialization to the standard implementation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from . import train as standard_train
from .models.counterfactual_grid_phase import (
    EXPERIMENT_KIND,
    grid_definition,
    validate_phase,
    zero_topology,
)
from .models.counterfactual_quantize_hf import (
    quantize_counterfactual_lm_projection_linears,
)


ACK_ENV = "COUNTERFACTUAL_EXPERIMENT_ACK"
ACK_VALUE = "I_UNDERSTAND_THIS_IS_NOT_THE_PRODUCTION_QUANTIZER"
PHASE_ENV = "COUNTERFACTUAL_GRID_PHASE"
MARKER_NAME = "COUNTERFACTUAL_GRID_PHASE_EXPERIMENT.json"
OUTPUT_MARKER = "counterfactual-grid-phase"


def _required_phase() -> float:
    if os.environ.get(ACK_ENV) != ACK_VALUE:
        raise RuntimeError(
            f"Refusing exploratory training: set {ACK_ENV}={ACK_VALUE} explicitly"
        )
    if PHASE_ENV not in os.environ:
        raise RuntimeError(f"{PHASE_ENV} must be explicitly set to -0.5 or +0.5")
    return validate_phase(float(os.environ[PHASE_ENV]))


def _marker_payload(model_args, training_args, phase: float) -> dict:
    definition = grid_definition(model_args.w_bits, model_args.weight_quantizer)
    return {
        "experiment_kind": EXPERIMENT_KIND,
        "exploratory_only": True,
        "must_not_be_used_as_production_quantizer": True,
        "counterfactual_grid_phase_qstep": phase,
        "counterfactual_zero_topology": zero_topology(definition, phase),
        "w_bits": int(model_args.w_bits),
        "source_weight_quantizer": str(model_args.weight_quantizer),
        "native_centers_over_alpha": definition.centers(0.0),
        "counterfactual_centers_over_alpha": definition.centers(phase),
        "native_clip_interval_over_alpha": (
            definition.native_clip_low,
            definition.native_clip_high,
        ),
        "output_dir": str(training_args.output_dir),
        "run_name": str(training_args.run_name),
        "finite_codebook_warning": (
            "A half-step shift preserves qstep and level count but shifts one-sided "
            "finite-grid endpoints. Run both mirror phases unless a phase is known "
            "to restore a symmetric codebook."
        ),
    }


def _find_marker(path: Path) -> Path | None:
    path = path.resolve()
    for directory in (path, *path.parents):
        candidate = directory / MARKER_NAME
        if candidate.is_file():
            return candidate
    return None


def _validate_marker(path: Path, model_args, phase: float) -> None:
    marker_path = _find_marker(path)
    if marker_path is None:
        raise ValueError(
            "Refusing to resume counterfactual training from an unmarked checkpoint: "
            f"{path}"
        )
    with marker_path.open(encoding="utf-8") as handle:
        marker = json.load(handle)
    expected = {
        "experiment_kind": EXPERIMENT_KIND,
        "counterfactual_grid_phase_qstep": phase,
        "w_bits": int(model_args.w_bits),
        "source_weight_quantizer": str(model_args.weight_quantizer),
    }
    mismatches = {
        key: (marker.get(key), value)
        for key, value in expected.items()
        if marker.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"Counterfactual resume marker mismatch in {marker_path}: {mismatches}"
        )


def _install_isolated_runtime(phase: float) -> None:
    original_parse = standard_train.parse_large_args
    original_configure = standard_train._configure_winq_config
    original_validate_resume = standard_train._validate_resume_weight_quantizer
    original_save_config = standard_train._save_run_config

    def parse_counterfactual_args():
        model_args, data_args, training_args = original_parse()
        output_dir = str(Path(training_args.output_dir))
        run_name = str(training_args.run_name)
        if OUTPUT_MARKER not in output_dir.lower():
            raise ValueError(
                f"Counterfactual output_dir must contain {OUTPUT_MARKER!r}: {output_dir}"
            )
        if OUTPUT_MARKER not in run_name.lower():
            raise ValueError(
                f"Counterfactual run_name must contain {OUTPUT_MARKER!r}: {run_name}"
            )
        if training_args.qat_baseline != "ste":
            raise ValueError("Counterfactual grid-phase training supports --qat_baseline ste only")
        if model_args.w_bits >= 16:
            raise ValueError("Counterfactual grid phase requires quantized weights")
        if training_args.track_qweight_jumps:
            raise ValueError(
                "The standard online jump tracker assumes the production grid. "
                "Keep --track_qweight_jumps False and use the isolated post-hoc analyzer."
            )
        existing_output = Path(training_args.output_dir)
        if existing_output.exists() and any(existing_output.glob("checkpoint-*")):
            _validate_marker(existing_output, model_args, phase)
        return model_args, data_args, training_args

    def configure_counterfactual(config, model_args, training_args):
        original_configure(config, model_args, training_args)
        config.counterfactual_grid_phase_experiment = True
        config.counterfactual_grid_phase = phase
        config.counterfactual_experiment_kind = EXPERIMENT_KIND

    def validate_counterfactual_resume(resume_from_checkpoint, model_args):
        original_validate_resume(resume_from_checkpoint, model_args)
        if resume_from_checkpoint is not None:
            _validate_marker(Path(resume_from_checkpoint), model_args, phase)

    def save_counterfactual_config(model_args, data_args, training_args):
        original_save_config(model_args, data_args, training_args)
        payload = _marker_payload(model_args, training_args, phase)
        output_dir = Path(training_args.output_dir)
        with (output_dir / MARKER_NAME).open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        run_config_path = output_dir / "large_run_config.json"
        with run_config_path.open(encoding="utf-8") as handle:
            run_config = json.load(handle)
        run_config["counterfactual_experiment"] = payload
        with run_config_path.open("w", encoding="utf-8") as handle:
            json.dump(run_config, handle, indent=2, default=str)

    standard_train.parse_large_args = parse_counterfactual_args
    standard_train._configure_winq_config = configure_counterfactual
    standard_train._validate_resume_weight_quantizer = validate_counterfactual_resume
    standard_train._save_run_config = save_counterfactual_config
    standard_train.quantize_lm_projection_linears = (
        quantize_counterfactual_lm_projection_linears
    )


def main() -> None:
    phase = _required_phase()
    _install_isolated_runtime(phase)
    standard_train.main()
