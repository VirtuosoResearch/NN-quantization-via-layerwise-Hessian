from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import TrainerCallback

from algorithms import QATAlgorithmController, make_qat_algorithm_controller

from .boundary_update_distribution import BoundaryUpdateDistributionTracker
from .jump_tracking import QWeightJumpTracker


CPJS_STATE_NAME = "cpjs_state.pt"
JACQUANT_STATE_NAME = "jacquant_state.pt"
QTRUST_STATE_NAME = "qtrust_state.pt"
WINQ_REINIT_RECORD_NAME = "winq_reinitialization.json"


class SharedQATAlgorithmCallback(TrainerCallback):
    """Run shared post-step QAT algorithms from a Hugging Face Trainer."""

    def __init__(
        self,
        training_args,
        interpolate_on_train_begin: bool = False,
        resume_from_checkpoint: Optional[str] = None,
    ):
        self.training_args = training_args
        self.interpolate_on_train_begin = interpolate_on_train_begin
        self.resume_from_checkpoint = resume_from_checkpoint
        self.controller: Optional[QATAlgorithmController] = None
        self.latest_stats: Dict[str, float] = {}
        self.qtrust_start_global_step: Optional[int] = None
        self.winq_reinit_start_step: Optional[int] = None
        self.winq_reinit_checkpoint_steps = set()
        self._winq_reinit_record: Optional[Dict[str, object]] = None

    @property
    def winq_reinit_record_path(self) -> Path:
        return Path(self.training_args.output_dir) / WINQ_REINIT_RECORD_NAME

    def _write_winq_reinit_record(self) -> None:
        if self._winq_reinit_record is None:
            return
        destination = self.winq_reinit_record_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.tmp-{os.getpid()}")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(self._winq_reinit_record, handle, indent=2)
        os.replace(temporary, destination)

    def _restore_winq_reinit_record(self) -> None:
        path = self.winq_reinit_record_path
        if not path.is_file():
            return
        with path.open(encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("version") != 1:
            raise ValueError(
                f"Unsupported WinQ reinitialization record version in {path}: "
                f"{record.get('version')}"
            )
        self._winq_reinit_record = record
        self.winq_reinit_start_step = int(record["startup_global_step"])
        self.winq_reinit_checkpoint_steps = {
            int(step) for step in record["fine_grained_checkpoint_steps"]
        }

    def record_saved_winq_checkpoint(self, step: int) -> None:
        if (
            self._winq_reinit_record is None
            or step not in self.winq_reinit_checkpoint_steps
        ):
            return
        saved_steps = {
            int(saved_step)
            for saved_step in self._winq_reinit_record.get(
                "saved_fine_grained_checkpoint_steps", []
            )
        }
        saved_steps.add(int(step))
        self._winq_reinit_record["saved_fine_grained_checkpoint_steps"] = sorted(
            saved_steps
        )
        self._write_winq_reinit_record()

    def on_train_begin(self, args, state, control, **kwargs):
        model = kwargs["model"]
        optimizer = kwargs["optimizer"]
        self.controller = make_qat_algorithm_controller(
            model,
            optimizer,
            self.training_args,
            total_steps=max(1, state.max_steps),
            configure_small_noise=False,
        )
        self.controller.load_state_dict(
            {
                "cage": {"step_count": state.global_step},
                "winq": {"step_count": state.global_step},
            }
        )
        if self.controller.cpjs is not None and self.resume_from_checkpoint is not None:
            cpjs_state_path = Path(self.resume_from_checkpoint) / CPJS_STATE_NAME
            if cpjs_state_path.is_file():
                self.controller.cpjs.load_state_dict(
                    torch.load(
                        cpjs_state_path,
                        map_location="cpu",
                        weights_only=False,
                    )
                )
                if state.is_world_process_zero:
                    print(f"Loaded CPJS secant state from {cpjs_state_path}.")
            elif state.is_world_process_zero:
                print(
                    f"CPJS secant state not found in {self.resume_from_checkpoint}; "
                    "the first resumed step will use B=1."
                )
        if (
            self.controller.jacquant is not None
            and self.resume_from_checkpoint is not None
        ):
            jacquant_state_path = (
                Path(self.resume_from_checkpoint) / JACQUANT_STATE_NAME
            )
            if jacquant_state_path.is_file():
                self.controller.jacquant.load_state_dict(
                    torch.load(
                        jacquant_state_path,
                        map_location="cpu",
                        weights_only=False,
                    )
                )
                if state.is_world_process_zero:
                    print(
                        "Loaded JacQuant surrogate-Jacobian state from "
                        f"{jacquant_state_path}."
                    )
            elif state.is_world_process_zero:
                print(
                    f"JacQuant state not found in {self.resume_from_checkpoint}; "
                    "starting with unit group gains."
                )
        if self.controller.qtrust is not None and self.resume_from_checkpoint is not None:
            qtrust_state_path = Path(self.resume_from_checkpoint) / QTRUST_STATE_NAME
            if qtrust_state_path.is_file():
                self.controller.qtrust.load_state_dict(
                    torch.load(
                        qtrust_state_path,
                        map_location="cpu",
                        weights_only=False,
                    )
                )
                if state.is_world_process_zero:
                    print(
                        "Loaded quantized-weight trust-region state from "
                        f"{qtrust_state_path}."
                    )
            elif state.is_world_process_zero:
                print(
                    "Quantized-weight trust-region state not found in "
                    f"{self.resume_from_checkpoint}; starting an unmodified "
                    f"{self.training_args.qtrust_calibration_steps}-step "
                    "calibration window."
                )
        if self.controller.qtrust is not None:
            # For a new STE -> qtrust branch, observed_steps is zero and this is
            # exactly the source checkpoint step.  When resuming a qtrust
            # checkpoint, subtracting the restored observed-step count recovers
            # the original branch point, so the stopping point does not drift
            # across repeated Slurm submissions.
            self.qtrust_start_global_step = (
                int(state.global_step) - self.controller.qtrust.observed_steps
            )
            if state.is_world_process_zero:
                stop_after = int(self.training_args.qtrust_stop_after_steps)
                stop_at = (
                    self.qtrust_start_global_step + stop_after
                    if stop_after > 0
                    else None
                )
                print(
                    "QTrust branch starts at global step "
                    f"{self.qtrust_start_global_step}; "
                    f"configured stop step: {stop_at}."
                )
        if self.interpolate_on_train_begin:
            if self.controller.winq is None:
                raise RuntimeError(
                    "Startup interpolation was requested without a WinQ controller"
                )
            self.latest_stats = self.controller.winq.interpolate()
            checkpoint_count = int(
                self.training_args.winq_reinit_checkpoint_count
            )
            self.winq_reinit_start_step = int(state.global_step)
            self.winq_reinit_checkpoint_steps = set(
                range(
                    self.winq_reinit_start_step + 1,
                    self.winq_reinit_start_step + checkpoint_count + 1,
                )
            )
            self._winq_reinit_record = {
                "version": 1,
                "source_checkpoint": str(Path(self.resume_from_checkpoint).resolve()),
                "startup_global_step": self.winq_reinit_start_step,
                "interpolation_alpha": float(self.training_args.winq_reinit_alpha),
                "fine_grained_checkpoint_count": checkpoint_count,
                "fine_grained_checkpoint_steps": sorted(
                    self.winq_reinit_checkpoint_steps
                ),
                "saved_fine_grained_checkpoint_steps": [],
                "regular_save_steps": float(self.training_args.save_steps),
            }
            if state.is_world_process_zero:
                self._write_winq_reinit_record()
            if state.is_world_process_zero:
                print(
                    "Applied WinQ startup interpolation to "
                    f"{int(self.latest_stats['winq/reinitialized_linears'])} linears "
                    f"at global step {state.global_step}."
                )
                if checkpoint_count:
                    print(
                        "WinQ reinitialization checkpoint capture enabled for "
                        f"steps {self.winq_reinit_start_step + 1} through "
                        f"{self.winq_reinit_start_step + checkpoint_count}; "
                        "these checkpoints are exempt from save_total_limit."
                    )
        elif self.training_args.qat_baseline == "winq":
            self._restore_winq_reinit_record()
            if state.is_world_process_zero and self._winq_reinit_record is not None:
                remaining = sorted(
                    step
                    for step in self.winq_reinit_checkpoint_steps
                    if step > state.global_step
                )
                print(
                    "Restored WinQ reinitialization checkpoint record from "
                    f"{self.winq_reinit_record_path}; "
                    f"remaining consecutive steps: {remaining}."
                )

    def on_step_end(self, args, state, control, **kwargs):
        if self.controller is not None:
            self.latest_stats = self.controller.step()
        if (
            self.controller is not None
            and self.controller.qtrust is not None
            and self.qtrust_start_global_step is not None
            and self.training_args.qtrust_stop_after_steps > 0
            and state.global_step
            >= self.qtrust_start_global_step
            + self.training_args.qtrust_stop_after_steps
        ):
            control.should_training_stop = True
            control.should_save = True
        if (
            args.save_strategy != "no"
            and state.global_step in self.winq_reinit_checkpoint_steps
        ):
            control.should_save = True
        return control

    def before_gradient_clipping(self) -> None:
        if self.controller is not None:
            self.controller.before_gradient_clipping()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs.update(self.latest_stats)


class QWeightJumpCallback(TrainerCallback):
    """Log adjacent-optimizer-step W and Q(W) jump statistics on rank zero."""

    def __init__(self, training_args):
        self.training_args = training_args
        self.tracker: Optional[QWeightJumpTracker] = None
        self.latest_stats: Dict[str, float] = {}

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        output_file = self.training_args.qweight_jump_output_file
        if output_file is None:
            output_file = str(
                Path(self.training_args.output_dir) / "qweight_jump_metrics.jsonl"
            )
        self.tracker = QWeightJumpTracker(
            kwargs["model"],
            samples_per_layer=int(self.training_args.qweight_jump_samples_per_layer),
            include_regex=self.training_args.qweight_jump_include_regex,
            log_by_layer=bool(self.training_args.qweight_jump_log_by_layer),
            output_file=output_file,
            oscillation_ema_decay=float(
                self.training_args.qweight_jump_oscillation_ema_decay
            ),
            oscillation_threshold=float(
                self.training_args.qweight_jump_oscillation_threshold
            ),
        )
        if state.global_step >= self.training_args.qweight_jump_start_step:
            self.tracker.capture(state.global_step)
        print(
            "Adjacent-step Q(W) jump tracking enabled: "
            f"start={self.training_args.qweight_jump_start_step}, "
            f"interval={self.training_args.qweight_jump_interval}, "
            f"samples_per_layer={self.training_args.qweight_jump_samples_per_layer}, "
            f"oscillation_ema_decay="
            f"{self.training_args.qweight_jump_oscillation_ema_decay}, "
            f"oscillation_threshold="
            f"{self.training_args.qweight_jump_oscillation_threshold}, "
            f"output={output_file}"
        )
        if int(self.training_args.qweight_jump_interval) != 1:
            print(
                "WARNING: qweight_jump_interval != 1; reversal metrics describe "
                "retained snapshots, not every optimizer step."
            )

    def on_step_end(self, args, state, control, **kwargs):
        start = int(self.training_args.qweight_jump_start_step)
        if self.tracker is None or state.global_step < start:
            return
        if not (state.global_step - start) % int(
            self.training_args.qweight_jump_interval
        ):
            self.latest_stats = self.tracker.capture(state.global_step)
        stop_after = int(self.training_args.qweight_jump_stop_after_steps)
        if stop_after > 0 and state.global_step >= start + stop_after:
            control.should_training_stop = True

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self.latest_stats:
            logs.update(self.latest_stats)


class BoundaryUpdateDistributionCallback(TrainerCallback):
    """Measure real latent updates conditional on pre-update boundary distance."""

    def __init__(self, training_args):
        self.training_args = training_args
        self.tracker: Optional[BoundaryUpdateDistributionTracker] = None
        self.latest_stats: Dict[str, float] = {}

    def on_train_begin(self, args, state, control, **kwargs):
        if not state.is_world_process_zero:
            return
        output_file = self.training_args.boundary_update_output_file
        if output_file is None:
            output_file = str(
                Path(self.training_args.output_dir)
                / "boundary_update_distribution.jsonl"
            )
        self.tracker = BoundaryUpdateDistributionTracker(
            kwargs["model"],
            samples_per_layer=int(
                self.training_args.boundary_update_samples_per_layer
            ),
            include_regex=self.training_args.boundary_update_include_regex,
            log_by_layer=bool(
                self.training_args.boundary_update_log_by_layer
            ),
            output_file=output_file,
            distance_edges=self.training_args.boundary_update_distance_edges,
        )
        start = int(self.training_args.boundary_update_start_step)
        if state.global_step >= start:
            self.tracker.capture(state.global_step)
        print(
            "Boundary-conditioned latent-update tracking enabled: "
            f"start={start}, "
            f"interval={self.training_args.boundary_update_interval}, "
            f"samples_per_layer="
            f"{self.training_args.boundary_update_samples_per_layer}, "
            f"distance_edges="
            f"{self.training_args.boundary_update_distance_edges}, "
            f"output={output_file}"
        )

    def on_step_end(self, args, state, control, **kwargs):
        start = int(self.training_args.boundary_update_start_step)
        if self.tracker is None or state.global_step < start:
            return control
        interval = int(self.training_args.boundary_update_interval)
        if not (state.global_step - start) % interval:
            self.latest_stats = self.tracker.capture(state.global_step)
        stop_after = int(self.training_args.boundary_update_stop_after_steps)
        if stop_after > 0 and state.global_step >= start + stop_after:
            control.should_training_stop = True
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self.latest_stats:
            logs.update(self.latest_stats)
