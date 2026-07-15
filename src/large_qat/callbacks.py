from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import torch
from transformers import TrainerCallback

from algorithms import QATAlgorithmController, make_qat_algorithm_controller

from .jump_tracking import QWeightJumpTracker


CPJS_STATE_NAME = "cpjs_state.pt"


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
        if self.interpolate_on_train_begin:
            if self.controller.winq is None:
                raise RuntimeError(
                    "Startup interpolation was requested without a WinQ controller"
                )
            self.latest_stats = self.controller.winq.interpolate()
            if state.is_world_process_zero:
                print(
                    "Applied WinQ startup interpolation to "
                    f"{int(self.latest_stats['winq/reinitialized_linears'])} linears "
                    f"at global step {state.global_step}."
                )

    def on_step_end(self, args, state, control, **kwargs):
        if self.controller is not None:
            self.latest_stats = self.controller.step()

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
        )
        if state.global_step >= self.training_args.qweight_jump_start_step:
            self.tracker.capture(state.global_step)
        print(
            "Adjacent-step Q(W) jump tracking enabled: "
            f"start={self.training_args.qweight_jump_start_step}, "
            f"interval={self.training_args.qweight_jump_interval}, "
            f"samples_per_layer={self.training_args.qweight_jump_samples_per_layer}, "
            f"output={output_file}"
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
