from __future__ import annotations

from typing import Dict, Optional

from transformers import TrainerCallback

from algorithms import QATAlgorithmController, make_qat_algorithm_controller


class SharedQATAlgorithmCallback(TrainerCallback):
    """Run shared post-step QAT algorithms from a Hugging Face Trainer."""

    def __init__(self, training_args):
        self.training_args = training_args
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

    def on_step_end(self, args, state, control, **kwargs):
        if self.controller is not None:
            self.latest_stats = self.controller.step()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            logs.update(self.latest_stats)
