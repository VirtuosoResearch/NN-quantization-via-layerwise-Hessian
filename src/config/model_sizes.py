from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSizePreset:
    n_layer: int
    n_embd: int
    n_head: int


# Structural presets from CAGE's train.sh. Training schedule and token-budget
# presets stay separate from model construction in this entrypoint.
MODEL_SIZE_PRESETS = {
    "30M": ModelSizePreset(n_layer=6, n_embd=640, n_head=5),
    "50M": ModelSizePreset(n_layer=7, n_embd=768, n_head=6),
    "100M": ModelSizePreset(n_layer=8, n_embd=1024, n_head=8),
    "200M": ModelSizePreset(n_layer=10, n_embd=1280, n_head=10),
    "430M": ModelSizePreset(n_layer=13, n_embd=1664, n_head=13),
    "800M": ModelSizePreset(n_layer=16, n_embd=2048, n_head=16),
    "1700M": ModelSizePreset(n_layer=20, n_embd=2688, n_head=21),
    "3200M": ModelSizePreset(n_layer=28, n_embd=3072, n_head=24),
}


def apply_model_size_preset(args):
    if args.model_size is None:
        return args

    preset = MODEL_SIZE_PRESETS[args.model_size]
    args.n_layer = preset.n_layer
    args.n_embd = preset.n_embd
    args.n_head = preset.n_head
    return args
