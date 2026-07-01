import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

import config
from algorithms import make_qat_algorithm_controller
from analysis.bit_config import apply_layerwise_training_config
from config.base import configure_checkpointing, get_exp_name
from data.utils import configure_hf_cache, get_data_readers
import distributed
from models.utils import get_model
from optim.base import train
from optim.utils import (
    build_optimizer,
    build_scheduler,
    init_wandb_run,
    log_parameter_counts,
    resolve_auto_resume,
    resolve_parameter_groups,
)


def main(args):
    configure_hf_cache(args)
    distributed_backend = distributed.make_backend_from_args(args)
    args = distributed_backend.get_adjusted_args_for_process(args)
    args.world_size = distributed_backend.get_world_size()

    if args.full_eval_at is None:
        args.full_eval_at = []

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if "cuda" in args.device:
        torch.cuda.set_device(torch.device(args.device))

    exp_name = get_exp_name(args)
    exp_dir = Path(args.results_base_folder) / exp_name
    configure_checkpointing(args, exp_name)
    init_wandb_run(args, exp_name, is_master=distributed_backend.is_master_process())

    print(f"Starting Experiment: {exp_name}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"Checkpoint Directory: {args.checkpoint_dir}")
    print(f"Config:\n{vars(args)}\n")

    print(f"Loading dataset: '{args.dataset}'")
    datareaders = get_data_readers(args)

    model = get_model(args).to(args.device)
    apply_layerwise_training_config(model, args)
    if int(getattr(args, "layerwise_track_interval", 0) or 0) > 0:
        args.layerwise_track_dir = str(
            Path(args.results_base_folder) / exp_name / "layerwise_track"
        )
        print(
            "[layerwise-track] enabled: "
            f"interval={args.layerwise_track_interval} "
            f"batches={args.layerwise_track_batches} "
            f"out={args.layerwise_track_dir}"
        )
    print(f"\nModel:\n{model}")

    model = distributed_backend.transform_model(model)
    group_specs, optimized_params_cnt = resolve_parameter_groups(model, distributed_backend)
    log_parameter_counts(
        model,
        optimized_params_cnt,
        distributed_backend,
        wandb_enabled=args.wandb,
    )

    opt = build_optimizer(args, group_specs)
    print(f"\nOptimizer:\n{opt}")
    scheduler = build_scheduler(args, opt, group_specs)

    baseline_controller = make_qat_algorithm_controller(model, opt, args)
    resolve_auto_resume(args)

    if distributed_backend.is_master_process():
        exp_dir.mkdir(parents=True, exist_ok=True)
        Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)

    stats = train(
        model=model,
        opt=opt,
        datareaders=datareaders,
        scheduler=scheduler,
        exp_dir=exp_dir,
        distributed_backend=distributed_backend,
        cfg=args,
        baseline_controller=baseline_controller,
    )

    stats["args"] = vars(args)
    if distributed_backend.is_master_process():
        exp_dir.mkdir(parents=True, exist_ok=True)
        with open(exp_dir / "summary.json", "w") as fs:
            json.dump(stats, fs)
    distributed_backend.finalize()


def get_args():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument(
        "--config_format", default="base", choices=config.registered_formats()
    )
    args, rem_args = parser.parse_known_args()
    return config.parse_args_with_format(
        format=args.config_format, base_parser=parser, args=rem_args, namespace=args
    )


if __name__ == "__main__":
    main(get_args())
