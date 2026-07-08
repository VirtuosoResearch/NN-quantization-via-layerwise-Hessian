import argparse
import json
from pathlib import Path
import random
import os
import schedulefree

import numpy as np
import torch
import wandb

import config
from analysis.layerwise_bit_config import apply_layerwise_bit_config, load_bit_config
from data.utils import DataReader, get_dataset
import distributed
from models.utils import get_model
from optim.base import train
from algorithms import make_qat_algorithm_controller
from optim.utils import cos_inf_schedule, wsd_schedule


def main(args):
    configure_hf_cache(args)
    distributed_backend = distributed.make_backend_from_args(args)
    args = distributed_backend.get_adjusted_args_for_process(args)
    args.world_size = distributed_backend.get_world_size()

    if args.full_eval_at is None:
        args.full_eval_at = []

    # NOTE args.seed is offset per worker in get_adjusted_args_for_process
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if "cuda" in args.device:
        torch.cuda.set_device(torch.device(args.device))
    # torch.use_deterministic_algorithms(True)  # CUBLAS_WORKSPACE_CONFIG=:4096:8

    exp_name = get_exp_name(args, distributed_backend)
    exp_dir = Path(args.results_base_folder) / exp_name
    configure_checkpointing(args, exp_name)
    if distributed_backend.is_master_process() and args.wandb:
        wandb.init(
            project=args.wandb_project,
            name=exp_name,
            config=vars(args),
        )
        wandb.define_metric("iter")
        wandb.define_metric("train/*", step_metric="iter")
        wandb.define_metric("val/*", step_metric="iter")
        wandb.define_metric("final-val/*", step_metric="iter")
        wandb.define_metric("measurements/*", step_metric="iter")
        wandb.define_metric("winq/*", step_metric="iter")
        wandb.define_metric("lr", step_metric="iter")
        wandb.define_metric("iter_dt", step_metric="iter")

    print(f"Starting Experiment: {exp_name}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"Checkpoint Directory: {args.checkpoint_dir}")
    print(f"Config:\n{vars(args)}\n")

    print(f"Loading dataset: '{args.dataset}'")
    datareaders = get_data_readers(args)

    model = get_model(args).to(args.device)
    apply_layerwise_training_config(model, args)
    # TODO: take care of initializing the model if args.use_pretrained != 'none'
    print(f"\nModel:\n{model}")

    model = distributed_backend.transform_model(model)
    group_specs = distributed_backend.get_raw_model(model).get_parameter_group_specs()
    param_name_mapping = {p_name: p for p_name, p in model.named_parameters()}
    optimized_params_cnt = 0
    for g in group_specs:
        params = []
        for p_name in g["params"]:
            translated_p_names = (
                distributed_backend.translate_model_parameter_name_for_node(p_name)
            )
            params += [param_name_mapping[p_name] for p_name in translated_p_names]
        g["params"] = params
        optimized_params_cnt += sum([p.numel() for p in g["params"]])
    params_cnt = distributed_backend.get_raw_model(model).get_num_params()
    nonemb_param_cnt = (
        params_cnt
        - distributed_backend.get_raw_model(model).lm_head.weight.numel()
        - distributed_backend.get_raw_model(model).transformer.wte.weight.numel()
    )
    print("number of parameters: %.2fM" % (params_cnt / 1e6,))
    print("number of optimized parameters: %.2fM" % (optimized_params_cnt / 1e6,))
    print("number of non-embedding parameters: %.2fM" % (nonemb_param_cnt / 1e6,))
    if args.wandb and distributed_backend.is_master_process():
        wandb.log(
            {
                "parameters": params_cnt,
                "optimized_parameters": optimized_params_cnt,
                "non_embedding_parameters": nonemb_param_cnt,
            }
        )

    if args.opt == "adamw":
        opt = torch.optim.AdamW(
            group_specs,
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
        )
    elif args.opt == "SFAdamW":
        opt = schedulefree.AdamWScheduleFree(
            group_specs,
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
        )

    else:
        opt = torch.optim.SGD(
            group_specs, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
        )
    print(f"\nOptimizer:\n{opt}")

    if args.scheduler != "none":
        assert args.warmup_steps < args.iterations, "Warmup steps must be < iterations."
        if args.scheduler in ["cos", "linear"]:
            # initial lr is args.lr / div_factor
            # final lr is initial_lr/final_div_factor = args.lr / div_factor / final_div_factor
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer=opt,
                max_lr=[group.get("lr", args.lr) for group in group_specs],
                total_steps=args.iterations,
                pct_start=args.warmup_steps / args.iterations,
                anneal_strategy=args.scheduler,
                cycle_momentum=False,
                div_factor=1e2,
                final_div_factor=0.1,
            )
        elif args.scheduler == "cos_inf":
            lambda_schedule = cos_inf_schedule(
                n_iterations=args.iterations,
                n_warmup=args.warmup_steps,
                n_inf=args.cos_inf_steps,
                div_factor=1e2,
                final_div_factor=0.1,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
        elif args.scheduler == "wsd":
            lambda_schedule = wsd_schedule(
                n_iterations=args.iterations,
                n_warmup=args.warmup_steps,
                fract_decay=args.wsd_fract_decay,
                init_div_factor=1e2,
                final_lr_factor=args.wsd_final_lr_scale,  # should be 0 here
                decay_type=args.decay_type,
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
        else:
            raise NotImplementedError(f"Unknown scheduler type: {args.scheduler}.")
    else:
        scheduler = None

    baseline_controller = make_qat_algorithm_controller(model, opt, args)

    latest_ckpt_dir = Path(args.checkpoint_dir) / "latest"
    if args.resume_from is None and (latest_ckpt_dir / "main.pt").exists():
        if not str_to_bool(args.auto_resume):
            raise ValueError(
                f"The checkpoint dir {latest_ckpt_dir} already exists. "
                + "To resume training, set auto_resume=True. "
                + "Otherwise, specify a different experiment name. "
            )
        else:
            # Auto resume overwrites resume_from
            args.resume_from = str(latest_ckpt_dir)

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


def configure_checkpointing(args, exp_name):
    repo_root = Path(__file__).resolve().parents[1]
    default_ckpt_dir = repo_root / "results" / "ckpts" / exp_name
    args.checkpoint_dir = str(Path(getattr(args, "checkpoint_dir", default_ckpt_dir)))

    if args.latest_ckpt_interval <= 0:
        args.latest_ckpt_interval = max(
            1, args.log_interval or args.eval_interval or 100
        )


def apply_layerwise_training_config(model, args):
    if args.layerwise_bit_config is None and args.layerwise_qat_order is None:
        args.layerwise_bit_summary = None
        args.layerwise_qat_order_modules = None
        return

    args.layerwise_bit_summary = apply_layerwise_bit_config(
        model,
        args.layerwise_bit_config,
        strict=args.layerwise_bit_config_strict,
    )
    args.layerwise_qat_order_modules = load_layerwise_qat_order(args)
    if args.layerwise_qat_order_modules:
        print(
            "[layerwise] loaded QAT order for "
            f"{len(args.layerwise_qat_order_modules)} modules"
        )


def load_layerwise_qat_order(args):
    order_path = args.layerwise_qat_order or args.layerwise_bit_config
    if not order_path:
        return None

    payload = load_bit_config(order_path)
    order = payload.get("qat_order")
    if order is None and "modules" in payload:
        modules = payload["modules"]
        if modules and all("qat_order_rank" in item for item in modules):
            order = [
                item["name"]
                for item in sorted(modules, key=lambda item: int(item["qat_order_rank"]))
            ]
    if order is None:
        return None
    return [str(name) for name in order]


def str_to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.lower() not in {"0", "false", "no", "off"}
    return bool(value)


def get_exp_name(args, distributed_backend):
    """Returns the name of the experiment, used for saving models and wandb."""
    nso_suffix = _get_nso_suffix(args)
    if args.experiment_name is not None:
        return f"{args.qat_baseline}_{args.experiment_name}{nso_suffix}"

    model_size = _get_model_size_name(args)
    quant_suffix = _get_quantization_name(args)

    exp_name = (
        f"{args.dataset}_{args.qat_baseline}_{model_size}_{quant_suffix}"
        f"_{args.model}{nso_suffix}"
    )
    if args.wandb_run_prefix != "none":
        exp_name = args.wandb_run_prefix + "_" + exp_name
    return exp_name


def _uses_winq_noise(args):
    return (
        args.qat_baseline == "winq"
        and args.winq_noise_sigma != 0.0
        and args.winq_noise_location != "none"
    )


def _get_nso_suffix(args):
    if not _uses_winq_noise(args):
        return ""
    sigma = f"{args.winq_noise_sigma:g}".replace(".", "p").replace("-", "m")
    return f"_nso{sigma}"


def _get_model_size_name(args):
    if args.model_size is not None:
        return args.model_size
    return f"custom_nlayers{args.n_layer}_nembd{args.n_embd}_nhead{args.n_head}"


def _get_quantization_name(args):
    w_bits = 16 if args.w_quant == "NoQuantizer" else args.w_bits
    a_bits = 16 if args.a_quant == "NoQuantizer" else args.a_bits
    return f"W{w_bits}A{a_bits}"


def get_data_readers(args, verbose=True):
    data_srcs = get_dataset(args)
    train_reader = DataReader(
        data_src=data_srcs["train"],
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.data_seed,
        with_replacement=False,
        auto_shard=True,
        keep_in_ram=args.data_in_ram,
    )
    val_reader = DataReader(
        data_src=data_srcs["val"],
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        seed=args.data_seed,
        with_replacement=False,
        auto_shard=False,  # NOTE Identical Per Rank
        keep_in_ram=args.data_in_ram,
    )

    if verbose:
        print(f"Num training tokens: {train_reader.num_tokens}")
        print(f"Num validation tokens: {val_reader.num_tokens}")

    return {
        "train": train_reader,
        "val": val_reader,
    }


def configure_hf_cache(args):
    cache_dir = Path(args.hf_cache_dir).expanduser().resolve()
    datasets_cache = cache_dir / "datasets"
    cache_dir.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_DATASETS_CACHE"] = str(datasets_cache)
    print(f"Hugging Face cache: {cache_dir}")


if __name__ == "__main__":
    args = get_args()
    main(args)
