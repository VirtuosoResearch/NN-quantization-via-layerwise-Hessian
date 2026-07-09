from pathlib import Path
import random
import os
import numpy as np
import torch
import torch.nn.functional as F
from contextlib import nullcontext
import torch.distributed as dist
import math
import wandb

from config.base import str_to_bool
from tqdm.auto import trange


def get_batch(datareader, device="cpu"):
    x, y = datareader.sample_batch()
    if "cuda" in torch.device(device).type:
        # pin arrays x,y, which allows us to move them to GPU asynchronously (non_blocking=True)
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


def build_optimizer(args, group_specs):
    if args.opt == "adamw":
        return torch.optim.AdamW(
            group_specs,
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
        )
    if args.opt == "SFAdamW":
        import schedulefree

        return schedulefree.AdamWScheduleFree(
            group_specs,
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            weight_decay=args.weight_decay,
            warmup_steps=args.warmup_steps,
        )
    return torch.optim.SGD(
        group_specs, lr=args.lr, momentum=0.9, weight_decay=args.weight_decay
    )


def build_scheduler(args, opt, group_specs):
    if args.scheduler == "none":
        return None
    # Eval-only runs (--iterations 0) and other no-train configs skip scheduling.
    if args.iterations <= 0 or args.warmup_steps >= args.iterations:
        return None

    if args.scheduler in ["cos", "linear"]:
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer=opt,
            max_lr=[group.get("lr", args.lr) for group in group_specs],
            total_steps=args.iterations,
            pct_start=args.warmup_steps / args.iterations,
            anneal_strategy=args.scheduler,
            cycle_momentum=False,
            div_factor=1e2,
            final_div_factor=0.1,
        )
    if args.scheduler == "cos_inf":
        lambda_schedule = cos_inf_schedule(
            n_iterations=args.iterations,
            n_warmup=args.warmup_steps,
            n_inf=args.cos_inf_steps,
            div_factor=1e2,
            final_div_factor=0.1,
        )
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
    if args.scheduler == "wsd":
        lambda_schedule = wsd_schedule(
            n_iterations=args.iterations,
            n_warmup=args.warmup_steps,
            fract_decay=args.wsd_fract_decay,
            init_div_factor=1e2,
            final_lr_factor=args.wsd_final_lr_scale,
            decay_type=args.decay_type,
        )
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda_schedule)
    raise NotImplementedError(f"Unknown scheduler type: {args.scheduler}.")


def resolve_parameter_groups(model, distributed_backend):
    group_specs = distributed_backend.get_raw_model(model).get_parameter_group_specs()
    param_name_mapping = {p_name: p for p_name, p in model.named_parameters()}
    optimized_params_cnt = 0
    for group in group_specs:
        params = []
        for p_name in group["params"]:
            translated_p_names = distributed_backend.translate_model_parameter_name_for_node(
                p_name
            )
            params += [param_name_mapping[p_name] for p_name in translated_p_names]
        group["params"] = params
        optimized_params_cnt += sum(p.numel() for p in group["params"])
    return group_specs, optimized_params_cnt


def log_parameter_counts(
    model,
    optimized_params_cnt,
    distributed_backend,
    *,
    wandb_enabled: bool,
) -> None:
    raw_model = distributed_backend.get_raw_model(model)
    params_cnt = raw_model.get_num_params()
    nonemb_param_cnt = (
        params_cnt
        - raw_model.lm_head.weight.numel()
        - raw_model.transformer.wte.weight.numel()
    )
    print("number of parameters: %.2fM" % (params_cnt / 1e6,))
    print("number of optimized parameters: %.2fM" % (optimized_params_cnt / 1e6,))
    print("number of non-embedding parameters: %.2fM" % (nonemb_param_cnt / 1e6,))
    if wandb_enabled and distributed_backend.is_master_process():
        wandb.log(
            {
                "parameters": params_cnt,
                "optimized_parameters": optimized_params_cnt,
                "non_embedding_parameters": nonemb_param_cnt,
            }
        )


def resolve_auto_resume(args) -> None:
    latest_ckpt_dir = Path(args.checkpoint_dir) / "latest"
    if args.resume_from is not None or not (latest_ckpt_dir / "main.pt").exists():
        return
    if not str_to_bool(args.auto_resume):
        raise ValueError(
            f"The checkpoint dir {latest_ckpt_dir} already exists. "
            "To resume training, set auto_resume=True. "
            "Otherwise, specify a different experiment name. "
        )
    args.resume_from = str(latest_ckpt_dir)


def init_wandb_run(args, exp_name: str, *, is_master: bool) -> None:
    if not (is_master and args.wandb):
        return
    wandb.init(project=args.wandb_project, name=exp_name, config=vars(args))
    wandb.define_metric("iter")
    wandb.define_metric("train/*", step_metric="iter")
    wandb.define_metric("val/*", step_metric="iter")
    wandb.define_metric("final-val/*", step_metric="iter")
    wandb.define_metric("final-train/*", step_metric="iter")
    wandb.define_metric("final-regularization/*", step_metric="iter")
    wandb.define_metric("regularization/*", step_metric="iter")
    wandb.define_metric("measurements/*", step_metric="iter")
    wandb.define_metric("winq/*", step_metric="iter")
    wandb.define_metric("lr", step_metric="iter")
    wandb.define_metric("iter_dt", step_metric="iter")


def cos_inf_schedule(n_iterations, n_warmup, div_factor, final_div_factor, n_inf):
    """Cosine annealing with warmup and _constant_ final_lr after cycle ended.
    Args:
        n_iterations: total number of iterations
        n_warmup: number of warmup iterations
        div_factor: initial division factor for warmup
        final_div_factor: final division factor for final lr
        n_inf: number of iterations for the final lr (constant lr after cycle ended)
    Returns:
        schedule: a function that takes the current iteration and
        returns the multiplicative factor for the learning rate
    """
    max_lr = 1.0
    base_lr = max_lr / div_factor
    final_lr = base_lr / final_div_factor

    n_anneal_steps = n_iterations - n_inf

    def schedule(step):
        if step < n_warmup:
            return (step / n_warmup) + (1 - step / n_warmup) / div_factor
        elif step < n_anneal_steps:
            t = (step - n_warmup) / (n_anneal_steps - n_warmup)
            lr = final_lr + 0.5 * (max_lr - final_lr) * (1 + np.cos(np.pi * t))
            return lr
        else:
            return final_lr

    return schedule


def wsd_schedule(
    n_iterations,
    final_lr_factor=0.0,
    n_warmup=1000,
    init_div_factor=100,
    fract_decay=0.1,
    decay_type="linear",
):
    """Warmup, hold, and decay schedule.
    Args:
        n_iterations: total number of iterations
        final_lr_factor: factor by which to reduce max_lr at the end
        warmup_fract: fraction of iterations used for warmup
        init_div_factor: initial division factor for warmup
        fract_decay: fraction of iterations used for decay
    Returns:
        schedule: a function that takes the current iteration and
        returns the multiplicative factor for the learning rate
    """
    n_anneal_steps = int(fract_decay * n_iterations)
    n_hold = n_iterations - n_anneal_steps

    def schedule(step):
        if step < n_warmup:
            return (step / n_warmup) + (1 - step / n_warmup) / init_div_factor
        elif step < n_hold:
            return 1.0
        elif step < n_iterations:
            if decay_type == "linear":
                return final_lr_factor + (1 - final_lr_factor) * (
                    1 - (step - n_hold) / n_anneal_steps
                )
            elif decay_type == "exp":
                return final_lr_factor ** ((step - n_hold) / n_anneal_steps)
            elif decay_type == "cosine":
                return (
                    final_lr_factor
                    + (1 - final_lr_factor)
                    * (1 + math.cos(math.pi * (step - n_hold) / n_anneal_steps))
                    * 0.5
                )
            elif decay_type == "miror_cosine":
                cosine_value = (
                    final_lr_factor
                    + (1 - final_lr_factor)
                    * (1 + math.cos(math.pi * (step - n_hold) / n_anneal_steps))
                    * 0.5
                )
                linear_value = final_lr_factor + (1 - final_lr_factor) * (
                    1 - (step - n_hold) / n_anneal_steps
                )
                return linear_value * 2 - cosine_value
            elif decay_type == "square":
                return final_lr_factor + (1 - final_lr_factor) * (
                    1 - ((step - n_hold) / n_anneal_steps) ** 2
                )

            elif decay_type == "sqrt":
                return final_lr_factor + (1 - final_lr_factor) * (
                    1 - math.sqrt((step - n_hold) / n_anneal_steps)
                )

            else:
                raise ValueError(
                    f"decay type {decay_type} is not in ['cosine','miror_cosine','linear','exp']"
                )

        else:
            return final_lr_factor

    return schedule


@torch.no_grad()
def eval(
    model,
    reader,
    device="cpu",
    max_num_batches=24,
    ctx=nullcontext(),
    cfg=None,
):
    assert model.training == False

    loss_list_val, acc_list = [], []

    for idx in trange(max_num_batches):
        x, y = get_batch(reader, device=device)
        with ctx:
            outputs = model(x, targets=y, get_logits=True)
        val_loss = outputs["loss"]

        loss_list_val.append(val_loss)
        acc_list.append((outputs["logits"].argmax(-1) == y).float().mean())

    val_acc = torch.stack(acc_list).mean().item()
    val_loss = torch.stack(loss_list_val).mean().item()
    val_perplexity = 2.71828**val_loss

    return val_acc, val_loss, val_perplexity


@torch.no_grad()
def eval_sweep_dropk(
    model,
    data_tensor,
    sequence_length,
    batch_size,
    n_heads,
    device="cpu",
    max_num_batches=24,
    ctx=nullcontext(),
):
    assert model.training == False

    x_axis, y_axis_pp, y_axis_acc, y_axis_loss = (
        torch.linspace(0.0, 0.95, 15),
        [],
        [],
        [],
    )
    loss_list_val, acc_list = [], []

    for frac in x_axis:
        drop_k = int(sequence_length * frac * n_heads)
        for _ in range(max_num_batches):
            x, y = get_batch(data_tensor, sequence_length, batch_size, device=device)
            with ctx:
                outputs = model(
                    x, targets=y, alpha_th=None, drop_k=drop_k, get_logits=True
                )
            loss_list_val.append(outputs["ce_loss"])
            acc_list.append((outputs["logits"].argmax(-1) == y).float().mean())

        y_axis_acc.append(torch.stack(acc_list).mean().item())
        y_axis_loss.append(np.mean(loss_list_val))
        y_axis_pp.append(2.71828 ** y_axis_loss[-1])

    return x_axis, y_axis_acc, y_axis_pp, y_axis_loss


@torch.no_grad()
def eval_sweep_alphath(
    model,
    data_tensor,
    sequence_length,
    batch_size,
    device="cpu",
    max_num_batches=24,
    ctx=nullcontext(),
):
    assert model.training == False

    alpha_ths, y_axis_pp, y_axis_acc, y_axis_loss = (
        [0, 1e-4, 1e-3, 1e-2, 1e-1, 2e-1, 3e-1, 4e-1, 5e-1],
        [],
        [],
        [],
    )
    loss_list_val, acc_list, x_axis = [], [], []

    for alpha_th in alpha_ths:
        frac_heads_pruned_list = []
        for _ in range(max_num_batches):
            x, y = get_batch(data_tensor, sequence_length, batch_size, device=device)
            with ctx:
                outputs = model(
                    x, targets=y, alpha_th=alpha_th, drop_k=None, get_logits=True
                )
            nph, nh = (
                outputs["num_head_pruned_per_layer"],
                outputs["num_heads_per_layer"],
            )
            frac_heads_pruned = np.sum(nph) / np.sum(
                nh
            )  # fractions of heads removed given alpha_th
            frac_heads_pruned_list.append(frac_heads_pruned)
            loss_list_val.append(outputs["ce_loss"])
            acc_list.append((outputs["logits"].argmax(-1) == y).float().mean())

        x_axis.append(np.mean(frac_heads_pruned_list))
        y_axis_acc.append(torch.stack(acc_list).mean().item())
        y_axis_loss.append(np.mean(loss_list_val))
        y_axis_pp.append(2.71828 ** y_axis_loss[-1])

    return x_axis, y_axis_acc, y_axis_pp, y_axis_loss


def save_checkpoint(model, opt, scheduler, itr, ckpt_dir: Path, extra_state=None):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module

    checkpoint = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "itr": itr,
        "extra_state": extra_state or {},
    }
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    tmp_path = ckpt_dir / "main.pt.tmp"
    final_path = ckpt_dir / "main.pt"
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, final_path)


def load_checkpoint(model, opt, scheduler, ckpt_path, device, load_extra_state=False):
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module

    ckpt = _torch_load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    if opt is not None:
        opt.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    itr = ckpt["itr"]
    if load_extra_state:
        return itr, ckpt.get("extra_state", {})
    return itr


def save_worker_state(ckpt_dir: Path):
    # Dataloader, rng states
    worker_state = {
        "rng_torch_cpu": torch.random.get_rng_state(),
        "rng_torch_gpu": (
            torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        ),
        "rng_np": np.random.get_state(),
        "rng_python": random.getstate(),
    }
    rank = 0 if not dist.is_initialized() else dist.get_rank()
    ckpt_dir.mkdir(exist_ok=True, parents=True)
    tmp_path = ckpt_dir / f"worker_{rank}.pt.tmp"
    final_path = ckpt_dir / f"worker_{rank}.pt"
    torch.save(worker_state, tmp_path)
    os.replace(tmp_path, final_path)


def load_worker_state(ckpt_dir: Path):
    rank = 0 if not dist.is_initialized() else dist.get_rank()
    worker_state = _torch_load(ckpt_dir / f"worker_{rank}.pt")
    torch.random.set_rng_state(worker_state["rng_torch_cpu"])
    if worker_state.get("rng_torch_gpu") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(worker_state["rng_torch_gpu"])
    np.random.set_state(worker_state["rng_np"])
    random.setstate(worker_state["rng_python"])


def _torch_load(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)
