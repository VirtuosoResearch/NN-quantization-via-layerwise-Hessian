from contextlib import nullcontext
import copy
from pathlib import Path
import signal
import time
import yaml

import torch
import wandb
from tqdm import tqdm

from logger.logger import DynamicsLogger
from measurements import TrainingMeasurements
from optim.weight_averaging import (
    WeightAverager,
    eval_ema,
    eval_wa,
    ExponentialWeightAverager,
)
from .utils import (
    eval,
    get_batch,
    load_checkpoint,
    load_worker_state,
    save_checkpoint,
    save_worker_state,
)


def train(
    model,
    opt,
    datareaders,
    scheduler,
    exp_dir,
    distributed_backend,
    cfg,
    baseline_controller=None,
):
    not_compiled_model = model
    if cfg.compile:
        print(f"Compiling model ...")
        model = torch.compile(model)

    # Preemption / walltime handling: SLURM sends SIGUSR1 (via --signal) or
    # SIGTERM before killing the job; flush a checkpoint and exit cleanly.
    stop_state = {"requested": False}

    def _request_stop(signum, frame):
        stop_state["requested"] = True
        print(f"\n[train] received signal {signum}; will checkpoint and stop", flush=True)

    signal.signal(signal.SIGUSR1, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    train_t0 = time.perf_counter()
    time_budget_s = 3600.0 * float(getattr(cfg, "time_budget_hours", 0.0) or 0.0)

    if "cuda" in cfg.device:
        type_ctx = torch.amp.autocast(
            device_type="cuda",
            dtype={
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }[cfg.dtype],
        )
    else:
        type_ctx = nullcontext()

    resumed_stats = None
    if cfg.resume_from:
        ckpt_dir = Path(cfg.resume_from)
        ckpt_path = ckpt_dir / "main.pt"
        if getattr(cfg, "resume_weights_only", False):
            print(f"\nLoading model weights only from {ckpt_path}")
            load_checkpoint(
                model,
                None,
                None,
                ckpt_path,
                cfg.device,
                load_extra_state=False,
            )
            curr_iter = int(getattr(cfg, "qat_start_iter", 0))
        else:
            # Full resume including optimizer, scheduler, dataloader, and RNG state.
            print(f"\nResuming Training From {cfg.resume_from}")
            curr_iter, extra_state = load_checkpoint(
                model,
                opt,
                scheduler,
                ckpt_path,
                cfg.device,
                load_extra_state=True,
            )
            if baseline_controller is not None:
                baseline_controller.load_state_dict(
                    extra_state.get("baseline_controller", {})
                )
            resumed_stats = extra_state.get("stats")
            load_worker_state(ckpt_dir)
    else:
        curr_iter = 0

    ckpt_root = Path(getattr(cfg, "checkpoint_dir", exp_dir / "ckpts"))

    if cfg.weight_average:
        # This does generally not support resuming training, but will work if
        # cfg.wa_interval perfectly divides the iteration number of the chkpt.
        # Otherwise, the first avg will not be correctly computed, with a bias
        # towards the first sample and missing values for earlier iterations.
        weight_averager = WeightAverager(
            not_compiled_model,
            horizon=cfg.wa_horizon,
            interval=cfg.wa_interval,
            save_dir=None if cfg.wa_use_temp_dir else exp_dir / "avgs",
            dtype={
                "float32": torch.float32,
                "float64": torch.float64,
            }[cfg.wa_dtype],
            count=curr_iter,
        )

    if cfg.exponential_moving_average:
        ema = ExponentialWeightAverager(
            not_compiled_model,
            interval=cfg.ema_interval,
            decay=cfg.ema_decay,
            warmup=cfg.warmup_steps if cfg.ema_after_warmup else 0,
            dtype={
                "float32": torch.float32,
                "float64": torch.float64,
            }[cfg.wa_dtype],
        )

    if distributed_backend.is_master_process() and cfg.log_dynamics:
        with open(cfg.dynamics_logger_cfg, "r") as f:
            dlcfg = yaml.safe_load(f)

        # Hooks into optimizer
        dlogger = DynamicsLogger(
            model, opt, dlcfg, cfg.results_base_folder, wandb=cfg.wandb
        )
        dlogger.iteration = curr_iter

    substep = curr_iter * cfg.acc_steps
    train_reader, val_reader = datareaders["train"], datareaders["val"]
    train_reader.set_step(substep)
    # NOTE: `stats` (persisted to summary.json) no longer has a "train_loss" key.
    # It used to hold the noisy per-step training loss sampled at log_interval;
    # it's replaced by "train_loss_eval"/"train_pp_eval", a proper eval-mode pass
    # over train_reader taken at eval_interval (added alongside "ppl_gap" =
    # val_perplexity - train_perplexity_eval, for tracking overfitting). The
    # per-step wandb "train/loss" metric is unaffected. Update any code reading
    # summary.json's "train_loss" key.
    stats = {
        "train_loss_eval": [],
        "train_pp_eval": [],
        "val_loss": [],
        "val_pp": [],
        "val_acc": [],
        "ppl_gap": [],
        "eval_iters": [],
    }
    if resumed_stats:
        # Restore eval history from previous segments; drop entries at or past
        # curr_iter (the eval at the resume iteration re-runs and re-appends).
        prev_iters = resumed_stats.get("eval_iters", [])
        keep = [i for i, it in enumerate(prev_iters) if it < curr_iter]
        for key in stats:
            prev = resumed_stats.get(key)
            if isinstance(prev, list) and len(prev) == len(prev_iters):
                stats[key] = [prev[i] for i in keep]
    model.train()
    measurements = TrainingMeasurements.from_config(
        not_compiled_model, cfg, distributed_backend.is_master_process()
    )

    nso_lambda = float(getattr(cfg, "nso_lambda", 0.0))
    use_nso_aux = nso_lambda > 0.0 and cfg.qat_baseline in ("ste", "cage", "lotion")

    lotion_lambda = float(getattr(cfg, "lotion_lambda", 1.0))
    use_lotion = cfg.qat_baseline == "lotion" and lotion_lambda > 0.0
    if use_lotion and distributed_backend.is_master_process():
        print(f"[lotion] Gauss-Newton penalty enabled with lambda={lotion_lambda:g}")
    nso_layer_lambdas = None
    if use_nso_aux and getattr(cfg, "nso_layerwise_lambda", False):
        from optim.nso_aux import load_layer_lambdas_from_cfg

        nso_layer_lambdas = load_layer_lambdas_from_cfg(model, cfg)
        if distributed_backend.is_master_process():
            print(
                "[nso-qat] layerwise lambda enabled for "
                f"{sum(1 for v in nso_layer_lambdas.values() if v > 0)} layers"
            )
    elif use_nso_aux and distributed_backend.is_master_process():
        print(f"[nso-qat] uniform auxiliary loss with lambda={nso_lambda:g}")

    # Initialize the progress bar
    if distributed_backend.is_master_process():
        pbar = tqdm(total=cfg.iterations, desc="Training Progress", position=curr_iter)
    else:
        pbar = None

    while curr_iter <= cfg.iterations:
        # Stop early on signal or walltime budget: flush a resumable checkpoint
        # and exit; the sbatch chain picks it up. Worker (RNG) state is written
        # before main.pt so a completed main.pt always has matching RNG state.
        out_of_time = time_budget_s > 0 and (
            time.perf_counter() - train_t0 > time_budget_s
        )
        if curr_iter < cfg.iterations and (stop_state["requested"] or out_of_time):
            ckpt_dir = ckpt_root / "latest"
            save_worker_state(ckpt_dir)
            if distributed_backend.is_master_process():
                save_checkpoint(
                    model,
                    opt,
                    scheduler,
                    curr_iter,
                    ckpt_dir,
                    extra_state=_get_extra_checkpoint_state(
                        baseline_controller, stats
                    ),
                )
                print(
                    f"\n[train] early stop at iter {curr_iter}/{cfg.iterations} "
                    f"(signal={stop_state['requested']} out_of_time={out_of_time}); "
                    f"checkpoint saved to {ckpt_dir}",
                    flush=True,
                )
            break

        # Save permanent checkpoint
        if cfg.permanent_ckpt_interval > 0:
            if curr_iter % cfg.permanent_ckpt_interval == 0:
                ckpt_dir = ckpt_root / str(curr_iter)
                save_worker_state(ckpt_dir)
                if distributed_backend.is_master_process():
                    save_checkpoint(
                        model,
                        opt,
                        scheduler,
                        curr_iter,
                        ckpt_dir,
                        extra_state=_get_extra_checkpoint_state(
                            baseline_controller, stats
                        ),
                    )

        # Save temporary checkpoint for resuming training
        if cfg.latest_ckpt_interval > 0:
            if (
                curr_iter % cfg.latest_ckpt_interval == 0
                or curr_iter == cfg.iterations
            ):
                ckpt_dir = ckpt_root / "latest"
                save_worker_state(ckpt_dir)
                if distributed_backend.is_master_process():
                    save_checkpoint(
                        model,
                        opt,
                        scheduler,
                        curr_iter,
                        ckpt_dir,
                        extra_state=_get_extra_checkpoint_state(
                            baseline_controller, stats
                        ),
                    )

        ws = distributed_backend.get_world_size()
        tokens = ws * substep * cfg.sequence_length * cfg.batch_size
        epoch = tokens / train_reader.num_tokens
        track_interval = int(getattr(cfg, "layerwise_track_interval", 0) or 0)
        if (
            track_interval > 0
            and (
                curr_iter % track_interval == 0
                or curr_iter == cfg.iterations
            )
            and distributed_backend.is_master_process()
        ):
            from analysis.track import maybe_track_layerwise_at_eval

            maybe_track_layerwise_at_eval(
                curr_iter=curr_iter,
                model=model,
                val_reader=val_reader,
                device=cfg.device,
                cfg=cfg,
                type_ctx=type_ctx,
                exp_dir=Path(exp_dir),
            )

        if (
            curr_iter % cfg.eval_interval == 0
            or curr_iter == cfg.iterations
            or (curr_iter in cfg.full_eval_at)
        ):
            eval_and_log(
                curr_iter,
                epoch,
                model,
                train_reader,
                val_reader,
                type_ctx,
                distributed_backend,
                cfg,
                opt,
                stats=stats,
                full_eval=(curr_iter in cfg.full_eval_at),
                exp_dir=exp_dir,
            )

            if curr_iter > cfg.wa_interval and cfg.weight_average:
                eval_wa(
                    curr_iter,
                    not_compiled_model,
                    weight_averager,
                    val_reader,
                    type_ctx,
                    distributed_backend,
                    cfg,
                    full_eval=(curr_iter in cfg.full_eval_at),
                )
            if cfg.exponential_moving_average:
                eval_ema(
                    curr_iter,
                    not_compiled_model,
                    ema,
                    val_reader,
                    type_ctx,
                    distributed_backend,
                    cfg,
                    full_eval=(curr_iter in cfg.full_eval_at),
                )

        if curr_iter == cfg.iterations:
            # Save checkpoints and evaluate at final iteration, but no need to train further
            break

        # Train model
        t_start = time.perf_counter_ns()
        aux_loss_value = None
        for microstep_idx in range(cfg.acc_steps):  # gradient accumulation
            x, y = get_batch(train_reader, device=cfg.device)
            with type_ctx:
                with distributed_backend.get_context_for_microstep_forward(
                    model=model,
                    microstep_idx=microstep_idx,
                    gradient_accumulation_steps=cfg.acc_steps,
                ):
                    outputs = model(x, targets=y)

            loss = outputs["loss"] / cfg.acc_steps
            if use_nso_aux:
                from optim.nso_aux import (
                    compute_nso_aux_loss,
                    compute_nso_aux_loss_layerwise,
                )

                if nso_layer_lambdas is not None:
                    aux_loss = compute_nso_aux_loss_layerwise(
                        model,
                        x,
                        y,
                        type_ctx,
                        nso_layer_lambdas,
                        acc_steps=cfg.acc_steps,
                    )
                    aux_loss_value = aux_loss
                    loss.backward()
                else:
                    aux_loss = compute_nso_aux_loss(model, x, y, type_ctx)
                    aux_loss_scaled = nso_lambda * aux_loss / cfg.acc_steps
                    aux_loss_value = aux_loss.detach()
                    (loss + aux_loss_scaled).backward()
            else:
                loss.backward()
            substep += 1

        lotion_penalty_value = None
        if use_lotion:
            from optim.lotion import compute_lotion_penalty

            # Data-independent, so once per optimizer step (after all microsteps).
            lotion_penalty = compute_lotion_penalty(
                model, opt, lotion_lambda, cfg.beta2
            )
            lotion_penalty_value = float(lotion_penalty.detach().cpu().item())
            if lotion_penalty.requires_grad:
                lotion_penalty.backward()

        measurement_stats = measurements.step(curr_iter + 1)
        if cfg.grad_clip != 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if cfg.opt == "SFAdamW":
            opt.train()
        opt.step()
        if scheduler is not None:
            scheduler.step()
        baseline_stats = baseline_controller.step() if baseline_controller is not None else {}
        opt.zero_grad(set_to_none=True)
        if cfg.weight_average:
            weight_averager.step(
                not_compiled_model, distributed_backend.is_master_process()
            )
        if cfg.exponential_moving_average:
            ema.step(not_compiled_model, distributed_backend.is_master_process())
        dt = (time.perf_counter_ns() - t_start) / 1e9

        curr_iter += 1
        if distributed_backend.is_master_process():
            pbar.update(1)

        if (
            cfg.log_interval
            and curr_iter % cfg.log_interval == 0
            and distributed_backend.is_master_process()  # Only log on master rank
        ):
            train_loss = float(loss.detach().cpu().item() * cfg.acc_steps)
            current_lrs = [param_group["lr"] for param_group in opt.param_groups]
            log_payload = {
                "iter": curr_iter,
                "train/loss": train_loss,
                "train/perplexity": 2.71828**train_loss,
                "lr": current_lrs[0],
                "iter_dt": dt,
                **baseline_stats,
                **measurement_stats,
            }
            nso_log = ""
            if aux_loss_value is not None:
                aux_loss_scalar = float(aux_loss_value.cpu().item())
                if nso_layer_lambdas is not None:
                    aux_contrib = aux_loss_scalar / cfg.acc_steps
                    total_loss = train_loss + aux_contrib
                else:
                    aux_contrib = nso_lambda * aux_loss_scalar
                    total_loss = train_loss + aux_contrib
                nso_log = (
                    f" nso_aux={aux_loss_scalar:.3f}"
                    f" nso_contrib={aux_contrib:.3f}"
                    f" total_loss={total_loss:.3f}"
                )
                log_payload["train/nso_aux_loss"] = aux_loss_scalar
                log_payload["train/nso_aux_contrib"] = aux_contrib
                log_payload["train/total_loss"] = total_loss

            if lotion_penalty_value is not None:
                nso_log += f" lotion_penalty={lotion_penalty_value:.3e}"
                log_payload["train/lotion_penalty"] = lotion_penalty_value

            print(
                f"Train: Iter={curr_iter} ({epoch:0.3f} epochs) "
                f"train_loss={train_loss:.3f}{nso_log} iter_dt={dt:.2e}s "
                f"lr={current_lrs[0]:.2e}"
                f"{measurements.format_log(measurement_stats)}"
            )

            if cfg.wandb:
                wandb.log(log_payload)
    return stats


def _get_extra_checkpoint_state(baseline_controller, stats):
    # Persist eval history so multi-segment (requeued) runs still produce a
    # complete summary.json at the end.
    extra = {"stats": stats}
    if baseline_controller is not None:
        extra["baseline_controller"] = baseline_controller.state_dict()
    return extra


def eval_and_log(
    curr_iter,
    epoch,
    model,
    train_reader,
    val_reader,
    type_ctx,
    distributed_backend,
    cfg,
    opt,
    stats=None,
    full_eval=False,
    exp_dir=None,
):
    if not distributed_backend.is_master_process():
        # Only evaluate and log on master rank
        return

    model.eval()
    if cfg.opt == "SFAdamW":
        opt.eval()

    if curr_iter == cfg.iterations or full_eval:
        max_num_batches = val_reader.num_batches()
    else:
        max_num_batches = cfg.eval_batches

    # to make sure we start from the beginning of the validation set,
    # i.e. repeat the same batches
    val_reader.set_step(0)
    val_acc, val_loss, val_perplexity = eval(
        model,
        val_reader,
        cfg.device,
        max_num_batches=max_num_batches,
        ctx=type_ctx,
        cfg=cfg,
    )

    train_reader.set_step(0)
    _, train_loss_eval, train_perplexity_eval = eval(
        model,
        train_reader,
        cfg.device,
        max_num_batches=max_num_batches,
        ctx=type_ctx,
        cfg=cfg,
    )
    ppl_gap = val_perplexity - train_perplexity_eval

    if stats is not None:
        stats["eval_iters"].append(curr_iter)
        stats["train_loss_eval"].append(train_loss_eval)
        stats["train_pp_eval"].append(train_perplexity_eval)
        stats["val_loss"].append(val_loss)
        stats["val_pp"].append(val_perplexity)
        stats["val_acc"].append(val_acc)
        stats["ppl_gap"].append(ppl_gap)

    print(
        f">Eval: Iter={curr_iter} ({epoch:0.3f} epochs) "
        f"train_loss={train_loss_eval:.3f} train_pp={train_perplexity_eval:.3f} "
        f"val_loss={val_loss:.3f} "
        f"val_pp={val_perplexity:.3f} "
        f"ppl_gap={ppl_gap:.3f} "
        f"val_acc={val_acc:3f}"
    )

    if cfg.wandb:
        if curr_iter == cfg.iterations or full_eval:
            logs = {
                "iter": curr_iter,
                "final-val/loss": val_loss,
                "final-val/perplexity": val_perplexity,
                "final-val/acc": val_acc,
                "final-train/loss": train_loss_eval,
                "final-train/perplexity": train_perplexity_eval,
                "final-regularization/ppl_gap": ppl_gap,
            }
        else:
            logs = {
                "iter": curr_iter,
                "val/loss": val_loss,
                "val/perplexity": val_perplexity,
                "val/acc": val_acc,
                "train/eval_loss": train_loss_eval,
                "train/eval_perplexity": train_perplexity_eval,
                "regularization/ppl_gap": ppl_gap,
            }

        wandb.log(logs)
        if cfg.eval_seq_prefix != "none" and (
            curr_iter % (cfg.eval_interval * 5) == 0 or curr_iter == cfg.iterations
        ):
            text_table = wandb.Table(columns=["itr", "val-pp", "text"])

            out_str = distributed_backend.get_raw_model(model).generate_from_string(
                cfg.eval_seq_prefix,
                max_new_tokens=40,
                temperature=0.9,
                top_k=None,
            )
            text_table.add_data(curr_iter, val_perplexity, out_str)
            # why a copy? see github.com/wandb/wandb/issues/2981
            wandb.log({f"generated-text-{wandb.run.name}": copy.copy(text_table)})

    model.train()
