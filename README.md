# NN-quantization QAT

This repository has two QAT training paths and one shared algorithm layer.
The small-model path is centered on QuEST. The large-model path uses Hugging
Face LLaMA checkpoints, WinQ weight QAT linears, JSONL text packing, and the
`Trainer` loop. QuEST's `gemm-quest` kernels are intentionally not included.

```text
src/algorithms/       shared CAGE correction and WinQ reinitialization
src/analysis/         layerwise library (analyze, allocate, bit_config, drift, track)
src/runners/          layerwise CLI entrypoints (analysis, allocation, drift)
src/main.py           QuEST-style small GPT/LLaMA training entrypoint
src/checkpoint_spectrum.py  SLQ Fisher/Hessian spectrum for saved checkpoints
src/large_main.py     Hugging Face large LLaMA QAT entrypoint
src/models/           small-model QuEST models and quantizers
src/large_qat/        large-model JSONL data, Trainer callback, HF adapters
src/scripts/          shell wrappers, plotting utilities
```

## Research Lines

This repo contains two related but distinct research threads. Both share the
same codebase; nothing is deleted — use this map to find what matters for your
question.

### Line 1: Layerwise sensitivity for bit allocation (archived)

Explored using `two_point_omega` as a per-module sensitivity score for
mixed-precision bit allocation (DP in `src/analysis/allocate.py`, configs via
`src/runners/allocate_runner.py`).

**Conclusion:** static sensitivity at early QAT checkpoints is unreliable for
allocating bits — curvature structure shifts during training. The DP allocator
remains a reusable utility; the negative result is part of the record.

**Key paths:** `src/analysis/` (incl. `sensitivity.two_point_breakdown`),
`src/runners/layerwise_runner.py`, `src/runners/allocate_runner.py`

### Line 2: NSO-QAT regularization (active)

Embeds the NSO minus-direction branch `f(2W - Q(W))` as an auxiliary training
loss alongside standard QAT (`--nso-lambda`). Empirically validated on LLaMA 30M
+ WikiText (multi-seed; e.g. ~−0.6 PPL vs STE uniform at λ=0.005).

**Key paths:** `src/optim/nso_aux.py`, `src/optim/base.py`, `src/config/base.py`
(`--nso-lambda`)

**Git branch:** develop on `nso-qat` (cut from `layerwise-analysis`). Keep
`layerwise-analysis` as the historical home for bit-allocation experiments.

## Shared Algorithms

Both entrypoints accept the same QAT baseline selector:

- `--qat-baseline ste` keeps standard STE QAT without extra shared post-step
  algorithms. In the small-model path it defaults unspecified weight and
  activation quantizers to `STEQuantizer`.
- `--qat-baseline quest` keeps the base QAT training path without extra
  shared post-step algorithms while the small-model quantizer flags select
  QuEST quantizers such as `HadamardTrustQuantizer`.
- `--qat-baseline cage` adds CAGE correction
  `W <- W - lr * lambda * (W - Q(W))`.
- `--qat-baseline winq` adds WinQ-style interpolation
  `W <- alpha * W + (1 - alpha) * Q(W)`.

The algorithms use adapters over modules exposing `weight` and
`quantized_weight()`, so QuEST `QuantizedLinear` and large-path WinQ
`QuantizeLinear` share the same implementation.

## Small Models

Run the QuEST-centered small-model path from the repository root in the `qat`
conda environment:

```bash
conda run -n qat python src/main.py \
  --model base \
  --n-layer 4 --n-head 4 --n-embd 256 \
  --w-bits 4 \
  --a-bits 4
```

Small-model architecture presets mirror CAGE's structural sizes:
`30M`, `50M`, `100M`, `200M`, `430M`, `800M`, `1700M`, and `3200M`.
When `--model-size` is present it sets `n_layer`, `n_embd`, and `n_head`.
Omit it to use custom architecture flags.

```bash
conda run -n qat python src/main.py \
  --model llama --model-size 30M \
  --w-bits 4 \
  --a-bits 4
```

For standard STE:

```bash
conda run -n qat python src/main.py \
  --qat-baseline ste \
  --model base \
  --n-layer 4 --n-head 4 --n-embd 256 \
  --w-bits 4 \
  --a-bits 4
```

### NSO-QAT (STE + auxiliary loss) — Line 2 (active)

Layerwise analysis uses a two-point score around the quantized weights `Q(W)`.
NSO-QAT adds the symmetric branch `f(2W - Q(W))` as an auxiliary loss during
training (implementation in `src/optim/nso_aux.py`):

```text
L_total = L_CE(Q(W)) + lambda * f(2W - Q(W))
```

Both terms backpropagate via STE: `d/dW Q(W) ≈ I`. The minus-branch gradient is
therefore `grad_W f(2W - Q(W))` — the gradient of `f` evaluated at the perturbed
point `(2W - Q(W))`, with the same STE identity through `Q(W)`.

`--nso-lambda 0` (default) disables the aux term. Start with `0.005`–`0.02`.
Combine with any `--qat-baseline` (`ste`, `cage`, …).

Example: STE uniform W4 from an FP32 checkpoint (seed 0):

```bash
conda run -n qat python src/main.py \
  --experiment-name uniform_nso0p005_w4_1ep_bs16 \
  --results-base-folder exps/seed0 \
  --qat-baseline ste \
  --nso-lambda 0.005 \
  --model llama --model-size 30M \
  --dataset wikitext --datasets-dir ./dataset \
  --w-bits 4 --a-bits 4 \
  --batch-size 16 --acc-steps 8 --sequence-length 512 \
  --iterations 1816 --eval-interval 500 \
  --resume-from results/ckpts/ste_fp32_pretrain_wiki_500_seed0/latest \
  --resume-weights-only --qat-start-iter 0 --auto-resume false \
  --measure-training \
  --seed 0 --data-seed 1337
```

Optional: `--nso-layerwise-lambda` scales `nso_lambda` per module using
`two_point_omega` from `--layerwise-bit-config` (requires omega values in JSON).

Multi-seed convention (model init / data shuffle):

| Seed | `--data-seed` |
| --- | --- |
| 0 | 1337 |
| 1 | 7331 |
| 2 | 8342 |

Checkpoints: `results/ckpts/ste_fp32_pretrain_wiki_500_seed{N}/latest/main.pt`.
Metrics: `exps/seed{N}/{qat_baseline}_{experiment_name}/summary.json`.

For CAGE:

```bash
conda run -n qat python src/main.py \
  --qat-baseline cage \
  --cage-lambda 0.1 --cage-silence-ratio 0.9 \
  --w-bits 4 \
  --a-bits 4
```

For WinQ-style small-model training with optional small-model weight noise:

```bash
conda run -n qat python src/main.py \
  --qat-baseline winq \
  --winq-reinit-steps 200 --winq-reinit-alpha 0.2 \
  --winq-noise-sigma 1e-3 --winq-noise-location pre \
  --w-bits 4 \
  --a-bits 4
```

## Layerwise Analysis (Small Models) — Line 1 (archived)

Layerwise analysis assigns **per-module weight bit widths** to quantized linear
layers instead of using one uniform bit width everywhere. The basic unit is each
small-model `QuantizedLinear` weight module (for the 30M LLaMA preset this is
30 modules: 6 blocks x attention + MLP projections).

The workflow has three stages and reuses the existing small-model QAT stack:

1. **Analyze** module sensitivity with `src/runners/layerwise_runner.py`.
2. **Allocate** mixed precision with DP in `src/runners/allocate_runner.py`
   (library code lives in `src/analysis/allocate.py`).
3. **Train** with `src/main.py --layerwise-bit-config ...`, optionally combined
   with `--qat-baseline ste|cage|winq`.

### Recommended: analyze from an FP32 checkpoint (not random init)

Two-point scores are most meaningful after the model has left the random-init
basin. The recommended pipeline is:

```text
random init → FP32 pretrain (200–500 iters) → layerwise analysis on checkpoint
           → DP allocation → QAT from same checkpoint (--resume-weights-only)
```

Manual steps:

**Stage 0: FP32 pretrain**

```bash
conda run -n qat python src/main.py \
  --experiment-name fp32_pretrain_wiki_500 \
  --qat-baseline ste \
  --w-quant NoQuantizer --a-quant NoQuantizer \
  --dtype float32 \
  --model llama --model-size 30M \
  --dataset wikitext --datasets-dir ./dataset \
  --iterations 500 --eval-interval 500 \
  --permanent-ckpt-interval 500 --latest-ckpt-interval 500 \
  --auto-resume false \
  --batch-size 32 --sequence-length 512 \
  --seed 0 --data-seed 1337
```

Checkpoint: `results/ckpts/ste_fp32_pretrain_wiki_500/latest/main.pt`
(`main.py` prefixes `--experiment-name` with `--qat-baseline`, here `ste_`.)

**Stage 1: analysis on checkpoint**

```bash
conda run -n qat python src/runners/layerwise_runner.py \
  --analysis-path small \
  --metrics two_point,loss_damage \
  --num-batches 4 \
  --checkpoint results/ckpts/ste_fp32_pretrain_wiki_500/latest \
  --out-json exps/layerwise/from_checkpoint/analysis_two_point.json \
  --out-csv exps/layerwise/from_checkpoint/analysis_two_point.csv \
  -- --model llama --model-size 30M \
     --dataset wikitext \
     --datasets-dir ./dataset \
     --w-bits 4 --a-bits 4 \
     --batch-size 32 --sequence-length 512 \
     --seed 0 --data-seed 1337
```

**Stage 2: bit allocation**

```bash
conda run -n qat python src/runners/allocate_runner.py \
  --analysis-json exps/layerwise/from_checkpoint/analysis_two_point.json \
  --score two_point \
  --target-avg-bits 4 \
  --bits 2,3,4,6,8 \
  --order omega_desc \
  --out-bit-config exps/layerwise/from_checkpoint/bit_config_two_point.json \
  --out-csv exps/layerwise/from_checkpoint/bit_config_two_point.csv
```

**Stage 3: QAT from FP32 checkpoint with layerwise bits**

```bash
conda run -n qat python src/main.py \
  --experiment-name winq_lw_two_point_ckpt_w4 \
  --qat-baseline winq \
  --model llama --model-size 30M \
  --dataset wikitext --datasets-dir ./dataset \
  --w-bits 4 --a-bits 4 \
  --batch-size 32 --acc-steps 4 --sequence-length 512 \
  --iterations 1816 --eval-interval 500 \
  --resume-from results/ckpts/ste_fp32_pretrain_wiki_500/latest \
  --resume-weights-only --qat-start-iter 0 \
  --auto-resume false \
  --layerwise-bit-config exps/layerwise/from_checkpoint/bit_config_two_point.json \
  --measure-training \
  --seed 0 --data-seed 1337
```

`--resume-weights-only` loads FP32 weights but restarts optimizer/scheduler/RNG
for the QAT phase.

Analysis and allocation operate on the same module handles as CAGE/WinQ through
`algorithms.adapters.iter_quantized_weight_handles()`. During training,
`apply_layerwise_bit_config()` sets each module's quantizer bits before QAT
starts. Checkpoints store weights only, so bit widths must be reapplied from the
JSON config when evaluating checkpoints or running spectrum analysis.

Supported analysis metrics are `two_point` (quantization asymmetry score:
measures loss response along the minus-quantization direction `f(2W - Q(W))`;
under per-channel dynamic-scale quantization the plus branch degrades to
re-quantization because `Q(Q(W)) ≈ Q(W)`, so the score approximates a one-sided
damage estimate rather than a symmetric second-order curvature term; stored as
`two_point_omega`) and `loss_damage` (ground-truth single-module loss delta).
`sensitivity.two_point_breakdown()` additionally records per-direction shifts
(`plus_shift`, `minus_shift`) around `Q(W)` for theoretical asymmetry analysis
(no extra training run required once you have a calibrated model).

For meaningful sensitivity scores use `--num-batches 16` or higher on the 30M
model. Lower values increase variance and spurious negative scores (e.g. ~50%
negative at `--num-batches 2`). Use `--num-batches 1` only for smoke tests; reduce
`--batch-size` / `--sequence-length` if GPU OOM:

```bash
mkdir -p exps/layerwise/compare
```

**Stage 1: analysis**

```bash
conda run -n qat python src/runners/layerwise_runner.py \
  --analysis-path small \
  --metrics two_point,loss_damage \
  --num-batches 16 \
  --out-json exps/layerwise/compare/analysis_two_point.json \
  --out-csv exps/layerwise/compare/analysis_two_point.csv \
  -- --model llama --model-size 30M \
     --dataset wikitext \
     --datasets-dir ./dataset \
     --w-bits 4 --a-bits 4 \
     --batch-size 2 --sequence-length 128 \
     --seed 0 --data-seed 1337
```

For a quick OOM smoke test only, use `--num-batches 1` (scores will not be reliable).

**Stage 2: bit allocation**

Two-point allocation:

```bash
conda run -n qat python src/runners/allocate_runner.py \
  --analysis-json exps/layerwise/compare/analysis_two_point.json \
  --score two_point \
  --target-avg-bits 4 \
  --bits 2,3,4,6,8 \
  --order omega_desc \
  --out-bit-config exps/layerwise/compare/bit_config_two_point.json \
  --out-csv exps/layerwise/compare/bit_config_two_point.csv
```

Loss-damage allocation:

```bash
conda run -n qat python src/runners/allocate_runner.py \
  --analysis-json exps/layerwise/compare/analysis_two_point.json \
  --score loss_damage \
  --target-avg-bits 4 \
  --bits 2,3,4,6,8 \
  --out-bit-config exps/layerwise/compare/bit_config_loss_damage.json
```

**Stage 3: layerwise QAT training**

Uniform W4 baseline:

```bash
conda run -n qat python src/main.py \
  --experiment-name winq_uniform_w4 \
  --qat-baseline winq \
  --model llama --model-size 30M \
  --dataset wikitext \
  --datasets-dir ./dataset \
  --w-bits 4 --a-bits 4 \
  --batch-size 2 --acc-steps 4 --sequence-length 128 \
  --iterations 2000 --eval-interval 500 \
  --seed 0 --data-seed 1337
```

Layerwise two-point allocation with WinQ:

```bash
conda run -n qat python src/main.py \
  --experiment-name winq_lw_two_point_w4 \
  --qat-baseline winq \
  --model llama --model-size 30M \
  --dataset wikitext \
  --datasets-dir ./dataset \
  --w-bits 4 --a-bits 4 \
  --batch-size 2 --acc-steps 4 --sequence-length 128 \
  --iterations 2000 --eval-interval 500 \
  --layerwise-bit-config exps/layerwise/compare/bit_config_two_point.json \
  --seed 0 --data-seed 1337
```

Optional diagnostics (CLI lives under `src/runners/`):

- `layerwise_correlate.py`: Spearman correlation of proxy metrics vs `loss_damage`
- `layerwise_drift.py`: ranking drift across checkpoints or analysis JSON files
- `plot_layerwise_track.py`: curves from in-training `layerwise_track/` snapshots

Training flags:

- `--layerwise-bit-config PATH`: JSON with per-module `bits` and optional
  `qat_order`.
- `--layerwise-bit-config-strict`: fail if any listed module is missing.
- `--layerwise-qat-order PATH`: optional override for WinQ module traversal
  order. If omitted, `qat_order` from the bit config is used when present.

For WinQ, `qat_order` only affects reinitialization traversal order; it is not
progressive quantization. CAGE ignores order and still applies correction to
all quantized weight modules each step.

## Checkpoint Hessian Spectrum

`src/checkpoint_spectrum.py` estimates a checkpoint's Fisher/Hessian eigenvalue
spectrum with SLQ. It restores training settings from `exps/{experiment}/summary.json`,
loads the checkpoint, reapplies layerwise bit config when present, and writes
JSON/PT summaries plus an optional PNG histogram.

```bash
conda run -n qat python src/checkpoint_spectrum.py \
  results/ckpts/winq_lw_hessian_w4/2000/main.pt \
  --output-dir results/spectrum/compare_w4 \
  --mode hessian \
  --num-lanczos 100 \
  --num-probes 3 \
  --device cuda:0 \
  --seed 0
```

Do not set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` for spectrum runs
on this setup. If plotting fails because `matplotlib` is missing, JSON and PT
outputs are still written.

## Outputs and Version Control

Run all commands from the repository root.

| Output | Location |
| --- | --- |
| Training metrics | `exps/{experiment_name}/summary.json` |
| Checkpoints | `results/ckpts/{experiment_name}/` |
| Layerwise analysis/allocation artifacts | `exps/layerwise/...` (local generated files) |
| Spectrum estimates | `results/spectrum/...` |

By default, datasets are expected at `../dataset` relative to the repo root.
If your data lives inside the repo, pass `--datasets-dir ./dataset` as in the
examples above.

The following paths are gitignored and should **not** be committed:

- `exps/` experiment logs and generated analysis outputs
- `results/` checkpoints and spectrum artifacts
- `logs/` cluster job logs
- `src/scripts/sbatch/run_ste_*.sbatch`, `submit_nso_experiments.sh` (local Explorer entrypoints)
- `wandb/` run logs
- `__pycache__/` and `*.pyc`
- local dataset caches

Commit source under `src/analysis/`, `src/runners/`, `src/optim/nso_aux.py`,
integration changes in `src/main.py`, `src/config/base.py`,
`src/checkpoint_spectrum.py`, and README updates. Keep large generated JSON/CSV,
checkpoints, and plots local unless you intentionally add a small checked-in
example elsewhere.

### Push to GitHub

**NSO-QAT work (active):** branch `nso-qat`

```bash
cd /path/to/NN-quantization-via-layerwise-Hessian

git checkout nso-qat
git status

git add README.md .gitignore \
  src/analysis/sensitivity.py \
  src/config/base.py \
  src/optim/base.py src/optim/utils.py src/optim/nso_aux.py \
  src/runners/allocate_runner.py

git commit -m "$(cat <<'EOF'
Add NSO-QAT aux loss and research-line README.

Wire nso-lambda into STE/CAGE QAT; document two_point metric semantics and multi-seed workflow.
EOF
)"

git push -u origin nso-qat
```

**Bit-allocation experiments (archived):** branch `layerwise-analysis` — push
only when adding or fixing Line 1 tooling; do not mix NSO-QAT commits there.

```bash
git checkout layerwise-analysis
git push origin layerwise-analysis
```

After pushing, open a PR on GitHub (`nso-qat` → `master` when ready). Pull
before new work: `git pull origin nso-qat`.

## Large Models

The large path starts from a Hugging Face LLaMA checkpoint. It replaces LLaMA
attention and MLP projection `nn.Linear` modules with WinQ QAT linears, and it
reads JSONL files containing one `{"text": "..."}` record per line.

```bash
conda run -n qat python src/large_main.py \
  --input_model_name_or_path meta-llama/Llama-3.2-1B \
  --train_jsonl /path/train.jsonl \
  --eval_jsonl /path/val.jsonl \
  --output_dir ./exps/large-winq \
  --output_model_dir ./exps/large-winq/final \
  --do_train True --do_eval True \
  --bf16 True \
  --model_max_length 2048 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2e-5 \
  --max_steps 2000 \
  --w_bits 2 \
  --qat_baseline winq \
  --winq_reinit_steps 200 \
  --winq_reinit_alpha 0.2 \
  --winq_noise_sigma 1e-3 \
  --winq_clip_noise_sigma 1e-3 \
  --winq_noise_location pre
```

For large-model CAGE, keep the same large entrypoint and switch to:

```bash
--qat_baseline cage --cage_lambda 0.1 --cage_silence_ratio 0.9
```
