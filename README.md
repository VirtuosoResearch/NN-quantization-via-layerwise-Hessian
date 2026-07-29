# NN-quantization QAT

This repository has two QAT training paths and one shared algorithm layer.
The small-model path is centered on QuEST. The large-model path uses Hugging
Face decoder-LM checkpoints, JSONL/Hugging Face text packing, and the `Trainer`
loop, with separate QuEST W/A Hadamard-trust, STE W/A, and WinQ weight-QAT
linears.
QuEST's inference-only `gemm-quest` kernels are intentionally not included.

```text
src/algorithms/       shared CAGE correction and WinQ reinitialization
src/analysis/         layerwise sensitivity analysis, DP allocation, bit config
src/main.py           QuEST-style small GPT/LLaMA training entrypoint
src/checkpoint_spectrum.py  SLQ Fisher/Hessian spectrum for saved checkpoints
src/large_main.py     Hugging Face large LLaMA QAT entrypoint
src/models/           small-model QuEST models and quantizers
src/large_qat/        large-model JSONL data, Trainer callback, HF adapters
```

## Shared Algorithms

The two entrypoints share the standard QAT baseline selectors:

- `--qat-baseline ste` keeps standard STE QAT without extra shared post-step
  algorithms. In the small-model path it defaults unspecified weight and
  activation quantizers to `STEQuantizer`.
- `--qat-baseline quest` uses QuEST quantizers without extra shared post-step
  algorithms. On `large_main.py`, this selects 128-wide block Hadamard
  normalization, MSE-optimal W/A quantization, and the trust gradient.
- `--qat-baseline cage` adds CAGE correction
  `W <- W - lr * lambda * (W - Q(W))`.
- `--qat-baseline winq` adds WinQ-style interpolation
  `W <- alpha * W + (1 - alpha) * Q(W)`.
- On `large_main.py`, `--qat-baseline cpjs` defaults to one secant curvature
  estimate and one gradient multiplier per quantized weight matrix, applied
  before global gradient clipping. The previous weight/gradient pair and
  secant state are stored in `cpjs_state.pt` for checkpoint continuation.
- On `large_main.py`, `--qat-baseline jacquant` implements
  [JacQuant](https://arxiv.org/abs/2605.25469) Base with
  the paper's Probe estimator (the non-variance-reduced baseline in Appendix
  E). It keeps the existing hard forward quantizer, replaces the weight STE
  with one learned surrogate-Jacobian gain per group, and refreshes the gains
  with Gaussian finite-difference probes. The defaults match the paper: group
  size 128, update interval 100, probe sigma `1e-3`, and EMA update weight 0.9.
  Checkpoints store the gains in `jacquant_state.pt`.

Layer-wise CPJS defaults to `--cpjs_granularity layer --cpjs_gamma 1.0` and
normalizes its penalty with the whole matrix's L2 gradient norm.
The experimental group variant remains available with
`--cpjs_granularity group --cpjs_group_size 128 --cpjs_beta 0.9`. Logs include
the raw and positive-only mean curvature, mean/minimum multiplier,
zero-multiplier fraction, and negative-curvature fraction.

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

## Layerwise Analysis (Small Models)

Layerwise analysis assigns **per-module weight bit widths** to quantized linear
layers instead of using one uniform bit width everywhere. The basic unit is each
small-model `QuantizedLinear` weight module (for the 30M LLaMA preset this is
30 modules: 6 blocks x attention + MLP projections).

The workflow has three stages and reuses the existing small-model QAT stack:

1. **Analyze** module sensitivity with `src/analysis/layerwise_runner.py`.
2. **Allocate** mixed precision with DP in `src/analysis/layerwise_allocate.py`.
3. **Train** with `src/main.py --layerwise-bit-config ...`, optionally combined
   with `--qat-baseline ste|cage|winq`.

Analysis and allocation operate on the same module handles as CAGE/WinQ through
`algorithms.adapters.iter_quantized_weight_handles()`. During training,
`apply_layerwise_bit_config()` sets each module's quantizer bits before QAT
starts. Checkpoints store weights only, so bit widths must be reapplied from the
JSON config when evaluating checkpoints or running spectrum analysis.

Supported analysis metrics include `quant_error`, `loss_damage`,
`directional_hessian` / `directional_q`, `grad_dot_delta`, and
`hutchinson_trace`. For the small 30M model, start with a small number of
calibration batches to avoid GPU OOM:

```bash
mkdir -p exps/layerwise/compare
```

**Stage 1: analysis**

```bash
conda run -n qat python src/analysis/layerwise_runner.py \
  --analysis-path small \
  --metrics directional_hessian,grad_dot_delta,quant_error \
  --num-batches 1 \
  --out-json exps/layerwise/compare/analysis_hessian.json \
  --out-csv exps/layerwise/compare/analysis_hessian.csv \
  -- --model llama --model-size 30M \
     --dataset wikitext \
     --datasets-dir ./dataset \
     --w-bits 4 --a-bits 4 \
     --batch-size 2 --sequence-length 128 \
     --seed 0 --data-seed 1337
```

**Stage 2: bit allocation**

Hessian-based allocation (`directional_q` score):

```bash
conda run -n qat python src/analysis/layerwise_allocate.py \
  --analysis-json exps/layerwise/compare/analysis_hessian.json \
  --score directional_q \
  --target-avg-bits 4 \
  --bits 2,3,4,6,8 \
  --order omega_desc \
  --out-bit-config exps/layerwise/compare/bit_config_hessian.json \
  --out-csv exps/layerwise/compare/bit_config_hessian.csv
```

Quant-error-based allocation:

```bash
conda run -n qat python src/analysis/layerwise_runner.py \
  --analysis-path small \
  --metrics quant_error \
  --num-batches 1 \
  --out-json exps/layerwise/compare/analysis_quant.json \
  -- --model llama --model-size 30M \
     --dataset wikitext \
     --datasets-dir ./dataset \
     --w-bits 4 --a-bits 4 \
     --batch-size 2 --sequence-length 128

conda run -n qat python src/analysis/layerwise_allocate.py \
  --analysis-json exps/layerwise/compare/analysis_quant.json \
  --score quant_delta_l2 \
  --target-avg-bits 4 \
  --bits 2,3,4,6,8 \
  --out-bit-config exps/layerwise/compare/bit_config_quant.json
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

Layerwise Hessian allocation with WinQ:

```bash
conda run -n qat python src/main.py \
  --experiment-name winq_lw_hessian_w4 \
  --qat-baseline winq \
  --model llama --model-size 30M \
  --dataset wikitext \
  --datasets-dir ./dataset \
  --w-bits 4 --a-bits 4 \
  --batch-size 2 --acc-steps 4 --sequence-length 128 \
  --iterations 2000 --eval-interval 500 \
  --layerwise-bit-config exps/layerwise/compare/bit_config_hessian.json \
  --seed 0 --data-seed 1337
```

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

## Post-hoc QAT checkpoint dynamics

`src/analyze_qweight_checkpoint_dynamics.py` compares existing large-QAT
checkpoints without loading the model or modifying training. It reports latent
weight displacement, quantized-weight displacement, and discrete quantization
code changes, both with each checkpoint's learned clip values and with the
earlier checkpoint's clip values held fixed.

It also records `Q(W)-W` quantization error and distance from every latent
weight to its nearest quantization decision boundary. To keep outputs compact,
per-weight boundary distances are aggregated into global/per-layer mean and RMS
values plus fractions within `0.01`, `0.05`, and `0.1` times the row-wise
quantization scale `alpha`.

Submit the default late-stage STE analysis from the login node:

```bash
sbatch src/scripts/submit_qweight_checkpoint_dynamics.sh
```

Override the experiment and number of final adjacent checkpoint pairs as needed:

```bash
EXPERIMENT_DIR=./exps/large-llama-3-1b-cpjs-layer-l2-w2a16-gamma1.0 \
LAST_N_PAIRS=5 \
sbatch src/scripts/submit_qweight_checkpoint_dynamics.sh
```

For explicit checkpoints, invoke the Python script inside a compute job:

```bash
python src/analyze_qweight_checkpoint_dynamics.py \
  --experiment_dir ./exps/large-llama-3-1b-ste-w2 \
  --checkpoint_steps 60000,62000,64000,66000 \
  --device cpu \
  --plot
```

Outputs are written under
`EXPERIMENT_DIR/qweight_checkpoint_dynamics/`: `checkpoint_pairs.csv` contains
global metrics, `checkpoint_layers.csv` contains per-layer metrics, and the JSON
file contains both plus interpretation metadata. The key comparison is
`weight_relative_delta` versus `quantized_relative_delta`, together with
`fixed_clip_code_transition_rate`. A large fixed-clip transition rate while
latent `W` moves little supports the boundary-crossing hypothesis.
`quantization_error_relative_{a,b}` measures the relative quantization error,
while `normalized_boundary_distance_mean_{a,b}` and
`boundary_fraction_within_0p01_alpha_{a,b}` show how tightly latent weights
cluster around code-change thresholds.

Checkpoint endpoint comparisons cannot observe code changes that reverse before
the next checkpoint. Therefore `*_per_step_lower_bound` is only a lower bound,
not an estimate of the true per-step jump frequency; closely spaced existing
checkpoints give a stronger diagnostic.

For the W1/W2 central-boundary mechanism, one CPU job can compare all retained
checkpoints for W1, W2, and W4 sequentially:

```bash
sbatch src/submit/submit_central_code_flip_dynamics.sh
```

The same script can be invoked with `bash` inside an interactive Slurm
allocation. By default it discovers checkpoints from step 2000 through 18000;
set `CHECKPOINT_STEPS="2000 4000 6000"` to choose explicit endpoints. Results
are written to `results/central_code_flip_dynamics/EXPERIMENT/`.

`central_code_sign_flip_rate` measures endpoint sign changes in `Q(W)`, while
`zero_crossing_without_code_change_fraction` measures latent sign crossings
absorbed without a code change (especially the W4 zero bin).
`central_flip_quantized_delta_energy_per_weight` measures the physical
squared `Q(W)` jump contributed by central flips, and its `fixed_clip_` version
holds the earlier clip value fixed. `checkpoint_layer_groups.csv` summarizes
the mean, standard deviation, coefficient of variation, minimum, and maximum
across all layers, within each projection type, and within each transformer
block. It also reports the conditional central-flip rate for weights that start
within 0.01, 0.05, 0.1, or 0.5 quantization steps of zero and its enrichment
over the unconditional flip rate.

### Quantization bin-center distribution

`src/analyze_quantization_bin_distribution.py` produces the two-panel latent
weight/bin-center diagnostic for a large-QAT checkpoint. Because the quantizer
uses one scale per output row, the left histogram uses `W / alpha` and overlays
the corresponding normalized reconstruction levels. The right histogram uses
the signed residual `(Q(W) - W) / qstep`; values near zero are close to bin
centers. For non-saturated interior cells, values near `-0.5` or `0.5` are close
to code-change boundaries. The JSON near-boundary metrics use the exact decision
thresholds, including for saturated outer cells.

The analysis reads every matched weight one layer at a time. It writes a global
PNG, exact global/per-layer histogram CSVs, and a JSON summary with near-center
and near-boundary fractions. For a single layer, pass `INCLUDE_REGEX`; set
`PLOT_PER_LAYER=1` to additionally create one PNG per matched layer.

```bash
EXPERIMENT_NAME=large-llama-3-1b-ste-w4a16 \
CHECKPOINT_STEPS="2000 10000 18000" \
INCLUDE_REGEX='model.layers.2.mlp.down_proj$' \
sbatch src/submit/submit_quantization_bin_distribution.sh
```

Each checkpoint is written separately under
`RESULTS_ROOT/EXPERIMENT_NAME/checkpoint-STEP/`; `RESULTS_ROOT` defaults to
`./results/quantization_bin_distribution`.

The Python entry point can also be used inside an allocated compute job:

```bash
python src/analyze_quantization_bin_distribution.py \
  --checkpoint /path/to/checkpoint-20000 \
  --include_regex 'model.layers.2.mlp.down_proj$' \
  --plot_per_layer
```

### Adjacent-step jump diagnostic from a checkpoint

To test literal optimizer-step transitions, resume a full Trainer checkpoint
for a short window and sample each quantized layer after every optimizer step:

```bash
BASE_STEP=34000 EXTRA_STEPS=20 \
sbatch src/scripts/submit_large_ste_jump_tracking.sh
```

The submission file must be launched with `sbatch`, not `bash`. Directly
executing it as a shell script ignores all `#SBATCH` GPU requests and makes
multiple torchrun ranks collide on the same visible GPU; the script now rejects
that situation before model startup.

There are two launch surfaces:

- `submit_large_ste_jump_tracking.sh` is the strict four-GPU Slurm submission.
  It keeps batch size 12, gradient accumulation 2, world size 4, and restores
  the exact per-rank streaming cursor.
- `run_large_ste_jump_tracking_single_gpu.sh` runs inside an already allocated
  interactive one-GPU compute shell. It defaults to batch size 1 and gradient
  accumulation 1, restores model/optimizer/scheduler/rank-0 RNG, but deliberately
  uses new streaming batches because a four-rank cursor cannot be mapped exactly
  onto one rank.

Example interactive invocation:

```bash
BASE_STEP=34000 EXTRA_STEPS=20 \
bash src/scripts/run_large_ste_jump_tracking_single_gpu.sh
```

The source defaults to
`exps/large-llama-3-1b-ste-w2a2/checkpoint-${BASE_STEP}`. Override `A_BITS`,
`SOURCE_CHECKPOINT`, `SAMPLES_PER_LAYER`, or `INCLUDE_REGEX` in the environment
when needed. The source checkpoint must contain optimizer/scheduler state,
`streaming_state_complete.json`, and one `streaming_state_rank*.pt` per rank.
The diagnostic preserves the original `max_steps=240000` scheduler horizon and
uses a callback to stop after `EXTRA_STEPS`; changing Trainer `max_steps` to a
short horizon would change the cosine schedule. The updated trainer restores
the exact per-rank streaming cursor and token buffer, then internally disables
Trainer data replay to avoid advancing the restored stream twice.

Strict results default to
`exps/large-llama-3-1b-ste-w2a2-jumps-from${BASE_STEP}-strict/`; interactive
results include `single-gpu-bs${PER_DEVICE_BATCH_SIZE}-ga${GRADIENT_ACCUMULATION_STEPS}`
in the directory name.
The job also writes `qweight_jump_metrics.csv` and `qweight_jump_metrics.png`
after training finishes.
Important fields include:

- `transition_rate`: sampled adjacent-step quantization-code change rate;
- `fixed_alpha_transition_rate`: code changes after changing only W and holding
  the previous step's alpha fixed; compare it with
  `alpha_induced_code_disagreement_rate` to rule out scale-driven transitions;
- `transition_mean_abs_dw` and `transition_mean_abs_dq`;
- `transition_median_dq_over_dw`: median jump amplification on changed weights;
- `transition_median_dw_over_qstep`: latent movement divided by the fixed local
  quantization step (`alpha/2` for the repository's 2-bit quantizer);
- `transition_fraction_dw_lt_0p01_qstep` and its `0p1`/`1` variants;
- `transition_mean_prior_boundary_over_qstep`: pre-update boundary margin on
  weights whose code changes.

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
- `wandb/` run logs
- `__pycache__/` and `*.pyc`
- local dataset caches

Commit source under `src/analysis/`, integration changes in `src/main.py`,
`src/config/base.py`, `src/checkpoint_spectrum.py`, and README updates. Keep
large generated JSON/CSV, checkpoints, and plots local unless you intentionally
add a small checked-in example elsewhere.

## Large Models

The large path starts from Hugging Face decoder-LM checkpoints. It replaces
LLaMA/Qwen-style attention and MLP projection `nn.Linear` modules with WinQ QAT
linears. The large WinQ setting trains on FineWebEdu for a 20B-token target,
typically configured as 240K steps, over these presets:

| Preset | Hugging Face checkpoint |
| --- | --- |
| `llama-3-1b` | `meta-llama/Llama-3.2-1B` |
| `llama-3-3b` | `meta-llama/Llama-3.2-3B` |
| `qwen-3-1.7b` | `Qwen/Qwen3-1.7B` |
| `qwen-3-0.6b` | `Qwen/Qwen3-0.6B` |

Large-model STE supports activation fake quantization with an identity
straight-through gradient. The standard helper uses `W_BITS` and `A_BITS` and
writes to a distinct `large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}` directory:

```bash
W_BITS=2 A_BITS=2 bash src/scripts/large_standard_finewebedu_train.sh
```

Pass `--a_bits 16` when invoking `large_main.py` directly to retain the legacy
weight-only STE behavior.

```bash
torchrun --nnodes=1 --nproc_per_node=8 src/large_main.py \
  --model_preset llama-3-1b \
  --dataset_name HuggingFaceFW/fineweb-edu \
  --dataset_split train \
  --dataset_text_field text \
  --streaming True \
  --train_tokens 20000000000 \
  --max_steps 240000 \
  --output_dir ./exps/large-llama-3-1b-winq \
  --output_model_dir ./exps/large-llama-3-1b-winq/final \
  --do_train True --do_eval False \
  --bf16 True \
  --fp16 False \
  --model_max_length 2048 \
  --per_device_train_batch_size 8 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2e-5 \
  --weight_decay 0.0 \
  --warmup_ratio 0.0 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --report_to wandb \
  --wandb_project NN-quantization-large \
  --run_name large-llama-3-1b-finewebedu-winq-w2-bs64 \
  --save_strategy steps \
  --save_steps 2000 \
  --save_total_limit 3 \
  --auto_resume True \
  --tf32 False \
  --gradient_checkpointing False \
  --share_embedding True \
  --w_bits 2 \
  --qat_baseline winq \
  --winq_reinit_steps 200 \
  --winq_reinit_alpha 0.2 \
  --winq_reinit_checkpoint_count 10 \
  --winq_noise_sigma 0.0 \
  --winq_clip_noise_sigma 0.0 \
  --winq_noise_location none
```

Run the JacQuant-Base/Probe baseline through the provided Slurm script. It uses
the same launcher and weight interface as the STE/AQG submit scripts; W1.58A16
is the default, and `W=2` selects W2A16.
The four-GPU default uses per-device batch size 8 and gradient accumulation 2,
for a global batch size of 64:

```bash
W=2 sbatch src/submit/submit_llama_jacquant.sh
```

The optional positional arguments are `CHECKPOINT_ROOT W`, matching the other
LLaMA submit scripts. The training wrapper also exposes `JACQUANT_GROUP_SIZE`,
`JACQUANT_UPDATE_INTERVAL`, `JACQUANT_PROBE_SIGMA`, `JACQUANT_BETA`, and
`JACQUANT_EPS` as environment overrides. Submit-time overrides are preserved;
for example:

```bash
W=2 JACQUANT_GROUP_SIZE=32 JACQUANT_UPDATE_INTERVAL=200 \
  sbatch src/submit/submit_llama_jacquant.sh
```

This example uses global batch size 64 with 8 GPUs:
`per_device_train_batch_size=64/(8*1)=8`. For a different number of GPUs, either
adjust `per_device_train_batch_size` manually or use the helper script. To train
from an STE checkpoint, use:

```bash
NUM_GPUS=8 PER_DEVICE_BATCH_SIZE=8 SAVE_STEPS=2000 \
STE_CHECKPOINT_STEP=18000 bash src/scripts/large_winq_finewebedu_train.sh
```

The helper restores the STE model, optimizer, scheduler, RNG, and global step,
applies one interpolation `W <- alpha * W + (1 - alpha) * Q(W)`, and then
continues to `MAX_STEPS`. Override `STE_CHECKPOINT_PATH` to select a checkpoint
outside the default `exps/large-${MODEL_PRESET}-ste-w${W_BITS}a${A_BITS}/checkpoint-${STE_CHECKPOINT_STEP}`
location. If the WinQ output directory already contains a checkpoint, that
checkpoint takes precedence and startup interpolation is not repeated.

For a fresh STE-to-WinQ start, the source checkpoint is the pre-interpolation
baseline. The next 10 optimizer steps are saved consecutively as
`checkpoint-(START_STEP+1)` through `checkpoint-(START_STEP+10)`; afterward the
normal `--save_steps` schedule resumes. These 10 diagnostic checkpoints are
permanently retained in addition to `--save_total_limit`. The output directory's
`winq_reinitialization.json` records the source path, interpolation alpha,
planned checkpoint steps, and the steps successfully saved. On auto-resume,
the remaining early checkpoints are still captured without repeating the
interpolation. Set `WINQ_REINIT_CHECKPOINT_COUNT=0` in the helper environment,
or `--winq_reinit_checkpoint_count 0` directly, to disable this behavior.

After training, run the WikiText2 and QA benchmark evaluation separately.
Pass a checkpoint directory to evaluate an intermediate checkpoint:

```bash
bash src/scripts/large_winq_downstream_eval.sh \
  ./exps/large-llama-3-1b-winq-w2/checkpoint-32000
```

For large-model CAGE, keep the same large entrypoint and switch to:

```bash
--qat_baseline cage --cage_lambda 0.1 --cage_silence_ratio 0.9
```

### Full QuEST on `large_main.py`

The large QuEST path applies the official `HalfHadamardTrustQuantizer`
mathematics to the weights and, for A1--A8, the activations of each
attention/MLP projection. A16 keeps activations unquantized in BF16/FP16 but
still rotates them into the weight quantizer's Hadamard basis, and therefore
performs weight-only QuEST QAT. The repository uses the fast Hadamard CUDA
extension instead of materializing the official reference implementation's
dense block-diagonal matrix. It is fake-quantized training: the quantized
operands use QuEST forward values and trust gradients, while the low-bit
`gemm-quest` inference kernel is not used by the Hugging Face trainer.

Submit the W2A16 Llama-3.2-1B setting (4 B200 GPUs, effective batch size 96):

```bash
sbatch src/scripts/submit_large_quest.sh
```

The standard cluster submit wrapper also accepts effective W1.58. It maps the
three-level weight quantizer to the repository's internal `w_bits=0` encoding:

```bash
W=1.58 sbatch src/submit/submit_llama_quest.sh
```

The submission script calls `src/scripts/large_quest_finewebedu_train.sh` and
writes to `exps/large-llama-3-1b-quest-w2a16`. Override `W_BITS`, `A_BITS`, or
`QUEST_HADAMARD_BLOCK_SIZE` through the helper environment when needed. The
default block size of 128 matches the official QuEST training setup.

Evaluate a final QuEST checkpoint with the same W/A construction:

```bash
conda run -n qat python src/large_eval.py \
  --checkpoint_dir ./exps/large-llama-3-1b-quest-w2a16/final \
  --model_preset llama-3-1b \
  --w_bits 2 \
  --a_bits 16 \
  --qat_baseline quest \
  --bf16 True \
  --output_path ./exps/large-llama-3-1b-quest-w2a16/downstream_eval_results.json
```

For checkpoints produced by this code, `large_eval.py` infers the base model,
weight and activation bits, QAT baseline, block size, and trust overrides from
`large_run_config.json`; the explicit arguments above are optional overrides.

After training, evaluate the quantized model on WikiText2 and the eight QA
tasks ARC-easy, ARC-challenge, BoolQ, PIQA, SIQA, HellaSwag, OBQA, and
WinoGrande:

```bash
conda run -n qat python src/large_eval.py \
  --checkpoint_dir ./exps/large-llama-3-1b-winq-w2/checkpoint-32000 \
  --bf16 True \
  --output_path ./exps/large-llama-3-1b-winq-w2/checkpoint-32000/benchmark_eval_results.json
```

No JSONL corpus is required for this benchmark path.
`lm-evaluation-harness` loads WikiText2, ARC-easy, ARC-challenge, BoolQ, PIQA,
SIQA, HellaSwag, OBQA, and WinoGrande through the configured Hugging Face
dataset cache. The evaluator prints WikiText2 perplexity, each QA task's
accuracy, and the unweighted mean QA `test_accuracy`. It prefers `acc_norm`
when a task defines it and otherwise uses `acc`. Tasks are evaluated
sequentially with one shared model instance so lm-eval does not retain the
request objects for all nine benchmarks in host memory at the same time.

The repository overrides lm-eval's built-in WikiText task with
`src/lm_eval_tasks/wikitext/wikitext.yaml`. It loads the official
`Salesforce/wikitext` `wikitext-2-raw-v1` split and reconstructs document-level
pages before computing word perplexity. This avoids the unavailable
`EleutherAI/wikitext_document_level` loader while preserving the benchmark's
document-level evaluation. It also overrides the built-in `social_iqa` task
with `src/lm_eval_tasks/siqa/siqa.yaml`, using the Parquet-compatible
`baber/social_i_qa` mirror. The original prompt, answer choices, label mapping,
and validation split are unchanged; this avoids the unsupported dataset
loading script in `allenai/social_i_qa` when using `datasets>=4`.

W&B is used to record the resulting metrics, rather than as the standard
source for these datasets. Download the benchmark repositories once on the CPU
partition:

```bash
sbatch src/scripts/submit_download_benchmark_datasets.sh
```

After that job succeeds, submit the evaluation as a one-GPU Slurm job. By
default it reads experiment directory names from `src/scripts/test_exps.txt`,
selects the last three complete numeric checkpoints in each directory, and
evaluates all nine tasks for every selected checkpoint:

```bash
sbatch src/submit/submit_large_benchmark_eval.sh
```

The evaluation submit script uses the same `rtx-batch` single-GPU Slurm setup
as the repository's other checkpoint-analysis jobs. It performs a PyTorch CUDA
initialization check before loading the checkpoint, so a CUDA context problem
fails immediately instead of after the model has been loaded into host memory.

To run the same workflow interactively, first enter a single-GPU Slurm compute
shell and then use the interactive wrapper:

```bash
salloc --partition=rtx-batch --nodes=1 --gpus=1 \
  --cpus-per-task=8 --mem=64G --time=08:00:00
srun --pty bash
bash src/scripts/run_large_benchmark_eval_interactive.sh
```

The wrapper delegates to `src/submit/submit_large_benchmark_eval.sh`, so it
uses the same experiment list, last-three selection, completed-result reuse,
mean/std aggregation, result paths, and W&B settings. Environment overrides
such as `EVAL_BATCH_SIZE=32`, `LOG_TO_WANDB=False`, or an alternative
`EXPERIMENT_LIST_FILE` are supported.

An eligible checkpoint has a numeric `checkpoint-STEP` directory, model
weights, and `trainer_state.json`. Experiments with fewer than three eligible
checkpoints are skipped. Blank lines and `#` comments are allowed in the list
file. Override `CHECKPOINT_ROOT`, `EXPERIMENT_LIST_FILE`, `EXPERIMENT_NAMES`,
`LAST_N_CHECKPOINTS`, `SKIP_EXISTING`, `TASKS`, `EVAL_BATCH_SIZE`, `MAX_LENGTH`,
`BOOTSTRAP_ITERS`, `WANDB_PROJECT`, `WANDB_ENTITY`, and
`WANDB_RUN_NAME_SUFFIX` in the submit script. The defaults are
`LAST_N_CHECKPOINTS=3`, `EVAL_BATCH_SIZE=16`, and `MAX_LENGTH=2048`.
`BOOTSTRAP_ITERS=0` is used because the reported perplexity and accuracy do not
require per-task standard-error estimation. To restrict evaluation to selected
experiments:

```bash
EXPERIMENT_NAMES="large-llama-3-1b-ste-w1a16 large-llama-3-1b-ste-w2a16" \
WANDB_PROJECT=NN-quantization-large \
sbatch src/submit/submit_large_benchmark_eval.sh
```

Each checkpoint result is stored under
`results/benchmark_eval/EXPERIMENT/checkpoint-STEP/`. For each experiment,
`last-3-summary.json` reports all three values plus their mean and population
standard deviation (`ddof=0`) for WikiText2 perplexity, QA mean
`test_accuracy`, and every QA task's accuracy. Here `test_accuracy` is first
computed as the unweighted mean of the eight QA tasks at each checkpoint; its
reported standard deviation is then computed across the three checkpoint-level
values. The collection files
`results/benchmark_eval/last-3-selected-experiments.{json,csv}` contain one row
per selected experiment.

The script defaults to `LOG_TO_WANDB=True`; set it to `False` for local-only
results. W&B receives one aggregate run per experiment with
`eval/perplexity_{mean,std}`, `eval/test_accuracy_{mean,std}`, and
`eval/<task>/accuracy_{mean,std}`. Individual checkpoint evaluations are not
logged as separate W&B runs.

The download job stores all benchmark repositories in
`/work/neu/p2026_0084_neu/dataset/.hf_cache` and writes the completion marker
`.benchmark-eval-complete`. The GPU evaluation job requires that marker and
sets `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`, so it never depends on Hub
access. The two jobs can also be chained:

```bash
DOWNLOAD_JOB=$(sbatch --parsable src/scripts/submit_download_benchmark_datasets.sh)
sbatch --dependency="afterok:${DOWNLOAD_JOB}" \
  src/submit/submit_large_benchmark_eval.sh
```

For local debugging, the large trainer still accepts JSONL files containing one
`{"text": "..."}` record per line through `--train_jsonl` and optional
`--eval_jsonl`.

To load a large-model QAT checkpoint and evaluate causal-LM test perplexity
and next-token top-1 test accuracy, run:

```bash
bash src/scripts/large_checkpoint_test_eval.sh \
  ./exps/large-llama-3-1b-winq-w2/checkpoint-32000 \
  /path/to/test.jsonl
```

The evaluator reads the base model, quantization bit width, and QAT baseline
from the nearest `large_run_config.json`. If the test JSONL argument is
omitted, it reuses the saved `eval_jsonl`, or reconstructs the saved held-out
evaluation prefix. Results are printed and written to
`CHECKPOINT_DIR/test_eval_results.json`. An explicit Hugging Face test split
can also be used:

```bash
python src/large_test_eval.py \
  --checkpoint_dir ./exps/large-llama-3-1b-winq-w2/checkpoint-32000 \
  --dataset_name Salesforce/wikitext \
  --dataset_config_name wikitext-103-raw-v1 \
  --dataset_split test \
  --dataset_text_field text
```
