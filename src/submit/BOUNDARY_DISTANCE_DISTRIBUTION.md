# Static boundary-distance distribution

This analysis compares trained STE and AQG checkpoints using only their saved
latent weights and learned row-wise quantization scales. It does not execute a
forward pass, backward pass, optimizer step, or additional training.

For every quantized coordinate it computes

```text
u[t,i] = W[t,i] / alpha[t,row(i)]
d[t,i] = min_j |u[t,i] - m_j|,
```

where `m_j` are the finite code-change decision boundaries of the checkpoint's
hard quantizer. The report contains the coordinate count, coordinate fraction,
cumulative fraction, mean distance, and RMS distance in each left-closed bin.
All coordinates are scanned exactly, one layer at a time.

The default histogram uses width-0.1 bins from `[0,0.1)` through
`[0.9,1.0)`. The final `[1.0,inf)` overflow bin retains latent outliers
instead of silently dropping them.

From the login node, request and enter an Interactive GPU allocation:

```bash
salloc --partition=rtx-batch --nodes=1 --gpus=1 --cpus-per-task=8 --mem=64G --time=02:00:00
srun --pty bash
```

On the allocated node, run:

```bash
cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian
CHECKPOINT_STEPS="40000" \
bash src/submit/run_boundary_distance_distribution_interactive.sh
```

The default run compares only W1 STE/AQG checkpoints. `RUNS` can select other
trained experiments using entries of the form
`LABEL|EXPERIMENT_DIRECTORY|W_BITS|QUANTIZER`:

```bash
RUNS="STE|large-llama-3-1b-ste-w1a16|1|lsq AQG|large-llama-3-1b-aqg-w1a16-sigma0.25-scaleTrue|1|lsq" \
CHECKPOINT_STEPS="20000 40000" \
RESULTS_ROOT=./results/static_boundary_distance_w1 \
bash src/submit/run_boundary_distance_distribution_interactive.sh
```

The comparison CSV and plot are written under `RESULTS_ROOT/comparison/`.
Set `DISTANCE_EDGES` to change the bins and use a new `RESULTS_ROOT` when doing
so. `INCLUDE_REGEX` and `EXCLUDE_REGEX` restrict the analyzed module names.
