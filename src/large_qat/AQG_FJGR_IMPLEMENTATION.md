# AQG/FJGR implementation and cost notes

This repository exposes the lightweight response-correction ablation as
`--qat_baseline aqg`. Its forward pass is unchanged from STE. Its backward pass
uses the analytic Jacobian of the Gaussian-smoothed hard quantizer for both the
latent weight and the learned row-wise scale.

The initial experiment uses a fixed smoothing width:

```text
sigma = aqg_sigma_step_ratio * quantization_level_spacing
```

The default ratio is `0.25`. Gaussian boundary contributions are truncated at
six standard deviations. W1/W1.58/W2 therefore evaluate every decision
boundary. W3/W4 evaluate only boundaries inside the local truncation window,
so their backward cost does not grow linearly with the total number of levels.

## Cost-critical operations

AQG evaluates `exp` for the weight response and `erf` for the learned-scale
response at each locally relevant decision boundary. These elementwise
transcendental operations touch every quantized weight during every backward
pass. Boundary distances are evaluated in FP32 because the learned row-wise
scales are FP32; the model-sized FP32 temporaries contribute to peak memory.
For the default width, the number of evaluated boundaries is:

| Setting | Boundaries evaluated per weight |
| --- | ---: |
| W1 | 1 |
| W1.58 (ternary) | 2 |
| W2 | 3 |
| W3/W4 | at most 5 |

`--aqg_analytic_scale_response False` omits `erf` and freezes learned scales.
This is a cost ablation, not the complete AQG update.

For backward-variable ablations, use `--aqg_weight_backward ste|aqg` and
`--aqg_scale_backward ste|aqg`. The legacy
`--aqg_analytic_scale_response False` behavior remains available and maps to
`--aqg_scale_backward frozen` when the new scale option is omitted.

The complete FJGR variant is not enabled in the 1B training path yet. An exact
implementation needs all of the following in addition to AQG:

1. a non-mutating AdamW proposal;
2. another quantization of every proposed latent weight to form the candidate
   quantized displacement;
3. retention of the first-order graph;
4. one Hessian-vector product on refresh steps.

The extra quantization is linear in the number of quantized parameters and is
usually memory-bandwidth bound. The HVP is the dominant cost: it adds roughly
another backward-scale automatic-differentiation pass on refresh steps and
requires the first-order graph to remain resident. Periodic HVP reduces average
time but does not reduce peak memory on refresh steps. Reusing an old HVP also
requires model-sized curvature state unless it is sampled or reduced per group.

The recommended experiment order is therefore:

```text
STE -> AQG without analytic scale response (cost ablation)
    -> full AQG -> periodic FJGR on a smaller model
```

Run full Llama training with:

```bash
W=1.58 sbatch src/submit/submit_llama_aqg.sh
```

It runs `src/test_aqg.py` on the compute node before training, then uses the
project's full 240,000-step schedule. Checkpoints are written every 2,000 steps,
and repeated 24-hour allocations automatically resume the optimizer, scheduler,
and streaming-data cursor.

Set `MAX_STEPS=20` explicitly for matched cost controls:

```bash
QAT_BASELINE=ste MAX_STEPS=20 W=1.58 sbatch --job-name=ste-cost src/submit/submit_llama_aqg.sh
AQG_ANALYTIC_SCALE_RESPONSE=False MAX_STEPS=20 W=1.58 sbatch --job-name=aqg-no-scale src/submit/submit_llama_aqg.sh
```

For a short trial, the script disables checkpoint/final-model writes, enables
Trainer GPU-memory metrics, and includes the Slurm job id in the output path so
it cannot overwrite or contaminate the full training state.
