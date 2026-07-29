# LLaMA AQG backward and Gaussian-width ablations

Both experiment families use W1 LLaMA-3-1B and restore the complete training
state from the W1 STE `checkpoint-40000`. They retain the
existing FineWeb-Edu schedule, effective batch size 64, 2e-5 cosine learning
rate, 2,048-token context, checkpoint interval 2,000, and final step 240,000.

## Backward configurations

The four-task W1 array contains these configurations:

| `weight_backward` | `scale_backward` | Meaning |
| --- | --- | --- |
| `ste` | `ste` | STE for both variables |
| `aqg` | `ste` | AQG surrogate for latent weights only |
| `ste` | `aqg` | AQG surrogate for learned scales only |
| `aqg` | `aqg` | AQG surrogate for both variables |

Submit the training array. Because the existing 24-hour allocation is shorter
than the full schedule, resubmit the same array until every task has reached
checkpoint 240,000; each task resumes from its own latest checkpoint. Then
submit evaluation and its dependent summary:

```bash
sbatch src/submit/submit_llama_aqg_backward_ablation_from_ste40k.sh
backward_eval_job=$(sbatch --parsable src/submit/submit_llama_aqg_backward_ablation_eval.sh)
FAMILY=backward sbatch --dependency=afterok:${backward_eval_job} src/submit/submit_llama_aqg_ablation_summary.sh
```

If an evaluation array reaches its 24-hour limit, resubmit it; completed
benchmark and alignment measurements are reused.

The fixed default width is `sigma/level_spacing=0.25`; override
`AQG_SIGMA_STEP_RATIO` consistently for both training and evaluation.

## Gaussian smoothing width

The five-task W1 array uses
`0.10 0.15 0.25 0.35 0.50`. Every run uses AQG for both latent weights and
learned scales.

```bash
sbatch src/submit/submit_llama_aqg_sigma_sweep_from_ste40k.sh
sigma_eval_job=$(sbatch --parsable src/submit/submit_llama_aqg_sigma_sweep_eval.sh)
FAMILY=sigma sbatch --dependency=afterok:${sigma_eval_job} src/submit/submit_llama_aqg_ablation_summary.sh
```

When changing `SIGMA_VALUES`, pass the same value to training and evaluation
and override the Slurm array range to `0-(N-1)`.

Evaluation uses the final checkpoint for WikiText2 perplexity and the mean
accuracy over ARC-Easy, ARC-Challenge, BoolQ, PIQA, Social-IQA, HellaSwag,
OpenBookQA, and WinoGrande. It samples alignment gaps at steps 60k, 100k,
140k, 180k, and 220k, with
`A_t=(D_Q-D_sur)/(|D_Q|+|D_sur|)`. The summary CSV reports the last logged
training loss and the mean absolute alignment gap over those checkpoints.
