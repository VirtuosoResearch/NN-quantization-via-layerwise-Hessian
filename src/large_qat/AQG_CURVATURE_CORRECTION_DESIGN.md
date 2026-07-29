# Modular AQG and Curvature-Corrected QAT Design

## Status and scope

This document describes a proposed modular design for combining a first-order
quantization surrogate with a second-order curvature correction. It is a design
document, not a description of functionality that is already enabled.

The repository implements Analytic Quantized Gradient (AQG) as a first-order
surrogate Jacobian for hard weight quantization. The standalone implementation
in `src/algorithms/curvature_correction.py` adds a non-mutating AdamW proposal,
an explicit quantized-weight-space Hessian-vector product (HVP), and the
predictor-corrector update described below. It is intentionally not wired into
the existing trainer or algorithm controller, so the current
`--qat_baseline aqg` path still runs AQG without curvature correction unless a
custom training loop explicitly calls the module.

The main design decision is to keep the following two components separate:

1. a first-order gradient estimator, such as the straight-through estimator
   (STE) or AQG; and
2. a curvature module that evaluates and corrects the finite quantized update.

With this separation, the curvature module can be evaluated with either STE or
AQG. If a published method defines a particular combination, replacing its
first-order estimator should be reported as an ablation or algorithm variant,
not as the unchanged original method.

## 1. Notation

Let

- \(\theta\) denote the latent quantization parameters, including latent weights
  \(w\) and, when enabled, learned scales \(\alpha\);
- \(q = Q(\theta)\) denote the hard-quantized weights used by the forward pass;
- \(L(q)\) denote the minibatch loss as a function of quantized weights;
- \(g_q = \nabla_q L(q)\) denote the loss gradient in quantized-weight space;
- \(J_s(\theta)\) denote a surrogate Jacobian for the hard quantizer;
- \(H_q = \nabla_q^2 L(q)\) denote the Hessian in quantized-weight space; and
- \(\Delta q\) denote the actual change in hard-quantized weights produced by a
  candidate optimizer update.

The forward pass always uses the hard value \(Q(\theta)\). Only the backward
rule changes between STE and AQG.

## 2. First-order gradient module

The first-order module maps the quantized-weight gradient back to the latent
parameters:

\[
g_\theta^{(0)} = J_s(\theta)^\top g_q.
\]

### 2.1 STE option

For STE, \(J_s\) is the repository's straight-through surrogate. Within its
active range, the latent-weight response is approximately the identity; outside
that range, the response may be zero according to the selected quantizer.

### 2.2 AQG option

For AQG, \(J_s\) is the analytic Jacobian of a Gaussian-smoothed hard
quantizer. For a normalized weight \(u=w/\alpha\), reconstruction-level spacing
\(\delta\), decision boundaries \(b_j\), and smoothing ratio \(r\), define

\[
z_j = \frac{u-b_j}{r\delta}.
\]

The latent-weight response used by the repository is

\[
R_w(u) = \frac{1}{r}\sum_j \phi(z_j),
\]

where \(\phi\) is the standard Gaussian probability density. The AQG backward
rule multiplies the upstream quantized-weight gradient by this response. The
learned-scale response additionally uses the Gaussian cumulative distribution
function.

AQG therefore approximates the Jacobian of the hard quantizer. It does not
approximate \(H_q\), and it does not itself provide a curvature correction.

## 3. Why a separate curvature module is useful

A first-order estimator proposes a direction, but it does not fully predict the
loss change caused by a finite quantized update. Let a non-mutating optimizer
proposal produce \(\widehat\theta\), and define

\[
\Delta q = Q(\widehat\theta)-Q(\theta).
\]

The first-order prediction is

\[
\Delta L_{\mathrm{first}} = g_q^\top \Delta q.
\]

For a finite update, Taylor's theorem gives

\[
L(q+\Delta q)-L(q)
=
g_q^\top\Delta q
+
\int_0^1 (1-t)\,
\Delta q^\top H_q(q+t\Delta q)\Delta q\,dt.
\]

The second term is the curvature contribution omitted by a purely first-order
decision. If the loss is locally quadratic, or if the update is sufficiently
small, it can be approximated at the starting point by

\[
\Delta L_{\mathrm{curv}}
\approx
\frac{1}{2}\Delta q^\top H_q(q)\Delta q.
\]

One HVP,

\[
v = H_q(q)\Delta q,
\]

provides both the vector correction \(v\) and the scalar quadratic form
\(\Delta q^\top v\). No explicit Hessian matrix should be materialized.

## 4. Recommended predictor-corrector training step

The proposed integration uses a standard predictor-corrector structure.

### 4.1 Predictor

1. Run the hard-quantized forward pass and compute \(g_q\).
2. Select STE or AQG and compute
   \(g_\theta^{(0)}=J_s^\top g_q\).
3. Use the current AdamW parameters and optimizer state to construct a
   non-mutating candidate \(\widehat\theta\). Do not advance the real optimizer
   state during this proposal.
4. Quantize the candidate and compute the actual displacement
   \(\Delta q=Q(\widehat\theta)-Q(\theta)\).

The displacement must be measured after hard quantization. The latent update
\(\widehat\theta-\theta\) is not a substitute because it does not identify which
quantization boundaries were crossed.

### 4.2 Curvature evaluation

On a curvature-refresh step, retain the first-order graph and compute

\[
v=H_q\Delta q.
\]

The local quadratic prediction of the candidate's loss change is

\[
\widehat{\Delta L}
=
g_q^\top\Delta q
+
\frac{1}{2}\Delta q^\top v.
\]

This scalar should be logged even if the initial implementation does not use it
to alter the update. It directly measures whether curvature reverses an update
that appears favorable under the first-order term.

### 4.3 Corrector

Under the local-quadratic approximation, the average quantized-weight gradient
along the candidate segment is

\[
\bar g_q
\approx
g_q + \frac{1}{2}H_q\Delta q
=
g_q + \frac{1}{2}v.
\]

Map this corrected gradient through the same first-order surrogate selected for
the predictor:

\[
g_\theta^{(1)} = J_s(\theta)^\top\bar g_q.
\]

Finally, discard the non-mutating proposal and perform one real optimizer step
from the original parameters and optimizer state using \(g_\theta^{(1)}\).

This is a single predictor-corrector iteration. Repeating the proposal and HVP
until convergence would be substantially more expensive and is not required
for the initial implementation.

## 5. Alternative use: proposal acceptance and backtracking

The scalar prediction \(\widehat{\Delta L}\) can also drive a standard
acceptance or backtracking policy instead of modifying the gradient vector.
For example, reject or shrink a candidate when its predicted loss change is
positive even though its first-order term is negative.

This policy is useful as a separate experiment, but it must not be mixed with
the predictor-corrector rule without an explicit ablation. Gradient correction
and proposal acceptance answer different questions and can have different
optimizer-state semantics.

## 6. STE and AQG compatibility

The curvature module is independent of the first-order estimator when curvature
is defined in quantized-weight space:

\[
H_q=\nabla_q^2L(q).
\]

The first-order estimator affects the candidate proposal and therefore affects
\(\Delta q\), but the definition of \(H_q\) does not change. This supports all
four experiments:

1. STE without curvature correction;
2. AQG without curvature correction;
3. STE with curvature correction; and
4. AQG with curvature correction.

The same statement is not true if the implementation computes a surrogate
Hessian directly in latent-parameter space. A latent-space Hessian depends on
the selected surrogate backward rule, so an STE surrogate Hessian and an AQG
surrogate Hessian are different mathematical objects. For modular comparisons,
the curvature module should therefore use quantized-weight-space HVPs and apply
STE or AQG only when mapping gradients back to latent parameters.

## 7. Learned scales

Learned scales influence \(q\) and must be included in the non-mutating AdamW
proposal. Candidate quantization must use both the proposed latent weights and
the proposed scales.

The corrected quantized-weight gradient is mapped to latent weights and scales
through the selected surrogate Jacobian:

- STE uses the existing STE weight and scale responses;
- AQG uses its analytic Gaussian weight and scale responses.

Disabling `aqg_analytic_scale_response` freezes the learned scales and is only a
cost ablation. It should not be treated as the complete AQG configuration.

## 8. Periodic HVP updates

Computing an HVP every optimizer step is expensive. A periodic implementation
may compute the correction only every \(K\) steps. The following cases must be
reported separately:

- **refresh steps:** construct a proposal, compute \(\Delta q\), retain the
  graph, and compute an HVP;
- **non-refresh steps without reuse:** apply only the selected first-order
  estimator; or
- **non-refresh steps with reuse:** reuse stored curvature information under an
  explicitly defined approximation.

Reusing a previous model-sized HVP reduces average computation but requires
model-sized state and introduces staleness. Reusing only scalar or groupwise
quadratic-form statistics is cheaper, but it cannot reproduce the vector
corrector \(g_q+\tfrac12H_q\Delta q\).

## 9. Distributed and optimizer requirements

An implementation should satisfy the following requirements:

1. The AdamW proposal must reproduce the real optimizer's parameter groups,
   moments, bias correction, weight decay, and step count without mutation.
2. The real optimizer and scheduler must advance exactly once per committed
   training step.
3. Candidate quantization must be deterministic for a fixed model state and
   minibatch.
4. The HVP direction must use the same parameter ordering on every distributed
   rank.
5. Gradient accumulation semantics must be defined explicitly. The proposal and
   curvature correction should normally be constructed after the accumulated
   gradient is complete.
6. Mixed-precision HVPs require validation. FP32 HVP accumulation is preferred
   when BF16 double backward is numerically unreliable.

## 10. Required diagnostics

Each curvature-refresh step should record at least

- \(\|\Delta q\|_2\) and the fraction of quantized weights that changed code;
- the first-order term \(g_q^\top\Delta q\);
- the quadratic term \(\tfrac12\Delta q^\top H_q\Delta q\);
- the predicted total change \(\widehat{\Delta L}\);
- \(\|H_q\Delta q\|_2\);
- the cosine similarity between \(g_q\) and the corrected gradient \(\bar g_q\);
- wall-clock time and peak memory for refresh and non-refresh steps; and
- per-layer summaries when full-model logging is too large.

For small models or sampled layers, compare the local-Hessian approximation
against both the observed loss difference and a path-averaged HVP integration.
The starting-point HVP is exact only for a locally quadratic loss or an
infinitesimal displacement.

## 11. Experimental matrix

The minimum controlled comparison is

| First-order estimator | Curvature correction | Purpose |
| --- | --- | --- |
| STE | disabled | Standard first-order baseline |
| AQG | disabled | Isolate the Gaussian-smoothed quantizer Jacobian |
| STE | enabled | Isolate curvature correction with STE proposals |
| AQG | enabled | Measure whether AQG and curvature correction are complementary |

All four runs should share the same initialization, data order, optimizer,
learning-rate schedule, quantization grid, and training-token budget. Report
quality, convergence, code-change statistics, throughput, and peak memory.

Additional ablations should vary the HVP refresh interval, local versus
path-averaged curvature, scale-response handling, and full-model versus
layerwise or groupwise curvature.

## 12. Repository integration points

The existing implementation already provides the first-order AQG component in
`src/large_qat/models/utils_quant.py`. Training configuration is propagated in
`src/large_qat/train.py`, and algorithm-specific optimizer hooks are managed by
`src/algorithms/controller.py`.

A complete trainer integration still needs

1. construction of a deterministic loss closure for the current minibatch;
2. an explicit call after unscaled backward (and after predictor-gradient
   clipping when clipping is enabled), followed by clipping of the corrected
   gradient;
3. checkpoint plumbing for the module's refresh-step state; and
4. experiment configuration and metric logging.

The standalone module already provides the non-mutating AdamW proposal,
explicit quantized-weight substitution, q-space HVP, predictor-corrector
gradient, periodic refresh, distributed averaging, and isolated STE/AQG tests.

Until those components are present, `--qat_baseline aqg` should continue to mean
AQG first-order training without curvature correction.
