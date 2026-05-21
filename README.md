# NN-quantization QAT

This repository has two QAT training paths and one shared algorithm layer.
The small-model path is centered on QuEST. The large-model path uses Hugging
Face LLaMA checkpoints, WinQ weight QAT linears, JSONL text packing, and the
`Trainer` loop. QuEST's `gemm-quest` kernels are intentionally not included.

```text
src/algorithms/       shared CAGE correction and WinQ reinitialization
src/main.py           QuEST-style small GPT/LLaMA training entrypoint
src/large_main.py     Hugging Face large LLaMA QAT entrypoint
src/models/           small-model QuEST models and quantizers
src/large_qat/        large-model JSONL data, Trainer callback, HF adapters
```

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
  --w-quant HadamardTrustQuantizer --w-quant-kwargs '{"bits": 4}' \
  --a-quant HadamardTrustQuantizer --a-quant-kwargs '{"bits": 4}'
```

Small-model architecture presets mirror CAGE's structural sizes:
`30M`, `50M`, `100M`, `200M`, `430M`, `800M`, `1700M`, and `3200M`.
When `--model-size` is present it sets `n_layer`, `n_embd`, and `n_head`.
Omit it to use custom architecture flags.

```bash
conda run -n qat python src/main.py \
  --model llama --model-size 30M \
  --w-quant HadamardTrustQuantizer --w-quant-kwargs '{"bits": 4}' \
  --a-quant HadamardTrustQuantizer --a-quant-kwargs '{"bits": 4}'
```

For standard STE:

```bash
conda run -n qat python src/main.py \
  --qat-baseline ste \
  --model base \
  --n-layer 4 --n-head 4 --n-embd 256 \
  --w-quant STEQuantizer --w-quant-kwargs '{"bits": 4}' \
  --a-quant STEQuantizer --a-quant-kwargs '{"bits": 4}'
```

For CAGE:

```bash
conda run -n qat python src/main.py \
  --qat-baseline cage \
  --cage-lambda 0.1 --cage-silence-ratio 0.9 \
  --w-quant ClipQuantizer --w-quant-kwargs '{"bits": 4}' \
  --a-quant ClipQuantizer --a-quant-kwargs '{"bits": 4}'
```

For WinQ-style small-model training with optional small-model weight noise:

```bash
conda run -n qat python src/main.py \
  --qat-baseline winq \
  --winq-reinit-steps 100 --winq-reinit-alpha 0.2 \
  --winq-noise-sigma 1e-3 --winq-noise-location pre \
  --w-quant LSQPlusWeightQuantizer --w-quant-kwargs '{"bits": 4}' \
  --a-quant NoQuantizer
```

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
