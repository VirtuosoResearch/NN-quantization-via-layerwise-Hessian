# Large-model quantization-aware training

This anonymous repository contains the large-model quantization-aware training
(QAT) implementation. It supports two surrogate-gradient algorithms:

- `ste`: straight-through estimator.
- `bagrad`: the Gaussian-smoothed quantizer-gradient method.

The hard forward quantization functions are shared by both algorithms. W0 and
W2 use the stretched-elastic quantizer; other supported bit widths use the LSQ
extension. Activation quantization uses a per-token symmetric STE quantizer and
is disabled when `--a_bits 16` is selected.

## Installation

Install dependencies in a Python environment with a compatible CUDA build:

```bash
python -m pip install -r requirements.txt
```

## Training

Run all commands from the repository root. The entry point is a Python file;
there are no cluster submission scripts in this repository.

STE example:

```bash
python src/large_main.py \
  --model_preset llama-3-1b \
  --dataset_name HuggingFaceFW/fineweb-edu \
  --dataset_config_name sample-10BT \
  --output_dir outputs/llama-3-1b-ste-w4 \
  --do_train \
  --qat_algorithm ste \
  --w_bits 4 \
  --a_bits 16 \
  --bf16 True \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_steps 1000 \
  --save_steps 100
```

BAGrad example:

```bash
python src/large_main.py \
  --model_preset llama-3-1b \
  --dataset_name HuggingFaceFW/fineweb-edu \
  --dataset_config_name sample-10BT \
  --output_dir outputs/llama-3-1b-bagrad-w4 \
  --do_train \
  --qat_algorithm bagrad \
  --bagrad_sigma_step_ratio 0.25 \
  --bagrad_gaussian_truncation 6.0 \
  --w_bits 4 \
  --a_bits 16 \
  --bf16 True \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --max_steps 1000 \
  --save_steps 100
```

Use `--input_model_name_or_path` instead of `--model_preset` for another
decoder-only Hugging Face model. Local JSONL training data is supported through
`--train_jsonl`; each record must contain a `text` field.

Training resumes from the latest checkpoint in `--output_dir` by default. Use
`--auto_resume False` to disable this behavior or
`--resume_from_checkpoint_path PATH` to select a checkpoint explicitly.

## Repository layout

```text
src/large_main.py                 Python training entry point
src/large_qat/args.py             command-line arguments
src/large_qat/data.py             JSONL and Hugging Face dataset loading
src/large_qat/models/             quantization functions and HF linear replacement
src/large_qat/quantization_scheme.py  weight-quantizer selection
src/large_qat/train.py            Trainer-based large-model QAT loop
```
