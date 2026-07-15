cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

export HF_HOME=/work/neu/p2026_0084_neu/dataset/.hf_cache
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}"

python src/large_main.py \
  --model_preset qwen-3-0.6b \
  --dataset_name HuggingFaceFW/fineweb-edu \
  --dataset_split train \
  --dataset_text_field text \
  --streaming True \
  --train_tokens 2048 \
  --max_steps 3 \
  --output_dir ./tmp/smoke-qwen-0.6b-cpjs \
  --output_model_dir ./tmp/smoke-qwen-0.6b-cpjs/final \
  --cache_dir "${HF_HOME}" \
  --do_train True \
  --do_eval False \
  --bf16 True \
  --fp16 False \
  --model_max_length 512 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2e-5 \
  --weight_decay 0.0 \
  --warmup_ratio 0.0 \
  --lr_scheduler_type cosine \
  --logging_steps 1 \
  --report_to none \
  --save_strategy no \
  --save_final_model False \
  --auto_resume False \
  --tf32 False \
  --gradient_checkpointing False \
  --share_embedding True \
  --w_bits 2 \
  --qat_baseline cpjs \
  --cpjs_gamma 1.0 \
  --cpjs_eps 1e-8 \
  --cpjs_granularity layer \
  --cpjs_group_size 128 \
  --cpjs_beta 0.9
