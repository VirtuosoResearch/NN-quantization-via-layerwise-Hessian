python main.py \
  --qat-baseline quest \
  --model llama \
  --model-size 30M \
  --w-bits 4 \
  --a-bits 4 \
  --dataset wikitext \
  --wandb \
  --measure-training
  

python main.py \
  --qat-baseline ste \
  --model llama \
  --model-size 30M \
  --w-bits 4 \
  --a-bits 4 \
  --dataset wikitext \
  --wandb \
  --measure-training

python main.py \
  --qat-baseline winq \
  --model llama \
  --model-size 30M \
  --w-bits 4 \
  --a-bits 4 \
  --dataset wikitext \
  --wandb \
  --measure-training