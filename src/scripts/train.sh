python main.py \
  --qat-baseline quest \
  --model llama \
  --model-size 30M \
  --w-bits 4 \
  --a-bits 4 \
  --dataset slimpajama \
  --wandb \
  --measure-training
  

python main.py \
  --qat-baseline ste \
  --model llama \
  --model-size 30M \
  --w-bits 1 \
  --a-bits 8 \
  --dataset slimpajama \
  --wandb \
  --measure-training --device 0

python main.py \
  --qat-baseline winq \
  --model llama \
  --model-size 30M \
  --w-bits 1 \
  --a-bits 8 \
  --dataset slimpajama \
  --wandb \
  --measure-training --device 1