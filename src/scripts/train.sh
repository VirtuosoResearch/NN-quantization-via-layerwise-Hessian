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
  --winq-noise-sigma 1e-2 \
  --winq-noise-location pre \
  --wandb \
  --measure-training --device 0

python src/checkpoint_spectrum.py \
  results/ckpts/slimpajama_winq_30M_W1A8_llama_nso0p01/4000/main.pt \
  results/ckpts/slimpajama_winq_30M_W1A8_llama_nso0p01/12000/main.pt \
  --mode hessian \
  --num-lanczos 50 \
  --num-probes 1 \
  --device cuda:0