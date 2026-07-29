#!/bin/bash
#SBATCH --job-name=winq-llama-ste40k
#SBATCH --partition=rtx-batch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=%j-%x.out

set -euo pipefail

# Start one WinQ run from the selected LLaMA STE checkpoint at step 40K.
# A deliberately distant training horizon is used; stop the job manually when
# the desired checkpoint has been written.
#
#   W=1 sbatch src/submit/submit_llama_winq_from_ste40k.sh
#   W=2 sbatch src/submit/submit_llama_winq_from_ste40k.sh

CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-/scratch/zhang_zhens_neu/QAT/checkpoint}
W=${W:?Set W=1 or W=2 when submitting this job.}

case "${W}" in
  1|2) ;;
  *)
    echo "Unsupported W=${W}; expected W=1 or W=2." >&2
    exit 2
    ;;
esac

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian
MAX_STEPS=1000000 \
  bash /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian/src/submit/submit_llama_winq.sh \
    "${CHECKPOINT_ROOT}" "${W}" 40000
