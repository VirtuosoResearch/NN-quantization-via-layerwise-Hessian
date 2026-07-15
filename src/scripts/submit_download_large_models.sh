#!/bin/bash
#SBATCH --job-name=download-large-models
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian/%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run:" >&2
  echo "  sbatch src/scripts/submit_download_large_models.sh" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian
source src/scripts/hf_work_env.sh

export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
DOWNLOAD_WORKERS=${DOWNLOAD_WORKERS:-4}

download_model() {
  local repo_id=$1
  local destination=$2

  echo "Downloading ${repo_id} to ${destination}"
  hf download "${repo_id}" \
    --local-dir "${destination}" \
    --max-workers "${DOWNLOAD_WORKERS}"
  touch "${destination}/.complete"
  echo "Completed ${repo_id}"
}

echo "Hugging Face cache: ${HF_HOME}"
download_model meta-llama/Llama-3.2-1B "${LLAMA_3_1B_MODEL_PATH}"
download_model Qwen/Qwen3-1.7B "${QWEN_3_1_7B_MODEL_PATH}"

require_local_large_model llama-3-1b
require_local_large_model qwen-3-1.7b
echo "All requested models are available under ${HF_WORK_ROOT}/models"
