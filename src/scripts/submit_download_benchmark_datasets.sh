#!/bin/bash
#SBATCH --job-name=download-benchmarks
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=/work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian/%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run:" >&2
  echo "  sbatch src/scripts/submit_download_benchmark_datasets.sh" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian

CACHE_DIR=${CACHE_DIR:-/work/neu/p2026_0084_neu/dataset/.hf_cache}
BENCHMARK_CACHE_MARKER=${BENCHMARK_CACHE_MARKER:-"${CACHE_DIR%/}/.benchmark-eval-complete"}

export HF_HOME="${CACHE_DIR}"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export HF_HUB_DISABLE_IMPLICIT_TOKEN=${HF_HUB_DISABLE_IMPLICIT_TOKEN:-1}

mkdir -p "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

echo "Preparing benchmark datasets under ${CACHE_DIR}"
python src/download_benchmark_datasets.py \
  --cache_dir "${CACHE_DIR}"

echo "Verifying that every benchmark dataset loads without Hub access"
python src/download_benchmark_datasets.py \
  --cache_dir "${CACHE_DIR}" \
  --offline

touch "${BENCHMARK_CACHE_MARKER}"
echo "Benchmark dataset cache complete: ${BENCHMARK_CACHE_MARKER}"
