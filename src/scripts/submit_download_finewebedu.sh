#!/bin/bash
#SBATCH --job-name=download-fwe100bt
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=/work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian/%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  echo "This is a Slurm submission script. Run:" >&2
  echo "  sbatch src/scripts/submit_download_finewebedu.sh" >&2
  exit 1
fi

module load miniforge3
source /home/zhang_zhens_neu/miniforge3/etc/profile.d/conda.sh
conda activate qat

cd /work/neu/p2026_0084_neu/NN-quantization-via-layerwise-Hessian
source src/scripts/hf_work_env.sh

export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
DOWNLOAD_WORKERS=${DOWNLOAD_WORKERS:-4}

echo "Hugging Face cache: ${HF_HOME}"
echo "Downloading FineWeb-Edu ${FINEWEB_EDU_CONFIG} to ${FINEWEB_EDU_LOCAL_DIR}"

case "${FINEWEB_EDU_CONFIG}" in
  sample-10BT) INCLUDE_PATH=sample/10BT/*.parquet ;;
  sample-100BT) INCLUDE_PATH=sample/100BT/*.parquet ;;
  sample-350BT) INCLUDE_PATH=sample/350BT/*.parquet ;;
  *)
    echo "Unsupported download config: ${FINEWEB_EDU_CONFIG}" >&2
    exit 1
    ;;
esac

hf download HuggingFaceFW/fineweb-edu \
  --repo-type dataset \
  --include README.md \
  --include "${INCLUDE_PATH}" \
  --local-dir "${FINEWEB_EDU_LOCAL_DIR}" \
  --max-workers "${DOWNLOAD_WORKERS}"

touch "${FINEWEB_EDU_LOCAL_DIR}/.complete-${FINEWEB_EDU_CONFIG}"
require_local_fineweb_edu
echo "FineWeb-Edu download complete: ${FINEWEB_EDU_LOCAL_DIR}"
