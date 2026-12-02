#!/bin/bash
#SBATCH --job-name=cfd_reynolds
#SBATCH --output=cfd_output_%A_%a.txt
#SBATCH --error=cfd_error_%A_%a.txt
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=120:00:00
#SBATCH --mem=64G
#SBATCH --partition=tue.default.q
#SBATCH --array=0-4%5

set -e

module purge
module load Umbrella/2024
module load Python/3.10.13-GCCcore-11.3.0
module load imkl/2025.1.0
module load libGLU/9.0.2-GCCcore-11.3.0
source ~/myenv/bin/activate

BASE=/scratch-shared/20236379/Gao

# Reynolds number sweep
RES=(0.1 1 10 40 80)
export RE_TARGET=${RES[$SLURM_ARRAY_TASK_ID]}

# Nutils / MKL
export NUTILS_MATRIX=mkl
export NUTILS_NPROCS=16

export MKL_NUM_THREADS=16
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export NUMEXPR_NUM_THREADS=16

# Independent directory for each simulation
RUN_DIR=${BASE}/runs/cfd_job${SLURM_ARRAY_JOB_ID}/Re_${RE_TARGET}

mkdir -p "$RUN_DIR"
cd "$RUN_DIR"

echo "======================================"
echo "Array job      : $SLURM_ARRAY_JOB_ID"
echo "Array task     : $SLURM_ARRAY_TASK_ID"
echo "Reynolds number: $RE_TARGET"
echo "Working dir    : $RUN_DIR"
echo "CPUs           : $SLURM_CPUS_PER_TASK"
echo "======================================"

python -c "import nutils; print('Nutils:', nutils.__version__)"

cd "$BASE"
git rev-parse --short HEAD
readlink -f cfd_postprocess.py

cd "$RUN_DIR"

srun python -u "$BASE/cfd_postprocess.py" main
