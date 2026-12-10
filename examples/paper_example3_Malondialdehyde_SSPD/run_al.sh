#!/bin/bash
#SBATCH -J RH-paper
#SBATCH --partition=normal
#SBATCH -n 1
#SBATCH -t 0
#SBATCH --output al.out

echo $SLURM_JOB_NODELIST
echo $NODE_SCRATCH_DIR

source ~/packages/miniconda3/bin/activate
conda activate remote_handler_paper


python run_al.py
