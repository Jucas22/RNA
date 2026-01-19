#!/bin/bash
# SBATCH -p docencia # cola
# SBATCH --gres=gpu:1 # nº de GPUs (máximo 4)
# SBATCH --cpus-per-task=12 # nº de CPUs (máximo 96)
# SBATCH --time=12:00:00 # tiempo máximo (opcional)
# SBATCH --job-name=prueba
# SBATCH -o salida_%j.log # log de salida
# SBATCH --mem=32G

python train.py # comandos a ejecutar