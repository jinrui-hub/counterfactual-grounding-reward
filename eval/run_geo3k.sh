#!/bin/bash
# usage: run.sh ao|gr GPU   -- CFPO official Geo3K test (601), Avg@8, COT; same runner as the report rows
set -euo pipefail
G=/path/to/mmr1/outside_bench/geo3k; E=/path/to/cfpo_eval
m=$1; export CUDA_VISIBLE_DEVICES=$2 HF_HOME=/path/to/hf
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1
c=$G/cache/$m; export VLLM_CACHE_ROOT=$c/vllm TORCHINDUCTOR_CACHE_DIR=$c/inductor TRITON_CACHE_DIR=$c/triton XDG_CACHE_HOME=$c/xdg CUDA_CACHE_PATH=$c/cuda TMPDIR=$c/tmp
export VLLM_RPC_BASE_PATH=$TMPDIR; mkdir -p $VLLM_CACHE_ROOT $TORCHINDUCTOR_CACHE_DIR $TRITON_CACHE_DIR $XDG_CACHE_HOME $CUDA_CACHE_PATH $TMPDIR $G/results/$m
cd $E/repo
/path/to/envs/cfpo_tacc/bin/python cfpo_reproduction/qwen_bi_general/run_worker.py \
  --model_name Qwen2.5-VL-3B-Instruct --model_prefix "synthgeo-$m-s60" --model_path $G/model_compat_$m \
  --config_path $G/config.json --output_dir $G/results/$m --tensor_parallel_size 1 --batch_size 32 --num_workers 4 --n 8 --cot
echo DONE > $G/results/$m/DONE
