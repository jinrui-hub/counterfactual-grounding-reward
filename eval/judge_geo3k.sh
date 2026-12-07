#!/bin/bash
# usage: judge_geo3k.sh GPU SHARD NSHARD
# J is this repository's eval/llm_judge folder plus the judge model and a vLLM 0.17 container image.
G=/path/to/mmr1/outside_bench/geo3k; J=/path/to/llm_judge; C=/path/to/cache/judge/g$1; mkdir -p $C
export APPTAINERENV_HF_HOME=$C/hf APPTAINERENV_VLLM_CACHE_ROOT=$C/vllm APPTAINERENV_XDG_CACHE_HOME=$C/xdg APPTAINERENV_TRITON_CACHE_DIR=$C/triton APPTAINERENV_TORCHINDUCTOR_CACHE_DIR=$C/inductor
export APPTAINERENV_VLLM_NO_USAGE_STATS=1 APPTAINERENV_TOKENIZERS_PARALLELISM=false APPTAINERENV_PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=$1 APPTAINERENV_CUDA_VISIBLE_DEVICES=$1
apptainer exec --nv -B /path/to,/path/to $J/sif/verlai_verl_vllm017.latest.sif \
  python3 $J/judge_run.py $G/todo.jsonl $G/judge_out_s$2.jsonl --model $J/models/Qwen3.8-27B-FP8 --tp 1 --max_seqs 48 --shard $2 --nshard $3
echo DONE > $G/logs/JDONE_s$2
