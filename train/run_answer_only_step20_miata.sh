#!/bin/bash
# Retrain answer-only GRPO (synthetic geometry, math prompt) to step 20 on Miata, to recover the step-10/20 checkpoints
# deleted on TACC. Same config as TACC run_synthetic_geometry_grpo_3b_2gpu.sh (same data, seed, batch, reward),
# except max_steps=20, a checkpoint at steps 10 and 20 only, and no validation. Then the pair test at both steps.
# usage: CF_GPUS=0,1 bash run_answer_only_step20_miata.sh      (restartable: resumes from the last checkpoint)
set -euo pipefail
cd /path/to/mmr1
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate /path/to/envs/mmr1; set -u
export CUDA_HOME=/usr/local/cuda-12.8
GPUS="${CF_GPUS:?set CF_GPUS to two idle GPUs}"
GPU0="${GPUS%%,*}"
NGPU=$(echo "${GPUS}" | tr "," "\n" | wc -l)
DATA=/path/to/mmr1/tacc_import/synthetic_geometry
RUNTIME=/path/to/mmr1/vlm_pairs_runtime
OUT="${PWD}/outputs/vlm_pairs_3b"
export HF_HOME=/path/to/hf HF_HUB_CACHE=/path/to/hf/hub
export HF_DATASETS_CACHE="${DATA}/.arrow_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export RAY_ADDRESS=local
ulimit -n 65536
MODEL_PATH=/path/to/hf/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3
CHECKPOINT_DIR=/path/to/mmr1/checkpoints/answer_only_retrain_step20
MATH="${PWD}/examples/format_prompt/math.jinja"
mkdir -p "${OUT}/logs" "${CHECKPOINT_DIR}"

if [[ ! -d "${CHECKPOINT_DIR}/global_step_20/actor" ]]; then
    RESUME=false
    [[ -f "${CHECKPOINT_DIR}/checkpoint_tracker.json" ]] && RESUME=true
    CUDA_VISIBLE_DEVICES="${GPUS}" python -m verl.trainer.main \
        config=examples/config.yaml \
        data.train_files="${DATA}/train.parquet" \
        data.val_files="${DATA}/test.parquet" \
        data.rand_replacing=false \
        data.onlyreplaceimg=false \
        data.onlyreplacetext=false \
        data.filter_overlong_prompts_workers=1 \
        data.filter_overlong_prompts=false \
        data.dataloader_num_workers=0 \
        worker.actor.model.model_path="${MODEL_PATH}" \
        worker.actor.fsdp.torch_dtype=bf16 \
        worker.actor.optim.strategy=adamw_bf16 \
        worker.actor.optim.lr=1.0e-6 \
        worker.actor.optim.weight_decay=1.0e-2 \
        worker.actor.micro_batch_size_per_device_for_update=1 \
        worker.actor.micro_batch_size_per_device_for_experience=2 \
        worker.actor.dynamic_batching=true \
        worker.actor.offload.offload_optimizer=false \
        worker.rollout.n=5 \
        worker.rollout.temperature=0.7 \
        worker.rollout.top_p=1.0 \
        worker.rollout.top_k=-1 \
        worker.rollout.tensor_parallel_size=2 \
        worker.rollout.limit_images=1 \
        worker.rollout.gpu_memory_utilization=0.45 \
        worker.rollout.enforce_eager=true \
        worker.reward.reward_function=./examples/reward_function/synthetic_geometry.py:compute_score \
        algorithm.kl_coef=0.01 \
        trainer.max_steps=20 \
        trainer.ray_num_cpus=8 \
        trainer.val_before_train=false \
        trainer.val_freq=-1 \
        trainer.save_freq=10 \
        trainer.save_limit=-1 \
        trainer.save_model_only=false \
        trainer.find_last_checkpoint="${RESUME}" \
        trainer.n_gpus_per_node="${NGPU}" \
        trainer.nnodes=1 \
        trainer.project_name=cvpr2026_reproduction \
        trainer.experiment_name=answer_only_retrain_step20 \
        trainer.save_checkpoint_path="${CHECKPOINT_DIR}" \
        "trainer.logger=[file]"
fi

for s in 10 20; do
    A="${CHECKPOINT_DIR}/global_step_${s}/actor"
    ls "${A}"/huggingface/*.safetensors >/dev/null 2>&1 || python scripts/model_merger.py --local_dir "${A}"
    if [[ ! -f "${OUT}/answer_only_step${s}/summary.json" ]]; then
        CUDA_VISIBLE_DEVICES=${GPU0} OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/eval_vlm_pairs.py --model "${A}/huggingface" \
            --output-dir "${OUT}/answer_only_step${s}" --data "${RUNTIME}/test.parquet" --template "${MATH}"
    fi
done
echo DONE > "${CHECKPOINT_DIR}/PAIR_EVAL_DONE"
