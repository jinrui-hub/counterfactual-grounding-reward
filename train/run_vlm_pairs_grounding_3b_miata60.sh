#!/bin/bash
# Miata copy of run_vlm_pairs_grounding_3b_2gpu.sh. GRPO on the counterfactual pairs with the Counterfactual Grounding Reward (GPUs 0,1),
# plus pair evaluation of the untrained model and the earlier answer-only step-60 model (GPU 2).
# Same hyper-parameters as run_synthetic_geometry_grpo_3b_2gpu.sh; restartable.
set -euo pipefail
cd /path/to/mmr1
source ~/miniconda3/etc/profile.d/conda.sh
set +u; conda activate /path/to/envs/mmr1; set -u
export CUDA_HOME=/usr/local/cuda-12.8
# Miata has no scheduler: pick two idle GPUs with CF_GPUS (e.g. CF_GPUS=2,5).
GPUS="${CF_GPUS:?set CF_GPUS to two idle GPUs, e.g. CF_GPUS=2,5}"
GPU0="${GPUS%%,*}"
NGPU=$(echo "${GPUS}" | tr "," "\n" | wc -l)
RUNTIME=/path/to/mmr1/vlm_pairs_runtime
OUT="${PWD}/outputs/vlm_pairs_3b"
export HF_HOME=/path/to/hf
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${RUNTIME}/.arrow_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn PYTHONUNBUFFERED=1
export PYTHONPATH="${PWD}${PYTHONPATH:+:${PYTHONPATH}}"
export RAY_ADDRESS=local
ulimit -n 65536
MODEL_PATH=/path/to/hf/hub/models--Qwen--Qwen2.5-VL-3B-Instruct/snapshots/66285546d2b821cf421d4f5eb2576359d3770cd3
OLD_ACTOR="${PWD}/checkpoints/cvpr2026_reproduction/qwen2_5_vl_3b_grpo_synthetic_geometry_2gpu_bf16/global_step_60/actor/huggingface"
# Jobs listed in scripts/quick_jobs.txt run a short run that fits in 2 hours instead:
# batch 128, 7 steps, one checkpoint at the end, then the pair test with the "I see" prompt.
if [[ -n "${SLURM_JOB_ID:-}" && "${CF_QUICK:-0}" != 1 && -f scripts/quick_jobs.txt ]] && grep -qx "${SLURM_JOB_ID}" scripts/quick_jobs.txt; then
    export CF_QUICK=1 CF_STEPS=7 CF_BATCH=128 CF_SAVE_FREQ=-1
    export CF_EXP="quick_vlm_pairs_grounding_b128_${SLURM_JOB_ID}" CF_TAG=quick_b128_step7
    exec bash scripts/run_vlm_pairs_grounding_3b_miata.sh
fi
EXP="${CF_EXP:-qwen2_5_vl_3b_grpo_vlm_pairs_grounding_2gpu_bf16}"
CHECKPOINT_DIR="/path/to/mmr1/checkpoints/${EXP}"
MATH="${PWD}/examples/format_prompt/math.jinja"
ISEE="${PWD}/examples/format_prompt/i_see_math.jinja"
STEPS="${CF_STEPS:-60}"
BATCH="${CF_BATCH:-512}"
SAVE_FREQ="${CF_SAVE_FREQ:-1}"
REWARD="${CF_REWARD:-compute_score}"
mkdir -p "${OUT}/logs" "${CHECKPOINT_DIR}"
test -f "${RUNTIME}/train.parquet" && test -f "${RUNTIME}/test.parquet"

pair_eval() {  # gpu model name template
    if [[ ! -f "${OUT}/$3/summary.json" ]]; then
        CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/eval_vlm_pairs.py --model "$2" \
            --output-dir "${OUT}/$3" --data "${RUNTIME}/test.parquet" --template "$4"
    fi
}

# Side evaluations on the third GPU, in the background.
(
    pair_eval NONE "${OLD_ACTOR}" answer_only_step60 "${MATH}"
    pair_eval NONE "${MODEL_PATH}" baseline "${MATH}"
    pair_eval NONE "${MODEL_PATH}" baseline_i_see_prompt "${ISEE}"
) > "${OUT}/logs/side-eval-${SLURM_JOB_ID:-manual}.log" 2>&1 &
SIDE=$!

# save_limit=2 deletes old checkpoints, so copy the model weights of these steps for matched-step evaluation.
keep_steps() {
    while true; do
        for s in 10 20 40; do
            src="${CHECKPOINT_DIR}/global_step_${s}/actor"
            dst="${CHECKPOINT_DIR}/keep/global_step_${s}/actor"
            [[ -f "${dst}/.done" || ! -f "${src}/model_world_size_4_rank_3.pt" ]] && continue
            last=$(python -c "import json, sys; print(json.load(open(sys.argv[1]))['last_global_step'])" "${CHECKPOINT_DIR}/checkpoint_tracker.json" 2>/dev/null || echo 0)
            if (( last >= s )); then
                if mkdir -p "${dst}" && cp -r "${src}/huggingface" "${src}"/model_world_size_*_rank_*.pt "${dst}/"; then
                    touch "${dst}/.done"; echo "$(date) kept step ${s}"
                else
                    echo "$(date) copy of step ${s} failed"
                fi
            fi
        done
        sleep 120
    done
}
keep_steps > "${OUT}/logs/keep-steps-${SLURM_JOB_ID:-manual}.log" 2>&1 &
KEEP=$!
trap 'kill "${KEEP}" 2>/dev/null || true' EXIT

ACTOR_DIR="${CHECKPOINT_DIR}/global_step_${STEPS}/actor"
if [[ ! -d "${ACTOR_DIR}" ]]; then
    RESUME=false
    TRAIN="${RUNTIME}/train.parquet"
    if [[ -f "${CHECKPOINT_DIR}/checkpoint_tracker.json" ]]; then
        RESUME=true  # each checkpoint stores the data position, so the pair order continues where it stopped
        for name in experiment_config.json experiment_log.jsonl generations.log; do
            if [[ -f "${CHECKPOINT_DIR}/${name}" ]]; then
                cp "${CHECKPOINT_DIR}/${name}" "${CHECKPOINT_DIR}/${name}.before-resume-${SLURM_JOB_ID:-manual}"
            fi
        done
    fi
    CUDA_VISIBLE_DEVICES="${GPUS}" python -m verl.trainer.main \
        config=examples/config.yaml \
        data.train_files="${TRAIN}" \
        data.val_files="${RUNTIME}/test.parquet" \
        data.format_prompt="${ISEE}" \
        data.shuffle=false \
        data.rollout_batch_size="${BATCH}" \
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
        worker.rollout.n=5 \
        worker.rollout.temperature=0.7 \
        worker.rollout.top_p=1.0 \
        worker.rollout.top_k=-1 \
        worker.rollout.tensor_parallel_size=2 \
        worker.rollout.limit_images=1 \
        worker.rollout.gpu_memory_utilization=0.45 \
        worker.rollout.enforce_eager=true \
        worker.reward.reward_function=./examples/reward_function/counterfactual_grounding.py:${REWARD} \
        algorithm.kl_coef=0.01 \
        trainer.max_steps="${STEPS}" \
        trainer.ray_num_cpus=8 \
        trainer.val_before_train=false \
        trainer.val_freq=-1 \
        trainer.save_freq="${SAVE_FREQ}" \
        trainer.save_limit=2 \
        trainer.save_model_only=false \
        trainer.find_last_checkpoint="${RESUME}" \
        trainer.n_gpus_per_node="${NGPU}" \
        trainer.nnodes=1 \
        trainer.project_name=cvpr2026_reproduction \
        trainer.experiment_name="${EXP}" \
        trainer.save_checkpoint_path="${CHECKPOINT_DIR}" \
        "trainer.logger=[file]"
fi

if [[ "${CF_PILOT:-0}" == 1 ]]; then
    wait "${SIDE}" || echo "side evaluation failed; see ${OUT}/logs" >&2
    exit 0
fi
wait "${SIDE}" || echo "side evaluation failed; see ${OUT}/logs" >&2
if ! ls "${ACTOR_DIR}"/huggingface/*.safetensors >/dev/null 2>&1; then
    python scripts/model_merger.py --local_dir "${ACTOR_DIR}"
fi
TAG="${CF_TAG:-grounding_step${STEPS}}"
pair_eval "${GPU0}" "${ACTOR_DIR}/huggingface" "${TAG}" "${ISEE}"
if [[ "${CF_QUICK:-0}" != 1 ]]; then
    pair_eval "${GPU0}" "${ACTOR_DIR}/huggingface" "${TAG}_plain_prompt" "${MATH}"
fi
python - "${OUT}" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
table = {}
for d in sorted(out.iterdir()):
    s = d / "summary.json"
    if s.exists():
        j = json.loads(s.read_text())
        table[d.name] = {"template": j["template"], "orig_accuracy": j["orig"]["accuracy"], "cf_accuracy": j["cf"]["accuracy"],
                         "pair_accuracy": j["pair_accuracy"], "cf_foil_rate": j["cf"]["foil_rate"],
                         "see_f1_orig": j["orig"]["see_f1"], "see_f1_cf": j["cf"]["see_f1"]}
(out / "comparison.json").write_text(json.dumps(table, indent=2) + "\n")
print(json.dumps(table, indent=2))
PY
