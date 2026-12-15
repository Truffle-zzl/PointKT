# CUDA_VISIBLE_DEVICES=0 WANDB_API_KEY=1c86d0b3e6de40fb36dd19a1a09346e9842dbac4 nohup wandb agent gpltqwer-gdufs/pointk-500-all-bridge2algebra2006/tuxgxriu &
# CUDA_VISIBLE_DEVICES=1 WANDB_API_KEY=1c86d0b3e6de40fb36dd19a1a09346e9842dbac4 nohup wandb agent gpltqwer-gdufs/pointk-500-all-bridge2algebra2006/bibld3di &
# CUDA_VISIBLE_DEVICES=2 WANDB_API_KEY=1c86d0b3e6de40fb36dd19a1a09346e9842dbac4 nohup wandb agent gpltqwer-gdufs/pointk-500-all-bridge2algebra2006/l0ixd4rt &
# CUDA_VISIBLE_DEVICES=3 WANDB_API_KEY=1c86d0b3e6de40fb36dd19a1a09346e9842dbac4 nohup wandb agent gpltqwer-gdufs/pointk-500-all-bridge2algebra2006/c5z1qi1a &
# CUDA_VISIBLE_DEVICES=4 WANDB_API_KEY=1c86d0b3e6de40fb36dd19a1a09346e9842dbac4 nohup wandb agent gpltqwer-gdufs/pointk-500-all-bridge2algebra2006/v7xnb717 &


#!/bin/bash

gpu_ids=("0" "1" "2" "3")
sweep_names=("tuxgxriu" "l0ixd4rt" "l0ixd4rt" "bibld3di")

pids=()

for ((i=0; i<${#gpu_ids[@]}; i++)); do
    gpu_id=${gpu_ids[$i]}
    sweep=${sweep_names[$i]}
    echo "开始训练模型: GPU ID: $gpu_id, sweep: $sweep"
    command="CUDA_VISIBLE_DEVICES=$gpu_id WANDB_API_KEY=1c86d0b3e6de40fb36dd19a1a09346e9842dbac4 wandb agent gpltqwer-gdufs/pointk-500-all-bridge2algebra2006/$sweep &"
    eval "$command"
    pids+=($!)
done

for pid in "${pids[@]}"; do
    wait "$pid"
done