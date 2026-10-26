#!/bin/bash
# 新增基线 MAPU（Ragab et al., KDD 2023），为 EAAI 投稿补充。全部可断点续跑（已完成的组合自动跳过）。
# 运行前 GPU 上不要有其他任务（最后一步要测耗时）。约 2–3 小时。
#   bash mapu.sh 2>&1 | tee logs_mapu.txt
set -e
# 1) 与其他无源方法完全相同的 4 组设置 × 3 个种子，结果写进已有的 grid 文件（summarize 时自动多出 MAPU 一列）
for ds in pu15 cwru jnu; do
  for cfg in "1e-4 15" "1e-4 30" "5e-4 15" "5e-4 30"; do
    set -- $cfg
    python run_all.py --dataset $ds --stage sfda --seeds 0 1 2 --sfda_methods mapu \
           --extra "--lr $1 --epochs $2" --results results/grid_${ds}_lr$1_ep$2.csv
  done
  # 2) MAPU 官方代码在 PU 故障诊断数据上的原始设置（lr 1e-5、40 轮），单独记录，回应“基线没调好”的质疑
  python run_all.py --dataset $ds --stage sfda --seeds 0 1 2 --sfda_methods mapu \
         --extra "--lr 1e-5 --epochs 40" --results results/mapu_orig_${ds}.csv
done

# 3) 噪声鲁棒性（表 5，pu15 的 3 个任务，SNR -4/0/4/8 dB）
python run_all.py --dataset pu15 --stage noise --seeds 0 1 2 --sfda_methods mapu --extra "--lr 1e-4 --epochs 30"

# 4) 适应耗时（6.8 节），与 timing.sh 相同的 3 个任务 × 3 个种子
for seed in 0 1 2; do
  for pair in "pu15_0 pu15_1" "pu15_1 pu15_0" "pu15_2 pu15_3"; do
    set -- $pair
    python sfda.py --method mapu --src $1 --tgt $2 --seed $seed --lr 1e-4 --epochs 30 \
           --results results/timing_runs.csv --timing results/timing.csv
  done
done

echo; echo "########## 汇总 ##########"
for ds in pu15 cwru jnu; do
  for cfg in "1e-4 15" "1e-4 30" "5e-4 15" "5e-4 30"; do
    set -- $cfg
    echo "== $ds lr=$1 epochs=$2 =="
    python summarize.py --csv results/grid_${ds}_lr$1_ep$2.csv
  done
  echo "== $ds MAPU 原始设置 (lr 1e-5, 40 轮) =="
  python summarize.py --csv results/mapu_orig_${ds}.csv
done
python summarize.py --csv results/noise.csv --noise
python tools/timing_summary.py results/timing.csv
python tools/wilcoxon.py
echo "mapu.sh 全部完成"
