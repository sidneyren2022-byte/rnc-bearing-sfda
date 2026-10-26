"""RNC 与各基线的配对 Wilcoxon 符号秩检验（按 源域-目标域-种子 配对），对每个数据集和每组超参数设置分别检验。
  python tools/wilcoxon.py                 # 默认读取 results/grid_<ds>_lr*_ep*.csv
输出：每个基线相对 RNC 的平均差值、RNC 胜/平/负次数和 p 值（双侧）。"""
import glob
import os
import re

import pandas as pd
from scipy.stats import wilcoxon

RNC = ("rnc", "S10_F0.5")
BASE = [("shot", ""), ("nrc", ""), ("aad", ""), ("mapu", "")]
rows = []
for f in sorted(glob.glob("results/grid_*_lr*_ep*.csv")):
    if "cross" in f:
        continue                                   # 跨设备任务只作为局限性讨论，不做检验
    if f.endswith("_per_group.csv"):
        continue
    m = re.search(r"grid_(\w+?)_lr([\de\-]+)_ep(\d+)\.csv", os.path.basename(f))
    ds, lr, ep = m.group(1), m.group(2), m.group(3)
    d = pd.read_csv(f)
    if ds == "pu15":
        # pu15 的 SHOT/NRC 早期写在 grid_lr*_ep*.csv（无数据集前缀）或 pilot_lr*_ep*.csv 里；只从这些文件取 SHOT/NRC，
        # 避免旧版本代码跑出的 RNC 等结果混进来
        have = set(d["method"])
        cands = [f"results/grid_lr{lr}_ep{ep}.csv"]
        if (lr, ep) == ("5e-4", "30"):
            cands.append("results/results.csv")   # sfda.py 的默认设置就是 5e-4/30，最早的 SHOT/NRC 主实验写在这里
        for legacy in cands:
            if os.path.exists(legacy):
                old = pd.read_csv(legacy)
                old = old[old["method"].isin(["shot", "nrc"]) & ~old["method"].isin(have) & old["src"].astype(str).str.startswith("pu15")]
                old = old[old["note"].isna() | (old["note"].astype(str) == "")]
                for mm, g in old.drop_duplicates(["method", "src", "tgt", "seed"], keep="last").groupby("method"):
                    print(f"  [{ds} {lr}/{ep}] {mm.upper()} 取自 {legacy}：{len(g)} 次运行，平均 {g['acc'].mean():.2f}")
                d = pd.concat([d, old]); have |= set(old["method"])
    d["note"] = d["note"].fillna("")
    d = d.drop_duplicates(["method", "note", "src", "tgt", "seed"], keep="last")
    key = ["src", "tgt", "seed"]
    r = d[(d.method == RNC[0]) & (d.note == RNC[1])].set_index(key)["acc"]
    for bm, bn in BASE:
        b = d[(d.method == bm) & (d.note == bn)].set_index(key)["acc"]
        j = pd.concat([r, b], axis=1, keys=["rnc", "base"]).dropna()
        if len(j) < 5:
            continue
        diff = j["rnc"] - j["base"]
        try:
            p = wilcoxon(j["rnc"], j["base"], zero_method="zsplit").pvalue
        except ValueError:
            p = float("nan")
        rows.append(dict(dataset=ds, setting=f"{lr}/{ep}", baseline=bm.upper(), n=len(j),
                         mean_gain=round(diff.mean(), 2), win=int((diff > 0).sum()), tie=int((diff == 0).sum()),
                         loss=int((diff < 0).sum()), p_value=f"{p:.2e}"))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
os.makedirs("results", exist_ok=True)
out.to_csv("results/wilcoxon.csv", index=False)
print("-> results/wilcoxon.csv")
