"""把 tools/tsne.py 生成的两张图（NRC、RNC，各含"适应前/适应后"两栏）合成论文 Fig. 4 的三栏图：
(a) 源模型（适应前，两张图的左栏相同）  (b) NRC 适应后  (c) RNC 适应后
  python tools/compose_tsne.py --nrc figs/tsne_nrc.png --rnc figs/tsne_rnc.png --out figs/fig4_tsne"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--nrc", required=True)
ap.add_argument("--rnc", required=True)
ap.add_argument("--out", default="figs/fig4_tsne")
ap.add_argument("--acc", nargs=3, default=["60.83", "53.67", "85.17"], help="源模型 / NRC / RNC 的准确率，写进小标题")
a = ap.parse_args()

nrc, rnc = Image.open(a.nrc).convert("RGB"), Image.open(a.rnc).convert("RGB")
W, H = nrc.size
# tsne.py 的版式：左右两栏各占约一半宽度，标题在顶部约 8% 高度内
left = (int(W * 0.015), int(H * 0.083), int(W * 0.493), int(H * 0.965))
right = (int(W * 0.507), int(H * 0.083), int(W * 0.985), int(H * 0.965))
panels = [(nrc.crop(left), f"(a) Source model, before adaptation ({a.acc[0]}%)"),
          (nrc.crop(right), f"(b) After NRC ({a.acc[1]}%)"),
          (rnc.crop(right), f"(c) After RNC ({a.acc[2]}%)")]
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, (im, t) in zip(axs, panels):
    ax.imshow(im); ax.set_title(t, fontsize=9); ax.axis("off")
fig.tight_layout(pad=0.4)
for ext in ("png", "pdf"):
    fig.savefig(f"{a.out}.{ext}", dpi=400, bbox_inches="tight")
print("saved", a.out)
