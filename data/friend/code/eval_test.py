"""用另外拍的測試照片評估定位：這些照片從未放進資料庫，拍攝時間與角度都不同。

用法：python eval_test.py [測試資料夾]
  測試資料夾裡放 p2/、p3/ …（或 position_2/ …），每個資料夾是一個位置；
  可另外放 unknown/，裝資料庫沒有的地點，應該被拒絕。
資料庫使用 data/db_*.npz（白天＋晚上全部照片），請先跑過 evaluate.py。
"""
import math, os, re, sys
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from core import IMAGE_EXT, ROOT, Encoder, FloorMap, PhotoDB, load_threshold

OUT = ROOT / "results"
TITLE = {"dinov2": "DINOv2-Small", "resnet50": "ResNet50"}
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def test_dir():
    """測試資料夾：命令列參數 → 環境變數 NAV_TEST → 專案內 test → 上一層的「test data」"""
    for p in (*sys.argv[1:2], os.environ.get("NAV_TEST"), ROOT / "test", ROOT.parent / "test data"):
        if p and Path(p).is_dir():
            return Path(p)
    sys.exit("找不到測試資料夾。用法：python eval_test.py 測試資料夾")


def list_test(root):
    rows = []
    for d in sorted(root.iterdir()):
        m = re.fullmatch(r"(?:p|position_)(\d+)", d.name)
        node = f"1F_{int(m[1]):02d}" if m else "unknown" if d.name == "unknown" else None
        if node and d.is_dir():
            rows += [{"path": f, "true": node} for f in sorted(d.rglob("*")) if f.suffix.lower() in IMAGE_EXT]
    return rows


def wilson(k, n, z=1.96):
    """比例的 95% 信賴區間（Wilson），張數少時比 ±1.96·SE 可靠"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(a, b):
    """同一批照片、兩個方法：只看「一個對、一個錯」的照片，做精確二項檢定（雙尾）"""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n)
    return only_a, only_b, p


def table(d):
    def f(c, v):
        if isinstance(v, str):
            return v
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "—"
        if c == "門檻":
            return f"{v:.3f}"
        return f"{v * 100:.1f}%" if isinstance(v, float) else str(v)
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] +
                     ["| " + " | ".join(f(c, v) for c, v in zip(d.columns, r)) + " |" for r in d.itertuples(index=False)])


def main():
    root = test_dir()
    rows = list_test(root)
    if not rows:
        sys.exit(f"{root} 裡沒有 p2/、position_2/ 或 unknown/ 照片")
    n_unk = sum(r["true"] == "unknown" for r in rows)
    print(f"測試資料夾：{root}，已知位置 {len(rows) - n_unk} 張，未收錄地點 {n_unk} 張")
    OUT.mkdir(exist_ok=True)
    fmap = FloorMap()
    label = {n["id"]: fmap.label(n["id"]) for n in fmap.places}

    preds, summary = {}, []
    for kind in ("dinov2", "resnet50"):
        if not PhotoDB.file(kind).exists():
            print(f"沒有 {PhotoDB.file(kind).name}，略過 {TITLE[kind]}（請先跑 evaluate.py）")
            continue
        db, enc, t = PhotoDB.load(kind), Encoder(kind), load_threshold(kind)
        vecs = np.concatenate([enc([Image.open(r["path"]) for r in rows[i:i + 8]]) for i in range(0, len(rows), 8)])
        out = []
        for r, v in zip(rows, vecs):
            x = db.locate(v)                                  # 不帶門檻，先看排名；接受與否另外記
            out.append({"photo": r["path"].relative_to(root).as_posix(), "true": r["true"],
                        "pred": x["location_id"], "score": x["score"],
                        "top1": x["location_id"] == r["true"],
                        "top3": r["true"] in [c["location_id"] for c in x["candidates"]],
                        "recall5": r["true"] in x["top_photo_nodes"],
                        "accepted": t is None or x["score"] >= t})
        df = preds[kind] = pd.DataFrame(out)
        K, U = df[df.true != "unknown"], df[df.true == "unknown"]
        lo, hi = wilson(int(K.top1.sum()), len(K))
        acc = K[K.accepted]
        summary.append([TITLE[kind], len(K), K.top1.mean(), f"{lo * 100:.1f}–{hi * 100:.1f}%", K.top3.mean(),
                        K.recall5.mean(), t, K.accepted.mean(), acc.top1.mean() if len(acc) else float("nan"),
                        (~U.accepted).mean() if len(U) else float("nan")])

    S = pd.DataFrame(summary, columns=["模型", "張數", "Top-1", "Top-1 95% CI", "Top-3", "Recall@5",
                                       "門檻", "已知位置接受率", "接受後的準確率", "未收錄地點拒絕率"])

    # 兩個模型在同一批照片上的配對比較
    mc = "只有一個模型，無法比較。"
    if len(preds) == 2:
        a, b = (preds[k].loc[preds[k].true != "unknown", "top1"].to_numpy(bool) for k in ("dinov2", "resnet50"))
        oa, ob, p = mcnemar(a, b)
        mc = (f"DINOv2 對、ResNet50 錯：{oa} 張；ResNet50 對、DINOv2 錯：{ob} 張；McNemar 精確檢定 p = {p:.3f}"
              + ("（差異顯著，p < 0.05）" if p < .05 else "（差異不顯著，可能是張數不足）"))

    # 各位置（DINOv2）
    P = preds["dinov2"]
    K = P[P.true != "unknown"]
    N = K.groupby("true").agg(張數=("top1", "size"), 對=("top1", "sum"), Top1=("top1", "mean")).reset_index()
    N["95% CI"] = [f"{wilson(int(k), n)[0] * 100:.0f}–{wilson(int(k), n)[1] * 100:.0f}%" for k, n in zip(N.對, N.張數)]
    N["位置"] = N.true.map(label)
    N = N[["位置", "張數", "Top1", "95% CI"]].rename(columns={"Top1": "Top-1"})
    wrong = Counter((r.true, r.pred) for r in K.itertuples() if not r.top1).most_common(8)

    S.to_csv(OUT / "test_summary.csv", index=False, encoding="utf-8-sig")
    N.to_csv(OUT / "test_per_location.csv", index=False, encoding="utf-8-sig")
    pd.concat([d.assign(model=TITLE[k]) for k, d in preds.items()]).to_csv(
        OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # 混淆矩陣（DINOv2）
    ids = [n["id"] for n in fmap.places if n["id"] in set(K.true)]
    M = pd.crosstab(K.true, K.pred, normalize="index").reindex(index=ids, columns=ids, fill_value=0).values
    nums = [fmap.nodes[i]["num"] for i in ids]
    fig, ax = plt.subplots(figsize=(7.5, 6.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(M):
        if v:
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=9, color="white" if v > .55 else "#1b2a41")
    ax.set(xticks=range(len(ids)), yticks=range(len(ids)), xticklabels=nums, yticklabels=nums,
           xlabel="系統判斷的位置編號", ylabel="實際位置編號", title="DINOv2 測試照片混淆矩陣（每列為 100%）")
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.tight_layout(); fig.savefig(OUT / "test_confusion_matrix.png", dpi=180); plt.close(fig)

    lines = ["# 測試照片評估結果（程式自動產生）", "",
             f"測試照片：{root.name}，已知位置 {len(K)} 張、未收錄地點 {n_unk} 張。這些照片從未放進資料庫，"
             "拍攝時間與角度都和資料庫不同。資料庫為白天＋晚上全部照片（與網頁相同）。", "",
             "## 1. 定位準確率", table(S), "",
             "## 2. 兩個模型的配對比較", mc, "",
             "## 3. 各位置準確率（DINOv2）", table(N), "",
             "## 4. 最常見的誤判（DINOv2）",
             *([f"- {label[a]} 被誤認為 {label.get(b, b)}：{c} 張" for (a, b), c in wrong] or ["- 沒有誤判"]), "",
             "## 限制",
             "- 信賴區間假設每張照片獨立；同一次拍攝、同一位置的照片彼此相關，實際不確定性更大。",
             "- 每個位置的張數不同（最少只有 2 張），各位置的準確率只能看趨勢。",
             "- 相似度不是機率，未經校正。"]
    (OUT / "test_report.md").write_text("\n".join(lines), "utf-8-sig")
    print("\n" + S.to_string(index=False))
    print("\n" + mc)
    print(f"完整結果在：{OUT}（test_ 開頭的檔案）")


if __name__ == "__main__":
    main()