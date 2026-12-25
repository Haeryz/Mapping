"""局部特徵重新排序：DINOv2 先找出最像的 K 張照片，再用局部特徵點配對＋幾何驗證重新排名。

比較三種方法（同一批測試照片）：
  global    只用 DINOv2 整張圖相似度（目前網頁的做法）
  orb       ＋ ORB 特徵點配對（傳統方法）
  lightglue ＋ SuperPoint 特徵點 + LightGlue 配對（深度學習方法）
重新排序的分數 = 通過幾何驗證（RANSAC 基礎矩陣）的配對點數，簡稱 inliers。

用法：python rerank.py [測試資料夾]
"""
import time
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from core import ROOT, Encoder, PhotoDB, photo_dir
from eval_test import list_test, mcnemar, table, test_dir, wilson

OUT = ROOT / "results"
K = 10              # 重新排序前，先取 DINOv2 最像的 10 張照片
MIN_INLIERS = 15    # 最好的候選低於這個數，表示局部比對也沒把握，維持 DINOv2 原本的排名
HARD = {"1F_02", "1F_03", "1F_04", "1F_07", "1F_08"}   # 兩次評估都最常互相認錯的位置
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NAMES = {"global": "只用 DINOv2", "orb": "DINOv2 + ORB", "lightglue": "DINOv2 + LightGlue"}


def load_rgb(path):
    return np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))


def inliers(p0, p1):
    """兩組對應點 → 通過 RANSAC 基礎矩陣驗證的點數。
    同一個地方從不同角度拍，正確的配對點會符合同一個幾何關係；不同地方的配對則會被剔除。"""
    if len(p0) < 8:
        return 0
    _, mask = cv2.findFundamentalMat(np.float32(p0), np.float32(p1), cv2.USAC_MAGSAC, 3.0, 0.999, 10000)
    return 0 if mask is None else int(mask.sum())


class ORBMatcher:
    """傳統方法：ORB 特徵點 + 最近鄰配對（ratio test）"""
    def __init__(self):
        self.orb, self.bf, self.cache = cv2.ORB_create(4000), cv2.BFMatcher(cv2.NORM_HAMMING), {}

    def feats(self, path):
        if path not in self.cache:
            gray = cv2.cvtColor(load_rgb(path), cv2.COLOR_RGB2GRAY)
            kp, des = self.orb.detectAndCompute(gray, None)
            self.cache[path] = (np.float32([k.pt for k in kp]), des)
        return self.cache[path]

    def __call__(self, q, r):
        (k0, d0), (k1, d1) = self.feats(q), self.feats(r)
        if d0 is None or d1 is None or len(d0) < 2 or len(d1) < 2:
            return 0
        pairs = [x for x in self.bf.knnMatch(d0, d1, k=2) if len(x) == 2]
        good = [m for m, n in pairs if m.distance < 0.8 * n.distance]
        return inliers(k0[[m.queryIdx for m in good]], k1[[m.trainIdx for m in good]])


class LightGlueMatcher:
    """深度學習方法：SuperPoint 特徵點 + LightGlue 配對"""
    def __init__(self):
        from lightglue import LightGlue, SuperPoint
        self.ext = SuperPoint(max_num_keypoints=2048).eval().to(DEVICE)
        self.lg = LightGlue(features="superpoint").eval().to(DEVICE)
        self.cache = {}

    @torch.inference_mode()
    def feats(self, path):
        if path not in self.cache:
            img = torch.from_numpy(load_rgb(path)).permute(2, 0, 1).float().div(255).to(DEVICE)
            self.cache[path] = self.ext.extract(img)      # 內部縮到長邊 1024，座標會換回原圖大小
        return self.cache[path]

    @torch.inference_mode()
    def __call__(self, q, r):
        f0, f1 = self.feats(q), self.feats(r)
        m = self.lg({"image0": f0, "image1": f1})["matches"][0]
        p0 = f0["keypoints"][0][m[:, 0]].cpu().numpy()
        p1 = f1["keypoints"][0][m[:, 1]].cpu().numpy()
        return inliers(p0, p1)


def rerank(db, ids, query, match, photos, fallback):
    """DINOv2 前 K 張照片逐張做局部比對；每個位置取 inliers 最多的那張當分數"""
    best = {}
    for rank, i in enumerate(ids):
        node = str(db.nodes[i])
        n = match(query, photos / db.paths[i])
        old = best.get(node, (0, rank))
        best[node] = (max(old[0], n), min(old[1], rank))   # (最多 inliers, 在 DINOv2 的最佳名次)
    top = max(v[0] for v in best.values())
    if top < MIN_INLIERS:
        return fallback, top
    return sorted(best, key=lambda n: (-best[n][0], best[n][1])), top


def main():
    root, photos = test_dir(), photo_dir()
    rows = [r for r in list_test(root) if r["true"] != "unknown"]
    print(f"測試照片 {len(rows)} 張，資料庫照片：{photos}")
    db, enc = PhotoDB.load("dinov2"), Encoder("dinov2")
    vecs = np.concatenate([enc([Image.open(r["path"]) for r in rows[i:i + 8]]) for i in range(0, len(rows), 8)])

    matchers = {"orb": ORBMatcher(), "lightglue": LightGlueMatcher()}
    for name, m in matchers.items():                       # 資料庫照片的特徵點先算好（實際系統也會預先存好）
        print(f"預先擷取資料庫特徵點：{name}")
        for p in db.paths:
            m.feats(photos / p)

    out, times = [], defaultdict(list)
    for r, v in zip(rows, vecs):
        g = [c["location_id"] for c in db.locate(v)["candidates"]]     # 與網頁、eval_test 相同的排名
        _, ids = db.index.search(v.reshape(1, -1), K)
        rec = {"photo": r["path"].relative_to(root).as_posix(), "true": r["true"],
               "in_top_k": r["true"] in {str(db.nodes[i]) for i in ids[0]},
               "global_pred": g[0], "global_top1": g[0] == r["true"], "global_top3": r["true"] in g}
        for name, m in matchers.items():
            t = time.perf_counter()
            ranked, top = rerank(db, ids[0], r["path"], m, photos, g)
            times[name].append(time.perf_counter() - t)
            rec |= {f"{name}_pred": ranked[0], f"{name}_top1": ranked[0] == r["true"],
                    f"{name}_top3": r["true"] in ranked[:3], f"{name}_inliers": top}
        out.append(rec)
        print(f"\r  {len(out)}/{len(rows)}", end="", flush=True)
    df = pd.DataFrame(out)
    hard = df.true.isin(HARD).to_numpy()

    # 1. 三種方法的準確率
    S = []
    for k, title in NAMES.items():
        c = df[f"{k}_top1"].to_numpy(bool)
        lo, hi = wilson(int(c.sum()), len(c))
        S.append([title, f"{int(c.sum())}/{len(c)}", c.mean(), f"{lo * 100:.1f}–{hi * 100:.1f}%",
                  df[f"{k}_top3"].mean(), f"{int((~c[hard]).sum())}/{int(hard.sum())}",
                  f"{np.mean(times[k]) * 1000:.0f} ms" if k in times else "—"])
    S = pd.DataFrame(S, columns=["方法", "答對", "Top-1", "95% CI", "Top-3", "易混淆位置答錯", "每張額外時間"])

    # 2. 配對比較：同一批照片，「改對」與「改錯」各幾張
    T = []
    for a, b in (("global", "orb"), ("global", "lightglue"), ("orb", "lightglue")):
        for subset, mask in (("全部", np.ones(len(df), bool)), ("易混淆位置", hard)):
            new, old = df.loc[mask, f"{b}_top1"].to_numpy(bool), df.loc[mask, f"{a}_top1"].to_numpy(bool)
            fixed, broke, p = mcnemar(new, old)
            T.append([f"{NAMES[a]} → {NAMES[b]}", subset, fixed, broke, f"{p:.3f}"])
    T = pd.DataFrame(T, columns=["比較", "照片", "改對", "改錯", "McNemar p"])

    # 3. inliers 能不能當拒絕依據：答對與答錯時的 inliers 中位數
    med = df.groupby("lightglue_top1").lightglue_inliers.median()

    df.to_csv(OUT / "rerank_predictions.csv", index=False, encoding="utf-8-sig")
    lines = ["# 局部特徵重新排序結果（程式自動產生）", "",
             f"測試照片 {len(df)} 張（從未放進資料庫）。先取 DINOv2 最像的 {K} 張照片，再以局部特徵配對＋RANSAC 幾何驗證的 "
             f"inliers 數重新排名；最好的候選少於 {MIN_INLIERS} 個 inliers 時維持 DINOv2 排名。", "",
             f"易混淆位置：{', '.join(sorted(n[-2:].lstrip('0') for n in HARD))} 號（兩次評估都最常互相認錯），共 {int(hard.sum())} 張。", "",
             "## 1. 準確率", table(S), "",
             f"正確位置出現在 DINOv2 前 {K} 張的比例：{df.in_top_k.mean() * 100:.1f}%（重新排序最多只能做到這裡）。", "",
             "## 2. 配對比較（改對：原本錯、現在對；改錯：原本對、現在錯）", table(T), "",
             "## 3. LightGlue inliers 當作信心指標",
             f"答對時 inliers 中位數 {med.get(True, float('nan')):.0f}，答錯時 {med.get(False, float('nan')):.0f}。", "",
             "## 限制",
             "- 每張額外時間不含資料庫特徵點擷取（已預先算好）。",
             "- 易混淆位置張數少，McNemar 檢定的檢定力有限；不顯著不代表沒有效果。"]
    (OUT / "rerank_report.md").write_text("\n".join(lines), "utf-8-sig")
    print("\n\n" + S.to_string(index=False) + "\n\n" + T.to_string(index=False))
    print(f"\n完整結果：{OUT / 'rerank_report.md'}")


if __name__ == "__main__":
    main()