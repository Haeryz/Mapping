"""局部特徵比對：SuperPoint 特徵點 + LightGlue 配對 + RANSAC 幾何驗證，用來重新排序 DINOv2 的候選。
做法與 rerank.py 相同（K、MIN_INLIERS、排序規則都一樣），所以 rerank.py 的評估結果適用於網頁。"""
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

K = 10              # 先取 DINOv2 最像的 10 張照片
MIN_INLIERS = 15    # 最好的候選低於這個數，維持 DINOv2 原本的排名


def inliers(p0, p1):
    """兩組對應點 → 通過 RANSAC 基礎矩陣驗證的點數"""
    if len(p0) < 8:
        return 0
    _, mask = cv2.findFundamentalMat(np.float32(p0), np.float32(p1), cv2.USAC_MAGSAC, 3.0, 0.999, 10000)
    return 0 if mask is None else int(mask.sum())


class LocalMatcher:
    def __init__(self):
        from lightglue import LightGlue, SuperPoint
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.ext = SuperPoint(max_num_keypoints=2048).eval().to(self.device)
        self.lg = LightGlue(features="superpoint").eval().to(self.device)
        self.cache = {}                 # 資料庫照片的特徵點：第一次用到時才算，之後重複使用

    @torch.inference_mode()
    def feats(self, image):
        x = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        return self.ext.extract(torch.from_numpy(x).permute(2, 0, 1).float().div(255).to(self.device))

    def db_feats(self, path):
        if path not in self.cache:
            self.cache[path] = self.feats(Image.open(path))
        return self.cache[path]

    @torch.inference_mode()
    def count(self, f0, f1):
        m = self.lg({"image0": f0, "image1": f1})["matches"][0]
        return inliers(f0["keypoints"][0][m[:, 0]].cpu().numpy(), f1["keypoints"][0][m[:, 1]].cpu().numpy())


def rerank(db, vec, result, image, matcher, photos):
    """把 PhotoDB.locate 的結果用局部比對重新排序；回傳格式相同，多了 inliers 與 method"""
    sims, ids = db.index.search(vec.reshape(1, -1), K)
    fq = matcher.feats(image)
    best = {}                           # 每個位置：最多 inliers 的那張照片，以及在 DINOv2 的最佳名次
    for rank, (s, i) in enumerate(zip(sims[0], ids[0])):
        node, n = str(db.nodes[i]), matcher.count(fq, matcher.db_feats(photos / db.paths[i]))
        b = best.setdefault(node, {"location_id": node, "inliers": -1, "score": float(s),
                                   "photo": str(db.paths[i]), "rank": rank})
        if n > b["inliers"]:
            b["inliers"], b["photo"] = n, str(db.paths[i])
    top = max(b["inliers"] for b in best.values())
    if top < MIN_INLIERS:               # 局部比對也沒把握：維持 DINOv2 的排名
        cands = [{**c, "inliers": best.get(c["location_id"], {}).get("inliers")} for c in result["candidates"]]
        return {**result, "candidates": cands, "inliers": top, "method": "dinov2"}
    ranked = sorted(best.values(), key=lambda b: (-b["inliers"], b["rank"]))
    cands = [{"location_id": b["location_id"], "score": round(b["score"], 4), "photo": b["photo"],
              "inliers": b["inliers"]} for b in ranked[:3]]
    return {**result, "location_id": cands[0]["location_id"], "score": cands[0]["score"],
            "candidates": cands, "inliers": top, "method": "dinov2+lightglue"}
