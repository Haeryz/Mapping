"""局部特徵比對：用 ORB 或 LightGlue 檢查兩張照片是不是拍到同一個地方。

DINOv2 只看整體像不像；這裡逐點配對，再用對極幾何（RANSAC）剔除不合理的配對，剩下的數量就是「內點數」。
"""
from core import DATA, torch_device      # 先載入 core（macOS 的 torch／faiss 載入順序）
import cv2
import numpy as np
from PIL import Image, ImageOps

LONG_SIDE = 640          # 比對前把長邊縮到這個大小
LIGHTGLUE = "ETH-CVG/lightglue_superpoint"


def to_gray(im):
    im = ImageOps.exif_transpose(im).convert("L")
    s = LONG_SIDE / max(im.size)
    return np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.BICUBIC))


def inliers(a, b):
    """符合同一組對極幾何的配對數"""
    if len(a) < 8:
        return 0
    cv2.setRNGSeed(0)                    # 每次結果一致
    try:
        _, mask = cv2.findFundamentalMat(np.float32(a), np.float32(b), cv2.USAC_MAGSAC, 2.0, 0.999, 5000)
    except cv2.error:                    # 配對點退化（例如幾乎共線）時 OpenCV 會直接報錯
        return 0
    return 0 if mask is None else int(mask.sum())


class ORB:
    def __init__(self):
        self.orb = cv2.ORB_create(2000, fastThreshold=7)      # 夜間照片對比低，門檻放寬
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def features(self, im):
        kp, desc = self.orb.detectAndCompute(to_gray(im), None)
        return np.float32([k.pt for k in kp]).reshape(-1, 2), desc

    def match(self, a, b):
        (ka, da), (kb, db) = a, b
        if len(ka) < 8 or len(kb) < 8:
            return 0
        good = [m[0] for m in self.bf.knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < .8 * m[1].distance]
        return inliers(ka[[m.queryIdx for m in good]], kb[[m.trainIdx for m in good]])


class LightGlue:
    """SuperPoint 特徵點 + LightGlue 配對。特徵點每張照片只算一次。"""
    MIN_SCORE = 0.2

    def __init__(self, max_keypoints=1024):
        import torch
        from transformers import AutoModel
        self.torch, self.device, self.k = torch, torch_device(), max_keypoints
        self.model = AutoModel.from_pretrained(LIGHTGLUE).eval().to(self.device)

    @staticmethod
    def half_copy(model, dtype, layers):
        """只留配對部分、固定層數的複本（不做提早停止，GPU 才不用一直等 CPU）"""
        import copy
        m = copy.deepcopy(model).to(dtype).eval()
        m.num_layers, m.depth_confidence, m.width_confidence = layers, -1, -1
        return m

    def features(self, im):
        g = to_gray(im)
        x = self.torch.from_numpy(g.astype("float32") / 255)[None, None].repeat(1, 3, 1, 1).to(self.device)
        with self.torch.inference_mode():
            kp, score, desc, mask = self.model.keypoint_detector(x)[:4]
        keep = mask[0].bool().cpu().numpy()
        order = np.argsort(-score[0].cpu().numpy()[keep])[:self.k]
        size = np.float32([g.shape[1], g.shape[0]])
        # 置中到 LONG_SIDE 的正方形，直式與橫式照片才能互相比對
        kp = kp[0].cpu().numpy()[keep][order] * size + (LONG_SIDE - size) / 2
        return kp.astype("float32"), desc[0].cpu().numpy()[keep][order]

    def match(self, a, b):
        (ka, da), (kb, db) = a, b
        if len(ka) < 8 or len(kb) < 8:
            return 0
        n = max(len(ka), len(kb))
        kp, desc, mask = np.zeros((1, 2, n, 2), "float32"), np.zeros((1, 2, n, da.shape[1]), "float32"), np.zeros((1, 2, n), "int64")
        for i, (k, d) in enumerate((a, b)):
            kp[0, i, :len(k)], desc[0, i, :len(k)], mask[0, i, :len(k)] = k, d, 1
        t = lambda x: self.torch.from_numpy(x).to(self.device)
        with self.torch.inference_mode():
            m, s = self.model._match_image_pair(t(kp), t(desc), LONG_SIDE, LONG_SIDE, mask=t(mask))[:2]
        m, s = m.reshape(1, 2, -1)[0, 0].cpu().numpy(), s.reshape(1, 2, -1)[0, 0].cpu().numpy()
        i = np.where((m > -1) & (m < len(kb)) & (s > self.MIN_SCORE))[0]
        i = i[i < len(ka)]
        return inliers(ka[i], kb[m[i]])


MATCHERS = {"orb": ORB, "lightglue": LightGlue}


class Reranker:
    """記住資料庫每張照片（以路徑為鍵）的局部特徵，提供 PhotoDB.locate 需要的 match 函式"""
    FILE = DATA / "local_lightglue.npz"

    def __init__(self, kind="lightglue"):
        self.matcher, self.feats = MATCHERS[kind](), {}

    def add(self, path, im):
        self.feats[str(path)] = self.matcher.features(im)

    def query(self, im, db):
        q = self.matcher.features(im)
        return lambda i: self.matcher.match(q, self.feats[str(db.paths[i])])

    def save(self):
        paths = list(self.feats)
        np.savez(self.FILE, paths=np.array(paths), counts=[len(self.feats[p][0]) for p in paths],
                 kp=np.concatenate([self.feats[p][0] for p in paths]),
                 desc=np.concatenate([self.feats[p][1] for p in paths]).astype("float16"))

    @classmethod
    def load(cls):
        self, z = cls(), np.load(cls.FILE)
        cut = np.cumsum(z["counts"])[:-1]
        self.feats = dict(zip(z["paths"].tolist(), zip(np.split(z["kp"], cut), np.split(z["desc"].astype("float32"), cut))))
        return self
