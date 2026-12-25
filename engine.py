"""給 API 用的快速推論引擎。準確率與 rerank.py 的完整版相同（見 bench_api.py），但快很多：

1. 20 張候選照片一次送進 GPU 比對，不再一張一張來。
2. LightGlue 只跑前 3 層（共 9 層，每層都能輸出配對）、每張照片取最明顯的 512 個特徵點，並用半精度。
3. 資料庫特徵一直放在 GPU 上；模型在啟動時載入並暖機。
4. 同一張照片只算一次：改描述或門檻時直接用上次的結果。
"""
import hashlib, io, json, threading, time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from core import DATA, RERANK_K, Encoder, FloorMap, PhotoDB, load_threshold, torch_device
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from language import TextLocator
from rerank import LONG_SIDE, LightGlue, Reranker, inliers

LAYERS, KEYPOINTS, MIN_SCORE, THRESHOLD_KEY = 3, 512, .2, "api"
CACHE = 64


class BadImage(ValueError):
    pass


def decode(data: bytes):
    """讀照片並轉正。JPEG 直接解成較小的尺寸，手機的千萬畫素照片才不會慢。"""
    try:
        im = Image.open(io.BytesIO(data))
        if im.width * im.height > 100_000_000:
            raise BadImage("照片尺寸太大")
        im.draft("RGB", (1024, 1024))
        return ImageOps.exif_transpose(im).convert("RGB")
    except BadImage:
        raise
    except Exception as e:
        raise BadImage("無法讀取這個檔案，請換一張照片") from e


class Engine:
    def __init__(self):
        cv2.setNumThreads(1)                               # 幾何驗證用自己的執行緒池平行處理
        self.device = torch_device()
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.db, self.fmap = PhotoDB.load(), FloorMap()
        self.encoder = Encoder()
        self.encoder.device = self.device
        self.encoder.model.to(self.device)
        r = Reranker.load()
        missing = [p for p in self.db.paths if str(p) not in r.feats]
        if missing:
            raise RuntimeError("局部特徵與資料庫不一致，請重跑 evaluate.py")
        self.points = r.matcher                            # SuperPoint（全精度）
        self.glue = LightGlue.half_copy(r.matcher.model, self.dtype, LAYERS)
        n = len(self.db.paths)
        self.count = np.zeros(n, int)
        kp, desc = np.zeros((n, KEYPOINTS, 2), "float32"), np.zeros((n, KEYPOINTS, 256), "float32")
        for i, p in enumerate(self.db.paths):              # 特徵點已依明顯程度排序
            k, d = r.feats[str(p)]
            m = self.count[i] = min(len(k), KEYPOINTS)
            kp[i, :m], desc[i, :m] = k[:m], d[:m]
        self.kp = kp
        self.gkp, self.gdesc = (torch.from_numpy(x).to(self.device, self.dtype) for x in (kp, desc))
        self.gmask = torch.arange(KEYPOINTS, device=self.device)[None] < torch.from_numpy(self.count).to(self.device)[:, None]
        self.pool, self.gpu = ThreadPoolExecutor(8), threading.Lock()
        self.cache, self._text, self._text_lock = OrderedDict(), None, threading.Lock()
        self.threshold = load_threshold(THRESHOLD_KEY) or 40
        self.text_weight = (load_threshold("text_weight") or {}).get("DINOv2 + LightGlue", 1)
        for i in range(3):                                 # 暖機
            self.features(Image.fromarray(np.random.default_rng(i).integers(0, 255, (1440, 1080, 3), "uint8")))
            self.match(kp[i, :self.count[i]], desc[i, :self.count[i]], np.arange(RERANK_K) + i)

    # ---------- 模型 ----------
    def features(self, im):
        return self.encoder([im])[0], *(x[:KEYPOINTS] for x in self.points.features(im))

    def match(self, kp, desc, ids):
        """查詢照片與多張資料庫照片的吻合點數"""
        q = len(kp)
        if q < 8:
            return np.zeros(len(ids), int)
        n, b = max(q, int(self.count[ids].max())), len(ids)
        t = torch.as_tensor(ids, device=self.device)
        K, D = self.gkp.new_zeros((b, 2, n, 2)), self.gdesc.new_zeros((b, 2, n, 256))
        M = torch.zeros((b, 2, n), dtype=torch.int64, device=self.device)
        K[:, 0, :q], D[:, 0, :q] = (torch.from_numpy(x).to(self.device, self.dtype) for x in (kp, desc))
        M[:, 0, :q] = 1
        K[:, 1], D[:, 1], M[:, 1] = self.gkp[t, :n], self.gdesc[t, :n], self.gmask[t, :n]
        with torch.inference_mode():
            m, s = self.glue._match_image_pair(K, D, LONG_SIDE, LONG_SIDE, mask=M)[:2]
            m, s = torch.stack([m.reshape(b, 2, n)[:, 0].float(), s.reshape(b, 2, n)[:, 0].float()]).cpu().numpy()
        m = m.astype(int)

        def verify(r):
            i = np.where((m[r, :q] > -1) & (m[r, :q] < self.count[ids[r]]) & (s[r, :q] > MIN_SCORE))[0]
            return inliers(kp[i], self.kp[ids[r]][m[r][i]])
        return np.fromiter(self.pool.map(verify, range(b)), int, b)

    def candidates(self, vec, kp, desc, allowed=None):
        """DINOv2 最像的 20 張 → {資料庫編號: 吻合點數}。allowed 只在評估時用。"""
        db = self.db if allowed is None else self.db.subset(allowed)
        ids = db.index.search(vec[None], min(RERANK_K, len(db.nodes)))[1][0]
        real = ids if allowed is None else np.where(allowed)[0][ids]
        with self.gpu:
            return db, dict(zip(ids.tolist(), self.match(kp, desc, real).tolist()))

    def text(self, words):
        with self._text_lock:
            self._text = self._text or TextLocator()
        return {k: self.text_weight * v for k, v in self._text(words).items()}

    # ---------- 對外 ----------
    def localize(self, data: bytes, text="", threshold=None):
        t0 = time.perf_counter()
        key, hit = hashlib.blake2b(data, digest_size=16).digest(), True
        found = self.cache.get(key)
        if found is None:
            hit, im = False, decode(data)
            t1 = time.perf_counter()
            with self.gpu:
                f = self.features(im)
            t2 = time.perf_counter()
            _, matches = self.candidates(*f)
            found = f[0], matches, {"decode": t1 - t0, "features": t2 - t1, "matching": time.perf_counter() - t2}
            self.cache[key] = found
            while len(self.cache) > CACHE:
                self.cache.popitem(last=False)
        vec, matches, times = found
        r = self.db.locate(vec, self.threshold if threshold is None else threshold, matches.get,
                           self.text(text) if text.strip() else None)
        ms = {k: round(v * 1000, 1) for k, v in times.items()} if not hit else {}
        return {**{k: r[k] for k in ("location_id", "status", "score", "matches", "candidates")},
                "timing_ms": {**ms, "total": round((time.perf_counter() - t0) * 1000, 1)}, "cached": hit}
