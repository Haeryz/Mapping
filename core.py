"""致遠樓 1F 室內定位與導覽：共用核心（特徵擷取、定位、路線規劃）"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # 避免 Windows 上 torch 與 faiss 的 OpenMP 衝突
import json, math, re, sys
from pathlib import Path

if sys.platform == "darwin":           # macOS 必須先載入 torch 再載入 faiss，否則 OpenMP 衝突會讓程式當掉
    import torch  # noqa: F401
import faiss
import networkx as nx
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:                                   # iPhone 的 HEIC 照片
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = {
    "dinov2": os.environ.get("NAV_DINOV2", "facebook/dinov2-small"),
    "dinov2-base": "facebook/dinov2-base",
    "resnet50": os.environ.get("NAV_RESNET", "microsoft/resnet-50"),
}
TOP_K = 5            # 取最像的 5 張照片來投票
VOTE_TEMP = 0.05     # 越小，越相信最像的那一張
RERANK_K = 20        # 取最像的 20 張做局部特徵比對
RERANK_WEIGHT = .01  # 每個吻合點加多少相似度（只用同場次照片調整，見 evaluate.py）
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def torch_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def photo_dir() -> Path:
    """照片資料夾：環境變數 NAV_PHOTOS → 專案內 photos → 專案內 Day、Night → 桌面的「致遠樓1樓」"""
    options = [os.environ.get("NAV_PHOTOS"), ROOT / "photos",
               ROOT if (ROOT / "Day").is_dir() or (ROOT / "Night").is_dir() else None,
               Path.home() / "Desktop" / "致遠樓1樓",
               Path.home() / "OneDrive" / "Desktop" / "致遠樓1樓",
               Path.home() / "OneDrive" / "桌面" / "致遠樓1樓"]
    for p in options:
        if p and Path(p).is_dir():
            return Path(p)
    raise FileNotFoundError("找不到照片資料夾。請把「致遠樓1樓」放在桌面，或複製到專案內並改名為 photos。")


def photo_map():
    f = DATA / "photo_map.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else {"folders": {}, "photos": {}, "rotate": {}}


def list_photos(root: Path):
    """讀取 position_N/day、position_N/night，或 Day/pos N、Night/pos N 裡的照片。

    後者的資料夾編號與地圖編號不同，對照表在 data/photo_map.json。
    """
    rows, folders, moved = [], photo_map()["folders"], photo_map()["photos"]

    def add(folder, node, cond):
        rows.extend({"path": f, "node": moved.get(f.relative_to(root).as_posix(), node), "cond": cond} for f in folder.glob("*") if f.suffix.lower() in IMAGE_EXT)

    for d in root.iterdir():
        if m := re.fullmatch(r"position_(\d+)", d.name):
            for cond in ("day", "night"):
                add(d / cond, f"1F_{int(m[1]):02d}", cond)
        elif d.is_dir() and d.name.lower() in ("day", "night"):
            for p in d.iterdir():
                m = re.fullmatch(r"pos (\d+)", p.name)
                if m and m[1] in folders:
                    add(p, folders[m[1]], d.name.lower())
                elif m and any(p.glob("*")):
                    print(f"  注意：{d.name}/{p.name} 不在 data/photo_map.json 裡，已略過")
    return sorted(rows, key=lambda r: (r["node"], r["cond"], r["path"].name))


# ---------- 特徵擷取 ----------
class Encoder:
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, kind="dinov2"):
        import torch
        from transformers import AutoModel
        self.torch, self.kind = torch, kind
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(MODELS[kind]).eval().to(self.device)

    def __call__(self, images):
        """圖片清單 → (N, D) 單位長度特徵；直式與橫式分開處理，不裁切畫面"""
        out = [None] * len(images)
        prepared = [ImageOps.exif_transpose(im).convert("RGB") for im in images]
        for size in ((336, 448), (448, 336)):        # 都是 14 的倍數
            idx = [i for i, im in enumerate(prepared) if (im.width > im.height) == (size[0] > size[1])]
            if not idx:
                continue
            arr = np.stack([np.asarray(prepared[i].resize(size, Image.BICUBIC), np.float32) / 255 for i in idx])
            x = self.torch.from_numpy(((arr - self.MEAN) / self.STD).transpose(0, 3, 1, 2)).to(self.device)
            with self.torch.inference_mode():
                y = self.model(pixel_values=x)
                if self.kind != "resnet50":           # 整張圖的特徵 + 各區塊平均
                    h = y.last_hidden_state
                    parts = [h[:, 0], h[:, 1:].mean(1)]
                else:
                    parts = [y.pooler_output.flatten(1)]
                n = self.torch.nn.functional.normalize
                feat = n(self.torch.cat([n(p, dim=1) for p in parts], 1), dim=1).cpu().numpy()
            for i, v in zip(idx, feat):
                out[i] = v
        return np.stack(out).astype("float32")


# ---------- 影像資料庫 ----------
class PhotoDB:
    def __init__(self, vecs, nodes, conds, paths):
        self.vecs = np.ascontiguousarray(vecs, "float32")
        self.nodes, self.conds, self.paths = np.asarray(nodes), np.asarray(conds), np.asarray(paths)
        self.index = faiss.IndexFlatIP(self.vecs.shape[1])   # 單位向量的內積 = cosine similarity
        self.index.add(self.vecs)

    def subset(self, mask):
        return PhotoDB(self.vecs[mask], self.nodes[mask], self.conds[mask], self.paths[mask])

    # FAISS 在 Windows 無法寫入中文路徑，因此存成 npz，開啟時再建索引（兩百多張，瞬間完成）
    @staticmethod
    def file(kind):
        return DATA / f"db_{kind}.npz"

    def save(self, kind):
        np.savez(self.file(kind), vecs=self.vecs, nodes=self.nodes, conds=self.conds, paths=self.paths)

    @classmethod
    def load(cls, kind="dinov2"):
        z = np.load(cls.file(kind))
        return cls(z["vecs"], z["nodes"], z["conds"], z["paths"])

    def locate(self, vec, threshold=None, match=None, bonus=None):
        """回傳定位結果。score 是相似度，不是機率。

        match(i) 回傳查詢照片與第 i 張資料庫照片的吻合點數；有給的話，最像的 RERANK_K 張會依吻合點重新排序，
        門檻也改用吻合點數。bonus 是 {位置: 加分}，來自使用者的文字描述。
        """
        sims, ids = self.index.search(vec.reshape(1, -1), len(self.nodes))
        sims, ids = sims[0], ids[0]
        key, matches = sims.astype("float64"), np.zeros(len(ids), int)
        if match:
            matches[:RERANK_K] = [match(int(i)) for i in ids[:RERANK_K]]
            key = key + RERANK_WEIGHT * matches
        if bonus:
            key = key + np.array([bonus.get(str(n), 0) for n in self.nodes[ids]])
        if match or bonus:
            order = np.argsort(-key, kind="stable")
            sims, ids, key, matches = sims[order], ids[order], key[order], matches[order]
        best = {}
        for k, i in enumerate(ids):                  # 每個位置最像的一張
            best.setdefault(self.nodes[i], k)
        votes = dict.fromkeys(best, 0.0)
        for k, i in enumerate(ids[:TOP_K]):
            votes[self.nodes[i]] += math.exp((key[k] - key[0]) / VOTE_TEMP)
        ranked = sorted(best, key=lambda n: (-votes[n], best[n]))
        candidates = [{"location_id": str(n), "score": round(float(sims[best[n]]), 4),
                       "matches": int(matches[best[n]]) if match else None, "photo": str(self.paths[ids[best[n]]])}
                      for n in ranked]
        confidence = candidates[0]["matches" if match else "score"]
        ok = threshold is None or confidence >= threshold
        return {"location_id": candidates[0]["location_id"] if ok else None,
                "status": "localized" if ok else "rejected",
                "score": candidates[0]["score"], "matches": candidates[0]["matches"], "confidence": confidence,
                "candidates": candidates[:3], "top_photo_nodes": [str(self.nodes[i]) for i in ids[:TOP_K]]}


def load_threshold(kind="dinov2"):
    f = DATA / "threshold.json"
    return json.loads(f.read_text("utf-8")).get(kind) if f.exists() else None


# ---------- 地圖與路線 ----------
class FloorMap:
    def __init__(self, file=DATA / "map.json"):
        self.info = json.loads(Path(file).read_text("utf-8"))
        self.nodes = {n["id"]: n for n in self.info["nodes"]}
        self.scale = self.info["meters_per_px"]
        self.graph = nx.Graph()
        self.graph.add_nodes_from(self.nodes)
        for a, b in self.info["edges"]:
            self.graph.add_edge(a, b, weight=self.dist(a, b))

    def dist(self, a, b):
        a, b = self.nodes[a], self.nodes[b]
        return math.hypot(a["x"] - b["x"], a["y"] - b["y"]) * self.scale

    @property
    def places(self):
        return [n for n in self.info["nodes"] if n["place"]]

    def label(self, i):
        return f'{self.nodes[i]["num"]}　{self.nodes[i]["name"]}'

    def route(self, start, goal):
        path = nx.astar_path(self.graph, start, goal, heuristic=self.dist, weight="weight")
        meters = sum(self.dist(a, b) for a, b in zip(path, path[1:]))
        return {"path_nodes": path, "distance_estimate": round(meters, 1), "steps": self._steps(path)}

    def _simplify(self, path, tol=4.5):
        """去掉小於 tol 公尺的小轉折，讓文字指示不會太瑣碎（地圖上的線不變）"""
        if len(path) < 3:
            return path
        A, B = (self.nodes[i] for i in (path[0], path[-1]))
        dx, dy = B["x"] - A["x"], B["y"] - A["y"]
        length = math.hypot(dx, dy) or 1
        off = [abs(dx * (self.nodes[i]["y"] - A["y"]) - dy * (self.nodes[i]["x"] - A["x"])) / length * self.scale
               for i in path[1:-1]]
        k = max(range(len(off)), key=off.__getitem__)
        if off[k] <= tol:
            return [path[0], path[-1]]
        return self._simplify(path[:k + 2], tol)[:-1] + self._simplify(path[k + 1:], tol)

    def _steps(self, path):
        """把節點序列轉成「直走／左轉／右轉」的文字"""
        if len(path) < 2:
            return ["你已經在目的地了。"]
        name = lambda i: self.nodes[i]["name"]
        corners, legs, prev = self._simplify(path), [], None
        for a, b in zip(corners, corners[1:]):
            part = path[path.index(a):path.index(b) + 1]
            A, B = self.nodes[a], self.nodes[b]
            ang, turn = math.atan2(B["y"] - A["y"], B["x"] - A["x"]), None
            if prev is not None:
                d = math.degrees((ang - prev + math.pi) % (2 * math.pi) - math.pi)
                turn = "右轉" if d > 35 else "左轉" if d < -35 else None       # 圖片 y 軸向下
            if prev is None or turn:
                legs.append([turn, 0.0, []])
            legs[-1][1] += sum(self.dist(p, q) for p, q in zip(part, part[1:]))
            legs[-1][2] += [name(i) for i in part[1:] if self.nodes[i]["place"] and i != path[-1]]
            prev = ang
        out = []
        for turn, m, via in legs:
            head = f"{turn}後走" if turn else f"從「{name(path[0])}」出發，沿地圖上的橘線走"
            out.append(f"{head}約 {max(1, round(m))} 公尺" + (f"，經過「{'」「'.join(via)}」" if via else ""))
        out[-1] += f"，抵達「{name(path[-1])}」"
        return out

    def draw(self, path=None, start=None, goal=None):
        im = Image.open(DATA / self.info["image"]).convert("RGB")
        d = ImageDraw.Draw(im)
        pt = lambda i: (self.nodes[i]["x"], self.nodes[i]["y"])
        if path and len(path) > 1:
            d.line([pt(i) for i in path], fill="white", width=20, joint="curve")
            d.line([pt(i) for i in path], fill=(255, 122, 0), width=12, joint="curve")
        for n in self.places:
            i, (x, y) = n["id"], pt(n["id"])
            r, c = (34, (214, 40, 40)) if i == goal else (34, (20, 130, 70)) if i == start else (21, (70, 85, 105))
            d.ellipse((x - r, y - r, x + r, y + r), fill=c, outline="white", width=4)
            d.text((x, y), str(n["num"]), font=ImageFont.load_default(size=int(r * 1.15)), fill="white", anchor="mm")
        return im
