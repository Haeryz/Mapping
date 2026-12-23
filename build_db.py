"""把所有照片轉成特徵，建立影像資料庫。照片有增減時重跑一次即可。"""
import sys, time
from collections import Counter
import numpy as np
from PIL import Image
from core import MODELS, Encoder, PhotoDB, list_photos, photo_dir


def build(kind):
    root = photo_dir()
    rows = list_photos(root)
    if not rows:
        sys.exit(f"{root} 裡沒有 Day/pos N、Night/pos N（或 position_N/day、position_N/night）照片")
    print(f"\n[{kind}] 照片資料夾：{root}，共 {len(rows)} 張")
    print("載入模型（第一次會下載，請保持網路連線）…")
    if kind in MODELS:
        enc = Encoder(kind)
    else:
        from methods import ENCODERS
        enc = ENCODERS[kind]()
    vecs, t = [], time.time()
    for i in range(0, len(rows), 8):
        vecs.append(enc([Image.open(r["path"]) for r in rows[i:i + 8]]))
        print(f"\r  {min(i + 8, len(rows))}/{len(rows)}", end="", flush=True)
    db = PhotoDB(np.concatenate(vecs), [r["node"] for r in rows], [r["cond"] for r in rows],
                 [r["path"].relative_to(root).as_posix() for r in rows])
    db.save(kind)
    print(f"\n  完成，平均每張 {(time.time() - t) / len(rows):.2f} 秒")
    for n, c in sorted(Counter(zip(db.nodes, db.conds)).items()):
        if c < 5:
            print(f"  注意：{n[0]} 的 {n[1]} 照片只有 {c} 張")
    return enc, db


def build_local(db, kind="lightglue"):
    """每張照片的局部特徵，供重新排序使用"""
    from rerank import Reranker
    print(f"\n[{kind}] 擷取局部特徵…")
    r, root = Reranker(kind), photo_dir()
    for i, p in enumerate(db.paths, 1):
        r.add(p, Image.open(root / p))
        print(f"\r  {i}/{len(db.paths)}", end="", flush=True)
    print()
    if kind == "lightglue":
        r.save()
    return r


if __name__ == "__main__":
    build_local(build("dinov2")[1])
