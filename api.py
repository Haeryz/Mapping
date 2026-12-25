"""本機推論 API：uv run api.py（http://127.0.0.1:8000，文件在 /docs）"""
import io, itertools, os, threading
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated
from fastapi import FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from engine import BadImage, Engine
from core import DATA, photo_dir
from PIL import Image, ImageOps

MAX_BYTES = 30 * 1024 * 1024
WEB = ["http://localhost:3000", "http://127.0.0.1:3000"]
S = {}


@asynccontextmanager
async def lifespan(app):
    S["engine"] = e = Engine()
    ids = [n["id"] for n in e.fmap.places]
    S["routes"] = {(a, b): e.fmap.route(a, b) for a, b in itertools.product(ids, ids)}   # 只有 196 條，先算好
    S["photos"] = {str(p) for p in e.db.paths}
    threading.Thread(target=e.text, args=("門口",), daemon=True).start()     # 背景載入文字模型，第一次補描述才不用等
    yield
    e.pool.shutdown()
    S.clear()


app = FastAPI(title="致遠樓 1F 智慧導覽 API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=WEB, allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/health")
def health():
    e = S["engine"]
    return {"status": "ok", "device": e.device, "photos": len(e.db.nodes), "threshold": e.threshold}


@app.get("/map")
def floor_map():
    """平面圖的地點與尺寸"""
    m = S["engine"].fmap
    with Image.open(DATA / m.info["image"]) as im:
        w, h = im.size
    return {"building": m.info["building"], "floor": m.info["floor"], "width": w, "height": h, "note": m.info["meters_note"],
            "nodes": [{k: n.get(k) for k in ("id", "num", "name", "x", "y", "place")} for n in m.info["nodes"]]}


@app.get("/floorplan")
def floorplan():
    return FileResponse(DATA / S["engine"].fmap.info["image"], headers={"Cache-Control": "public, max-age=86400"})


@app.post("/localize")
def localize(image: Annotated[UploadFile, File()], description: Annotated[str, Form(max_length=300)] = "",
             threshold: Annotated[int | None, Form(ge=0, le=512)] = None):
    """照片（可加一句描述）→ 位置。score 是相似度、matches 是吻合點數，都不是機率。"""
    data = image.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "照片超過 30 MB")
    try:
        return S["engine"].localize(data, description, threshold)
    except BadImage as e:
        raise HTTPException(422, str(e)) from e


@app.get("/route")
def route(start: Annotated[str, Query()], destination: Annotated[str, Query()]):
    r = S["routes"].get((start, destination))
    if r is None:
        raise HTTPException(404, "沒有這個地點")
    return {"start_id": start, "destination_id": destination, **r}


@lru_cache(512)
def thumb(path):
    im = Image.open(photo_dir() / path)
    im.draft("RGB", (640, 640))
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((400, 400))
    b = io.BytesIO()
    im.save(b, "WEBP", quality=78)
    return b.getvalue()


@app.get("/photo/{path:path}")
def photo(path: str):
    """資料庫照片的縮圖。只提供資料庫裡有的照片。"""
    if path not in S["photos"]:
        raise HTTPException(404, "沒有這張照片")
    try:
        return Response(thumb(path), media_type="image/webp", headers={"Cache-Control": "public, max-age=86400"})
    except (OSError, FileNotFoundError) as e:
        raise HTTPException(404, "找不到照片原檔") from e


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("NAV_HOST", "127.0.0.1"), port=8000, log_level="warning", access_log=False)
