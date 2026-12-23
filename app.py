"""致遠樓 1F 智慧導覽網頁：streamlit run app.py"""
import json, time
import streamlit as st
from PIL import Image
from core import Encoder, FloorMap, PhotoDB, load_threshold, photo_dir
from language import TextLocator
from rerank import Reranker

st.set_page_config(page_title="致遠樓 1F 智慧導覽", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="正在載入定位模型…")
def load():
    db, rerank = PhotoDB.load(), None
    if Reranker.FILE.exists():
        rerank = Reranker.load()
        if not set(db.paths) <= set(rerank.feats):       # 資料庫更新過但局部特徵沒有
            rerank = None
    return Encoder(), db, FloorMap(), rerank


@st.cache_resource(show_spinner="正在載入文字模型…")
def load_text():
    return TextLocator()


if not PhotoDB.file("dinov2").exists():
    st.error("還沒有影像資料庫。請先執行 2_build_and_evaluate.bat（Mac：uv run evaluate.py）。")
    st.stop()
enc, db, fmap, rerank = load()
places = [n["id"] for n in fmap.places]

with st.sidebar:
    st.header("設定")
    precise = st.toggle("精準模式（LightGlue）", rerank is not None, disabled=rerank is None,
                        help="逐點比對最像的 20 張照片，比較準。沒有顯示卡的電腦會比較慢，可以關掉。")
    if precise:
        threshold = st.slider("最少吻合點數", 0, 300, int(load_threshold("dinov2+lightglue") or 50),
                              help="低於這個值就不定位。預設值由評估程式算出。")
    else:
        threshold = st.slider("最低相似度", 0.0, 1.0, float(load_threshold() or 0.5), 0.01,
                              help="低於這個值就不定位。預設值由評估程式算出。")
    st.caption(f"資料庫：{len(db.nodes)} 張照片，{len(set(db.nodes))} 個位置")

st.title("致遠樓 1F 智慧導覽")
left, right = st.columns([2, 3], gap="large")
result = None

with left:
    st.subheader("1. 你在哪裡？")
    file = st.file_uploader("拍一張或上傳眼前的照片", type=["jpg", "jpeg", "png", "heic", "webp"])
    words = st.text_input("補一句描述（可不填）", placeholder="例如：我在 132 門口",
                          help="寫門牌號碼最有幫助。只寫「旁邊有樹」這類描述，在我們的測試裡沒有幫助。")
    if file:
        try:
            photo = Image.open(file)
            photo.load()
        except Exception:
            st.error("這個檔案打不開，請換一張照片。")
            st.stop()
        t = time.perf_counter()
        vec = enc([photo])[0]
        with st.spinner("正在比對照片…"):
            bonus = None
            if words.strip():
                weights = load_threshold("text_weight") or {}
                w = weights.get("DINOv2 + LightGlue" if precise else "DINOv2", 1)
                bonus = {k: w * v for k, v in load_text()(words).items()}
            result = db.locate(vec, threshold, rerank.query(photo, db) if precise else None, bonus)
        ms = (time.perf_counter() - t) * 1000
        st.image(photo, width=240)
        if result["status"] == "localized":
            st.success(f"你可能在：**{fmap.label(result['location_id'])}**")
        else:
            st.warning("無法可靠定位。請換個角度重拍，盡量拍到門牌、指標或門口，或在下方自己選起點。")
        st.caption(f"最像的 3 個位置（相似度不是機率，花費 {ms:.0f} ms）")
        for col, c in zip(st.columns(3), result["candidates"]):
            with col:
                try:
                    st.image(str(photo_dir() / c["photo"]))
                except Exception:
                    pass
                st.caption(f"{fmap.label(c['location_id'])}\n\n相似度 {c['score']:.2f}" + (f"，吻合 {c['matches']} 點" if precise else ""))

    found = result["location_id"] if result else None
    start = st.selectbox("起點（可以自己修改）", places, index=places.index(found) if found else None,
                         format_func=fmap.label, placeholder="上傳照片，或自己選",
                         key=f"start-{file.file_id if file else ''}-{found}")
    st.subheader("2. 要去哪裡？")
    goal = st.selectbox("目的地", places, index=None, format_func=fmap.label, placeholder="選擇目的地")

with right:
    st.subheader("路線")
    route = fmap.route(start, goal) if start and goal else None
    if route:
        if start != goal:
            st.markdown(f"約 **{route['distance_estimate']:.0f} 公尺**（{fmap.info['meters_note']}）")
        for i, s in enumerate(route["steps"], 1):
            st.markdown(f"{i}. {s}")
    else:
        st.info("選好起點和目的地後，這裡會顯示路線。")
    st.image(fmap.draw(route["path_nodes"] if route else None, start, goal))
    st.caption("綠色是起點，紅色是目的地。此為課程原型，不可作為無障礙或緊急疏散導航。")
    if result or route:
        out = {"location_id": start, "status": result["status"] if result else "manual",
               "score": result["score"] if result else None, "matches": result["matches"] if result else None,
               "candidates": result["candidates"] if result else [],
               "destination_id": goal, "path_nodes": route["path_nodes"] if route else [],
               "distance_estimate": route["distance_estimate"] if route else None}
        if result and start != result["location_id"]:
            out["status"] = "manual" if start else "rejected"
        with st.expander("JSON 輸出（給其他小組串接）"):
            st.json(out)
