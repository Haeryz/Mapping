"""致遠樓 1F 智慧導覽網頁：streamlit run app.py"""
import json, time
import streamlit as st
from PIL import Image
from core import ROOT, Encoder, FloorMap, PhotoDB, load_threshold, photo_dir

st.set_page_config(page_title="致遠樓 1F 智慧導覽", page_icon="🧭", layout="wide")


@st.cache_resource(show_spinner="正在載入定位模型…")
def load():
    return Encoder(), PhotoDB.load(), FloorMap()


@st.cache_resource(show_spinner="正在載入局部比對模型（LightGlue）…")      # 新增
def load_matcher():
    """沒裝 lightglue 或權重下載失敗時回傳錯誤訊息；網頁照常運作，只是不能精細比對"""
    try:
        from local_match import LocalMatcher
        return LocalMatcher()
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def load_suggested():                                                     # 新增
    """validate_threshold.py 算出的建議門檻；沒有這個檔案時回傳空的，改用內建預設值"""
    f = ROOT / "results" / "threshold_suggested.json"
    return json.loads(f.read_text("utf-8")) if f.exists() else {}


if not PhotoDB.file("dinov2").exists():
    st.error("還沒有影像資料庫。請先執行 2_build_and_evaluate.bat。")
    st.stop()
enc, db, fmap = load()
places = [n["id"] for n in fmap.places]

with st.sidebar:
    st.header("設定")
    matcher = load_matcher()                                              # 新增
    if isinstance(matcher, str):
        fine = False
        st.caption(f"無法使用精細比對：{matcher}")
    else:
        fine = st.toggle("精細比對（LightGlue）", value=True,
                         help="DINOv2 先挑出最像的 10 張照片，再比對門框、門牌等細節重新排序。"
                              "測試照片 Top-1 由 74% 提升到 86%，每張多約 0.25 秒。")
    sug = load_suggested()                                                # 新增
    rule = st.radio("拒絕依據", ["配對點數", "相似度"], horizontal=True,   # 修改：配對點數放第一個 = 預設
                    help="兩種門檻都用日夜交叉資料選定，再用測試照片驗證；"
                         "配對點數在測試照片上表現較好（給答案 79%、準確率 95%、陌生地點拒絕 84%）。") if fine else "相似度"
    if rule == "相似度":
        # 修改：開啟精細比對時用 0.79，關閉時用原本的 0.805
        default = sug.get("dinov2_lightglue") if fine else None
        threshold = st.slider("最低相似度", 0.0, 1.0, float(default or load_threshold() or 0.5), 0.01,
                              help="低於這個值就不定位。開啟或關閉精細比對時，預設值不同（皆由驗證程式算出）。",
                              key=f"sim-{fine}")
    else:
        # 修改：預設 170（validate_threshold.py 驗證過），範圍放寬到 400
        min_inliers = st.slider("最少配對點數", 0, 400, int(sug.get("inliers", 170)), 5,
                                help="通過幾何驗證的配對點少於這個數就不定位。預設值由 validate_threshold.py 算出。")
    st.caption(f"資料庫：{len(db.nodes)} 張照片，{len(set(db.nodes))} 個位置")

st.title("致遠樓 1F 智慧導覽")
left, right = st.columns([2, 3], gap="large")
result = None

with left:
    st.subheader("1. 你在哪裡？")
    file = st.file_uploader("拍一張或上傳眼前的照片", type=["jpg", "jpeg", "png", "heic", "webp"])
    if file:
        try:
            photo = Image.open(file)
            photo.load()
        except Exception:
            st.error("這個檔案打不開，請換一張照片。")
            st.stop()
        t = time.perf_counter()
        vec = enc([photo])[0]
        result = db.locate(vec)                                           # 修改：先不帶門檻
        if fine:                                                          # 新增：局部比對重新排序
            from local_match import rerank
            result = rerank(db, vec, result, photo, matcher, photo_dir())
        ok = result["score"] >= threshold if rule == "相似度" else result["inliers"] >= min_inliers
        result["status"] = "localized" if ok else "rejected"
        result["location_id"] = result["candidates"][0]["location_id"] if ok else None
        ms = (time.perf_counter() - t) * 1000
        st.image(photo, width=240)
        if result["status"] == "localized":
            st.success(f"你可能在：**{fmap.label(result['location_id'])}**")
        else:
            st.warning("無法可靠定位。請換個角度重拍，盡量拍到門牌、指標或門口，或在下方自己選起點。")
        method = "DINOv2 + LightGlue" if result.get("method") == "dinov2+lightglue" else "DINOv2"   # 新增
        st.caption(f"最像的 3 個位置（{method}；相似度不是機率；花費 {ms:.0f} ms）")
        for col, c in zip(st.columns(3), result["candidates"]):
            with col:
                try:
                    st.image(str(photo_dir() / c["photo"]))
                except Exception:
                    pass
                extra = f"，配對點 {c['inliers']}" if c.get("inliers") is not None else ""   # 新增
                st.caption(f"{fmap.label(c['location_id'])}\n\n相似度 {c['score']:.2f}{extra}")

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
               "score": result["score"] if result else None,
               "inliers": result.get("inliers") if result else None,                        # 新增
               "method": result.get("method", "dinov2") if result else None,                # 新增
               "candidates": result["candidates"] if result else [],
               "destination_id": goal, "path_nodes": route["path_nodes"] if route else [],
               "distance_estimate": route["distance_estimate"] if route else None}
        if result and start != result["location_id"]:
            out["status"] = "manual" if start else "rejected"
        with st.expander("JSON 輸出（給其他小組串接）"):
            st.json(out)
