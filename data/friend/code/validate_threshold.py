"""驗證拒絕門檻：用日夜交叉資料決定門檻，再到測試照片上檢查（測試照片完全不參與選門檻）。

比較三種拒絕依據：
  A. 相似度（只用 DINOv2）         ← 目前 data/threshold.json 的做法，應該會得到相同的值
  B. 相似度（開啟 LightGlue 精細比對後）
  C. 配對點數 inliers（開啟 LightGlue）
步驟：
  1. 日夜交叉：晚上照片查白天資料庫、白天照片查晚上資料庫。
     「已知位置」= 正常查詢；「未知位置」= 把正確位置整個移出資料庫再查，此時應該拒絕。
  2. 選門檻：讓「已知位置接受率 − 未知位置接受率」最大（與 evaluate.py 相同的規則）。
  3. 拿選好的門檻到測試照片上驗證。

用法：python validate_threshold.py [測試資料夾]
本程式不會修改 data/threshold.json，建議值另存在 results/threshold_suggested.json。
"""
import json
import numpy as np
import pandas as pd
from PIL import Image
from core import DATA, ROOT, Encoder, PhotoDB, photo_dir
from eval_test import list_test, table, test_dir
from local_match import LocalMatcher, rerank

OUT = ROOT / "results"
SETS = [("晚上照片 → 白天資料庫", "night", "day"), ("白天照片 → 晚上資料庫", "day", "night")]
RULES = {"sim_global": "A. 相似度（只用 DINOv2）", "sim_lg": "B. 相似度（+LightGlue）", "inliers": "C. 配對點數（+LightGlue）"}
PRED = {"sim_global": "pred_global", "sim_lg": "pred_lg", "inliers": "pred_lg"}   # 每種依據對應的預測


def fmt(rule, t):
    return f"{t:.0f}" if rule == "inliers" else f"{t:.3f}"


def query(db, vec, image, matcher, photos):
    """同一張照片：DINOv2 的結果，以及 LightGlue 重新排序後的結果（與網頁相同）"""
    g = db.locate(vec)
    r = rerank(db, vec, g, image, matcher, photos)
    return {"pred_global": g["location_id"], "sim_global": g["score"],
            "pred_lg": r["location_id"], "sim_lg": r["score"], "inliers": r["inliers"]}


def pick(known, unknown):
    """門檻：讓「已知位置接受率 − 未知位置接受率」最大"""
    grid = np.unique(np.r_[known, unknown])
    return float(max(grid, key=lambda t: (known >= t).mean() - (unknown >= t).mean()))


def auc(known, unknown):
    """隨機抽一張已知、一張未知，已知那張分數較高的機率（1 = 完全分得開，0.5 = 跟亂猜一樣）"""
    k, u = np.asarray(known, float)[:, None], np.asarray(unknown, float)[None, :]
    return float((k > u).mean() + 0.5 * (k == u).mean())


def evaluate_at(df, rule, t):
    """在門檻 t 下的表現"""
    K, U = df[df.known], df[~df.known]
    acc, right = K[rule] >= t, K[PRED[rule]] == K.true
    return {"已知位置接受率": acc.mean(),
            "接受後的準確率": right[acc].mean() if acc.any() else float("nan"),
            "答對且接受": (acc & right).mean(),
            "未知位置拒絕率": (U[rule] < t).mean() if len(U) else float("nan")}


def main():
    photos, db, matcher = photo_dir(), PhotoDB.load("dinov2"), LocalMatcher()

    # 1. 日夜交叉（DINOv2 特徵直接用資料庫裡已經算好的）
    rows = []
    for name, q, r in SETS:
        ref = db.subset(db.conds == r)
        without = {n: ref.subset(ref.nodes != n) for n in set(ref.nodes)}
        idx = np.where(db.conds == q)[0]
        for j, i in enumerate(idx):
            img, v = Image.open(photos / db.paths[i]), db.vecs[i]
            base = {"set": name, "photo": str(db.paths[i]), "true": str(db.nodes[i])}
            rows.append({**base, "known": True, **query(ref, v, img, matcher, photos)})
            rows.append({**base, "known": False, **query(without[db.nodes[i]], v, img, matcher, photos)})
            print(f"\r  {name}：{j + 1}/{len(idx)}", end="", flush=True)
        print()
    C = pd.DataFrame(rows)

    thr, cal = {}, []
    for rule, title in RULES.items():
        K, U = C[C.known][rule].to_numpy(), C[~C.known][rule].to_numpy()
        thr[rule] = pick(K, U)
        one_way = []                                 # 穩定性：只用單一方向的資料選門檻
        for name, *_ in SETS:
            S = C[C.set == name]
            one_way.append(fmt(rule, pick(S[S.known][rule].to_numpy(), S[~S.known][rule].to_numpy())))
        cal.append([title, f"{auc(K, U):.3f}", fmt(rule, thr[rule]), " / ".join(one_way),
                    *evaluate_at(C, rule, thr[rule]).values()])
    Cal = pd.DataFrame(cal, columns=["拒絕依據", "AUC", "門檻", "單一方向選出的門檻（晚→白 / 白→晚）",
                                     "已知位置接受率", "接受後的準確率", "答對且接受", "未知位置拒絕率"])

    # 2. 測試照片：完整資料庫（白天＋晚上，與網頁相同）
    root = test_dir()
    tests = list_test(root)
    extra = sorted((DATA / "unknown").glob("*.jpg"))      # 南側電梯口（橫拍）
    items = [(t["path"], t["path"].relative_to(root).as_posix(), t["true"]) for t in tests] + \
            [(p, f"data/unknown/{p.name}", "unknown") for p in extra]
    enc = Encoder("dinov2")
    vecs = np.concatenate([enc([Image.open(p) for p, *_ in items[i:i + 8]]) for i in range(0, len(items), 8)])
    nodb = {n: db.subset(db.nodes != n) for n in set(db.nodes)}
    trows = []
    for k, ((path, photo, true), v) in enumerate(zip(items, vecs)):
        img = Image.open(path)
        if true == "unknown":
            trows.append({"photo": photo, "true": true, "known": False, "kind": "真的未收錄",
                          **query(db, v, img, matcher, photos)})
        else:
            trows.append({"photo": photo, "true": true, "known": True, "kind": "已知位置",
                          **query(db, v, img, matcher, photos)})
            trows.append({"photo": photo, "true": true, "known": False, "kind": "模擬未收錄",
                          **query(nodb[true], v, img, matcher, photos)})
        print(f"\r  測試照片：{k + 1}/{len(items)}", end="", flush=True)
    print()
    T = pd.DataFrame(trows)
    real = T[T.kind == "真的未收錄"]
    TT = T[T.kind != "真的未收錄"]

    K = TT[TT.known]
    res = [["不拒絕（只用 DINOv2）", "—", 1.0, (K.pred_global == K.true).mean(), (K.pred_global == K.true).mean(), 0.0, 0.0],
           ["不拒絕（+LightGlue）", "—", 1.0, (K.pred_lg == K.true).mean(), (K.pred_lg == K.true).mean(), 0.0, 0.0]]
    for rule, title in RULES.items():
        t = thr[rule]
        res.append([title, fmt(rule, t), *evaluate_at(TT, rule, t).values(),
                    (real[rule] < t).mean() if len(real) else float("nan")])
    Res = pd.DataFrame(res, columns=["拒絕依據", "門檻", "已知位置接受率", "接受後的準確率", "答對且接受",
                                     "模擬未收錄拒絕率", "真的未收錄拒絕率"])

    C.to_csv(OUT / "threshold_calibration.csv", index=False, encoding="utf-8-sig")
    T.to_csv(OUT / "threshold_test.csv", index=False, encoding="utf-8-sig")
    (OUT / "threshold_suggested.json").write_text(json.dumps(
        {"dinov2": round(thr["sim_global"], 4), "dinov2_lightglue": round(thr["sim_lg"], 4),
         "inliers": int(thr["inliers"])}, indent=1), "utf-8")

    lines = ["# 拒絕門檻驗證（程式自動產生）", "",
             "門檻只用日夜交叉資料決定，測試照片完全沒有參與。「未知位置」是把正確位置整個移出資料庫後再查詢，此時應該拒絕。", "",
             "## 1. 用日夜交叉資料選門檻", table(Cal), "",
             "- AUC：隨機抽一張已知、一張未知，已知那張分數較高的機率；越接近 1 越能分辨。",
             "- 單一方向選出的門檻若差很多，表示門檻不穩定。", "",
             f"## 2. 在測試照片上驗證（已知位置 {len(K)} 張；模擬未收錄 {int((TT.kind == '模擬未收錄').sum())} 次；"
             f"真的未收錄 {len(real)} 張）", table(Res), "",
             "- 答對且接受：所有已知位置照片中，「系統有給答案而且答對」的比例。",
             "- 真的未收錄目前只有 data/unknown 的南側電梯口照片（橫拍，資料庫全是直拍），結果可能偏樂觀。", "",
             "## 限制",
             "- 模擬的未知位置仍在同一棟樓、同一種裝潢，比真正陌生的地方更難拒絕；但也可能與真實情況不同。",
             "- 門檻規則只看「接受與否」，沒有直接懲罰「接受但答錯」。"]
    (OUT / "threshold_report.md").write_text("\n".join(lines), "utf-8-sig")
    print("\n" + Cal.to_string(index=False) + "\n\n" + Res.to_string(index=False))
    print(f"\n建議門檻：{OUT / 'threshold_suggested.json'}（沒有修改 data/threshold.json）")


if __name__ == "__main__":
    main()