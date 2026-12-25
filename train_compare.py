"""用整份資料（237 張，14 個位置都有白天與晚上）訓練分類器，並與檢索、LightGlue 比較。

每張照片都用「另一個時段」訓練的模型來測：晚上訓練→白天測試、白天訓練→晚上測試。
超參數只在訓練那一半用交叉驗證選。特徵與 LightGlue 的逐張結果來自 data/friend（同學的完整資料）。
用法：uv run train_compare.py [資料夾]
"""
import sys, warnings
from pathlib import Path
from core import ROOT, PhotoDB
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import NearestCentroid
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from significance import cluster_test, holm, mcnemar, wilson

SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "friend"
LG = "DINOv2 + LightGlue（不訓練）"
C = [.1, 1, 10, 100, 1000]


def tuned(model, grid):
    return GridSearchCV(model, grid, cv=StratifiedKFold(5, shuffle=True, random_state=0), n_jobs=-1)


MODELS = {
    "類別中心": lambda: NearestCentroid(),
    "邏輯迴歸": lambda: tuned(LogisticRegression(max_iter=5000), {"C": C}),
    "SVM（線性）": lambda: tuned(SVC(kernel="linear"), {"C": C}),
    "SVM（RBF）": lambda: tuned(SVC(), {"C": C, "gamma": [.3, 1, 3]}),
    "LDA": lambda: tuned(LinearDiscriminantAnalysis(solver="lsqr"), {"shrinkage": [.1, .3, .5, .7, .9]}),
    "隨機森林": lambda: RandomForestClassifier(500, random_state=0, n_jobs=-1),
    "神經網路（MLP）": lambda: tuned(make_pipeline(StandardScaler(), PCA(60, random_state=0), MLPClassifier((128,), max_iter=1500, random_state=0)),
                                  {"mlpclassifier__alpha": [.01, 1, 10]}),
}


def load():
    a, b = (np.load(SRC / "data" / f"db_{k}.npz") for k in ("dinov2", "resnet50"))
    assert (a["paths"] == b["paths"]).all()
    both = np.hstack([a["vecs"], b["vecs"]]) / np.sqrt(2)
    return a["nodes"], a["conds"], a["paths"], {"DINOv2": a["vecs"], "ResNet50": b["vecs"], "DINOv2＋ResNet50": both}


def main():
    warnings.filterwarnings("ignore")
    y, cond, paths, feats = load()
    pred = {}
    for fname, X in feats.items():
        for name in ("檢索（不訓練）", *MODELS):
            p = np.empty(len(y), dtype=y.dtype)
            for train, test in (("night", "day"), ("day", "night")):
                tr, te = cond == train, cond == test
                if name.startswith("檢索"):
                    db = PhotoDB(X[tr], y[tr], cond[tr], paths[tr])
                    p[te] = [db.locate(v)["location_id"] for v in X[te]]
                else:
                    p[te] = MODELS[name]().fit(X[tr], y[tr]).predict(X[te])
            pred[f"{fname} {name}"] = p
            print(f"{fname} {name}: {(p == y).mean():.3f}", flush=True)
    d = pd.read_csv(SRC / "results" / "threshold_calibration.csv", encoding="utf-8-sig")
    d = d[d.known].set_index("photo").loc[paths]
    assert (d.true.to_numpy() == y).all()
    pred[LG] = d.pred_lg.to_numpy(str)
    check = (d.pred_global.to_numpy(str) == pred["DINOv2 檢索（不訓練）"]).mean()

    # LightGlue 沒把握（吻合點太少）時改問訓練過的模型；門檻只看訓練那一半
    head = "DINOv2＋ResNet50 邏輯迴歸"
    p, inl = pred[LG].copy(), d.inliers.to_numpy()
    for test in ("day", "night"):
        other, te = cond != test, cond == test
        score = lambda t: (np.where(inl >= t, pred[LG], pred[head]) == y)[other].mean()
        t = max([0, 15, 30, 50, 75, 100, 150, 200], key=lambda t: (score(t), -t))
        p[te] = np.where(inl >= t, pred[LG], pred[head])[te]
    pred["DINOv2 + LightGlue，沒把握時用邏輯迴歸"] = p

    ok = {k: v == y for k, v in pred.items()}
    order = sorted(ok, key=lambda k: -ok[k].mean())
    others = [k for k in order if k != LG]
    ps = dict(zip(others, holm([mcnemar(ok[LG], ok[k])[2] for k in others])))
    hard = np.isin(y, ["1F_03", "1F_04", "1F_07", "1F_08", "1F_09", "1F_10"])
    rows = []
    for k in order:
        lo, hi = wilson(ok[k].sum(), len(y))
        up, down, _ = mcnemar(ok[LG], ok[k])
        rows.append({"方法": k, "Top-1": f"{ok[k].mean() * 100:.1f}%", "95% CI": f"{lo * 100:.0f}–{hi * 100:.0f}",
                     "白天測試": f"{ok[k][cond == 'day'].mean() * 100:.1f}%", "晚上測試": f"{ok[k][cond == 'night'].mean() * 100:.1f}%",
                     "容易認錯的走廊錯題": f"{(~ok[k][hard]).sum()}/{hard.sum()}",
                     "LightGlue 對、它錯": "—" if k == LG else up, "它對、LightGlue 錯": "—" if k == LG else down,
                     "校正後 p": "—" if k == LG else "<0.001" if ps[k] < .001 else f"{ps[k]:.3f}",
                     "以位置為單位 p": "—" if k == LG else f"{cluster_test(ok[LG], ok[k], y)[1]:.3f}".replace("0.000", "<0.001")})
    T = pd.DataFrame(rows)
    out = ROOT / "results"
    T.to_csv(out / "train_compare.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({"photo": paths, "true": y, **pred}).to_csv(out / "train_compare_predictions.csv", index=False, encoding="utf-8-sig")
    md = "\n".join(["| " + " | ".join(T.columns) + " |", "|" + "---|" * len(T.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in T.itertuples(index=False)])
    (out / "train_compare.md").write_text(f"""# 整份資料：訓練分類器 vs 檢索 vs LightGlue（程式自動產生）

{len(y)} 張（白天 {(cond == 'day').sum()}、晚上 {(cond == 'night').sum()}），14 個位置。每張照片都用另一個時段的資料訓練或檢索，超參數只在訓練那一半選。

{md}

- LightGlue 的逐張結果由同學的程式產生（前 10 張重新排序），不是在這裡重跑。用同樣特徵重算的 DINOv2 檢索與其紀錄一致率 {check * 100:.1f}%。
- p 值是與「{LG}」成對比較，Holm 校正。
- EigenPlaces、LoFTR、SIFT 需要照片原檔，這份資料只有特徵，沒有列入。
""", "utf-8-sig")
    print(T.to_string(index=False)); print("一致率", check)


if __name__ == "__main__":
    main()
