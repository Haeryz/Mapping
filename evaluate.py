"""評估定位準確率：不同方法、不同方向與時間、容易認錯的走廊、加入文字描述，以及樣本數夠不夠。

  同場次  ：晚上的照片，每次抽一張來查其他張。門檻與重新排序的權重用它決定，成績偏樂觀。
  不同時間：白天的照片查晚上的資料庫。最接近實際使用。
  方向未收錄：同場次，但再拿掉前後相鄰的兩張（站在原地轉圈拍，相鄰的畫面會重疊），資料庫裡就沒有那個方向的照片。
              這是壓力測試，看資料庫沒拍到的方向會怎樣，不是一般使用情況。

uv run evaluate.py          第一次約 20 分鐘（EfficientLoFTR 最久，沒有顯示卡會更慢），之後有快取
uv run evaluate.py --fast   略過還沒算過的 EfficientLoFTR
"""
import fnmatch, json, sys, time
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from build_db import build, build_local
from core import DATA, IMAGE_EXT, ROOT, FloorMap, photo_dir, photo_map
from language import TextLocator, room_numbers
from methods import PairCache

from significance import cluster_test, holm, mcnemar, photos_needed, wilson

OUT = ROOT / "results"
METHODS = {  # 名稱: (整張圖特徵, 局部比對)
    "ResNet50": ("resnet50", None), "CLIP": ("clip", None), "EigenPlaces": ("eigenplaces", None),
    "DINOv2-Base": ("dinov2-base", None), "DINOv2": ("dinov2", None),
    "DINOv2 + ORB": ("dinov2", "orb"), "DINOv2 + SIFT": ("dinov2", "sift"),
    "DINOv2 + LoFTR": ("dinov2", "loftr"), "DINOv2 + LightGlue": ("dinov2", "lightglue"),
    "EigenPlaces + LightGlue": ("eigenplaces", "lightglue")}
BASE, BEST = "DINOv2", "DINOv2 + LightGlue"
REJECT = ["DINOv2", "DINOv2 + ORB", "DINOv2 + SIFT", "DINOv2 + LightGlue"]      # 另外評估「拒絕定位」的方法
TESTS = {"same": "同場次", "time": "不同時間", "direction": "方向未收錄"}
# 容易認錯的走廊：依平面圖事先選定（同一條走廊、門面相似），不是看哪些照片答錯才挑，否則進步會被高估
HARD = {"北側走廊": ["1F_07", "1F_08", "1F_09", "1F_10"], "東側走廊": ["1F_03", "1F_04"]}
HARD_ALL = sum(HARD.values(), [])
WEIGHTS = [.05, .1, .2, .5, 1, 2, 4]
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Heiti TC", "Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def open_photo(path):
    im = Image.open(path)
    for pattern, deg in photo_map()["rotate"].items():
        if fnmatch.fnmatch(path.name, pattern):
            im = im.rotate(deg, expand=True)
    return im


def neighbours(db):
    """每張照片在同一位置、同一批裡的前一張與後一張（頭尾相接）"""
    out = {}
    for key in set(zip(db.nodes, db.conds)):
        idx = [i for i in np.argsort(db.paths) if (db.nodes[i], db.conds[i]) == key]
        out.update({i: {idx[k - 1], idx[(k + 1) % len(idx)]} for k, i in enumerate(idx)})
    return out


def ask(db, q, mask, pairs=None, bonus=None):
    idx = np.where(mask)[0]
    return db.subset(mask).locate(db.vecs[q], match=(lambda i: pairs(q, idx[i])) if pairs else None, bonus=bonus)


def run(db, tasks, pairs=None, unknown=False):
    """tasks：[(測試, 查詢照片, 可用的資料庫照片)]。unknown：再把正確位置整個移除查一次，模擬「資料庫沒有的地方」"""
    rows = []
    for n, (test, q, mask) in enumerate(tasks, 1):
        true = db.nodes[q]
        r = ask(db, q, mask, pairs)
        rows.append({"test": test, "photo": db.paths[q], "true": true, "pred": r["location_id"], "confidence": r["confidence"],
                     "top1": r["location_id"] == true, "top3": true in [c["location_id"] for c in r["candidates"]],
                     "recall5": true in r["top_photo_nodes"]})
        if unknown:
            rows[-1]["unknown_confidence"] = ask(db, q, mask & (db.nodes != true), pairs)["confidence"]
        if pairs and n % 20 == 0:
            print(f"\r  比對 {n}/{len(tasks)}", end="", flush=True)
    return pd.DataFrame(rows)


def pick_threshold(df):
    """門檻：讓「正確接受已知位置」減「誤收未知位置」最大"""
    grid = np.unique(np.r_[df.confidence, df.unknown_confidence])
    return float(max(grid, key=lambda t: (df.confidence >= t).mean() - (df.unknown_confidence >= t).mean()))


def pct(v):
    return f"{v * 100:.1f}%"


def rate(ok):
    lo, hi = wilson(ok.sum(), len(ok))
    return f"{pct(ok.mean())}（{lo * 100:.0f}–{hi * 100:.0f}）"


def pval(p):
    return "<0.001" if p < .001 else f"{p:.3f}"


def table(rows, columns=None):
    d = pd.DataFrame(rows, columns=columns)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] +
                     ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)])


def language_test(db, tasks, pairs):
    """容易認錯的照片：只有照片 vs 照片加描述。描述的權重用「留一個位置」交叉驗證，不看被測的位置。"""
    text = pd.read_csv(DATA / "descriptions.csv", encoding="utf-8-sig")
    desc = dict(zip(text.photo, text.description))
    todo = [(t, q, m) for t, q, m in tasks if db.nodes[q] in HARD_ALL and db.paths[q] in desc]
    locator = TextLocator()
    photos = sorted({q for _, q, _ in todo})
    scores = {q: locator(desc[db.paths[q]]) for q in photos}
    # 對照組：換成別的位置的描述。真的有用的話，換掉之後應該變差
    rng = np.random.default_rng(0)
    wrong = {q: scores[rng.choice([p for p in photos if db.nodes[p] != db.nodes[q]])] for q in photos}
    d = pd.DataFrame({"test": [t for t, _, _ in todo], "photo": [db.paths[q] for _, q, _ in todo],
                      "description": [desc[db.paths[q]] for _, q, _ in todo], "true": [db.nodes[q] for _, q, _ in todo],
                      "room": [bool(room_numbers(desc[db.paths[q]]) & set(locator.places[db.nodes[q]]["rooms"])) for _, q, _ in todo],
                      "只有描述": [max(scores[q], key=scores[q].get) == db.nodes[q] for _, q, _ in todo]})
    true, weight = d.true.to_numpy(), {}
    for name, p in ((BASE, None), (BEST, pairs)):
        def predict(src, w):
            return np.array([ask(db, q, m, p, {k: w * v for k, v in src[q].items()} if w else None)["location_id"] == db.nodes[q]
                             for _, q, m in todo])
        grid, bad = {w: predict(scores, w) for w in WEIGHTS}, {w: predict(wrong, w) for w in WEIGHTS}
        with_text, with_wrong = np.zeros(len(todo), bool), np.zeros(len(todo), bool)
        for node in set(true):
            w = max(WEIGHTS, key=lambda w: (grid[w][true != node].mean(), -w))
            with_text[true == node], with_wrong[true == node] = grid[w][true == node], bad[w][true == node]
        d[name], d[name + "+描述"], d[name + "+錯描述"] = predict(scores, 0), with_text, with_wrong
        weight[name] = max(WEIGHTS, key=lambda w: (grid[w].mean(), -w))
    return d, weight


def main():
    OUT.mkdir(exist_ok=True)
    fmap = FloorMap()
    label = {n["id"]: fmap.label(n["id"]) for n in fmap.places}
    dbs, encs = {}, {}
    for kind in dict.fromkeys(k for k, _ in METHODS.values()):
        try:
            enc, dbs[kind] = build(kind)
        except OSError as e:
            if kind == "dinov2":
                raise
            print(f"{kind} 下載失敗，略過：{e}")
            continue
        if kind == "dinov2":
            encs[kind] = enc              # 其他模型用完就釋放，記憶體才夠
        del enc
    db = dbs["dinov2"]
    lightglue = build_local(db)

    # 題目
    night, day, near, everything = db.conds == "night", db.conds == "day", neighbours(db), np.arange(len(db.nodes))
    tasks = []
    for q in np.where(night)[0]:
        tasks.append(("same", q, night & (everything != q)))
        tasks.append(("direction", q, night & (everything != q) & ~np.isin(everything, list(near[q]))))
    tasks += [("time", q, night) for q in np.where(day)[0] if db.nodes[q] in set(db.nodes[night])]

    res, caches = {}, {}
    for name, (kind, local) in METHODS.items():
        if kind not in dbs:
            continue
        if local and local not in caches:
            caches[local] = PairCache(local, db)
        pairs = caches.get(local)
        if local == "loftr" and "--fast" in sys.argv and not pairs.data:
            continue
        print(f"\n評估 {name}")
        res[name] = run(dbs[kind], tasks, pairs, name in REJECT)
        if pairs:
            pairs.save()
    names = list(res)

    def ok(name, test, col="top1", hard=False):
        d = res[name][res[name].test == test]
        return (d[d.true.isin(HARD_ALL)] if hard else d)[col].to_numpy(bool)

    def truth(test, hard=False):
        d = res[BASE][res[BASE].test == test]
        return (d[d.true.isin(HARD_ALL)] if hard else d).true.to_numpy()

    # 1. 所有方法
    scale = [[TESTS[t], len(truth(t)), len(set(truth(t))), len(truth(t, True)), len(set(truth(t, True)))] for t in TESTS]
    acc = [[m] + [rate(ok(m, t)) for t in TESTS] + [pct(ok(m, t, "recall5").mean()) for t in TESTS] for m in names]

    # 2. 容易認錯的走廊：錯幾次
    def errors(m, t, nodes):
        d = res[m][(res[m].test == t) & res[m].true.isin(nodes)]
        return f"{int((~d.top1).sum())}/{len(d)}" if len(d) else "—"
    hard = [[m] + [errors(m, t, nodes) for t in TESTS for nodes in HARD.values()] for m in names]

    # 3. 與 DINOv2 的差異是否顯著
    sig, sig_raw = [], []
    for scope, is_hard in (("全部位置", False), ("容易認錯的走廊", True)):
        for t in TESTS:
            others = [m for m in names if m != BASE]
            stats = [mcnemar(ok(m, t, hard=is_hard), ok(BASE, t, hard=is_hard)) for m in others]
            for m, (up, down, p), adj in zip(others, stats, holm([s[2] for s in stats])):
                a, b = ok(m, t, hard=is_hard), ok(BASE, t, hard=is_hard)
                ci, cp, k = cluster_test(a, b, truth(t, is_hard))
                sig_raw.append({"範圍": scope, "測試": TESTS[t], "方法": m, "差距": a.mean() - b.mean(), "改對": up, "改錯": down,
                                "p": p, "校正後 p": adj, "區間下": ci[0], "區間上": ci[1], "以位置為單位 p": cp, "位置數": k})
                sig.append([scope, TESTS[t], m, f"{(a.mean() - b.mean()) * 100:+.1f}", up, down, pval(p), pval(adj),
                            f"{ci[0] * 100:+.0f} ～ {ci[1] * 100:+.0f}", pval(cp), k])
    raw = {(r["範圍"], r["測試"], r["方法"]): r for r in sig_raw}

    def solid(r):
        return r["差距"] > 0 and r["校正後 p"] < .05 and r["以位置為單位 p"] < .05

    # 4. 要偵測到的差距需要幾張
    need = []
    for t in TESTS:
        disc = (ok(BEST, t) != ok(BASE, t)).mean()
        need.append([TESTS[t], len(truth(t)), len(set(truth(t))), pct(disc)] + [photos_needed(g, disc) for g in (.05, .1, .2)])

    # 5. 文字描述
    L, weight = language_test(db, tasks, caches["lightglue"])
    caches["lightglue"].save()
    covered, blind = L[L.test != "direction"], L[L.test == "direction"]      # 資料庫有、沒有拍到那個方向
    lang, split = [], []
    for title, d in (("方向有收錄（同場次＋不同時間）", covered), ("方向未收錄", blind)):
        lang.append([title, "只有描述", rate(d["只有描述"]), int((~d["只有描述"]).sum())] + ["—"] * 4)
        for m in (BASE, BEST):
            a, b = d[m + "+描述"].to_numpy(bool), d[m].to_numpy(bool)
            up, down, p = mcnemar(a, b)
            lang += [[title, f"{m}：只有照片", rate(b), int((~b).sum())] + ["—"] * 4,
                     [title, f"{m}：照片＋描述", rate(a), int((~a).sum()), up, down, pval(p), pval(cluster_test(a, b, d.true.to_numpy())[1])],
                     [title, f"{m}：照片＋別處的描述（對照）", rate(d[m + "+錯描述"]), int((~d[m + "+錯描述"]).sum())] + ["—"] * 4]
        for r in (True, False):
            e = d[d.room == r]
            split.append([title, "有寫出該處門牌" if r else "沒有門牌", len(e)] +
                         [pct(e[k].mean()) for k in ("只有描述", BASE, BASE + "+描述", BEST, BEST + "+描述")])

    # 6. 拒絕定位
    unknown = sorted(f for f in (DATA / "unknown").glob("*") if f.suffix.lower() in IMAGE_EXT)
    unknown_im, reject, thresholds = [open_photo(f) for f in unknown], [], {}
    for name in REJECT:
        kind, local = METHODS[name]
        d = res[name]
        th = pick_threshold(d[d.test == "same"])
        thresholds[kind + (f"+{local}" if local else "")] = round(th, 4)
        full = []
        if local:
            r = lightglue if local == "lightglue" else None
            m = caches[local]
            from methods import ALL_MATCHERS
            m.m = r.matcher if r else ALL_MATCHERS[local]()
            feats = {} if r is None else r.feats
        for im in unknown_im:
            match = None
            if local:
                f = m.m.features(im)
                match = lambda i: m.m.match(f, feats[str(db.paths[i])] if feats else m.feat(i))
            full.append(db.locate(encs["dinov2"]([im])[0], th, match)["status"] == "rejected")
        row = [name, f"{th:.3g}"]
        for t in ("time", "direction"):
            e = d[d.test == t]
            y = e.confidence >= th
            row += [pct(y.mean()), pct((e.unknown_confidence < th).mean()), pct(e[y].top1.mean()) if y.any() else "—"]
        reject.append(row + [f"{sum(full)}/{len(full)}"])
        if local:
            m.m, m.f = None, {}
    thresholds["text_weight"] = weight
    (DATA / "threshold.json").write_text(json.dumps(thresholds, indent=1, ensure_ascii=False), "utf-8")

    # 7. 速度
    enc, sample = encs["dinov2"], [open_photo(photo_dir() / p) for p in db.paths[:5]]
    db.locate(enc(sample[:1])[0], match=lightglue.query(sample[0], db))      # 暖機
    times = []
    for s in sample:
        t0 = time.perf_counter(); v = enc([s])[0]
        t1 = time.perf_counter(); db.locate(v, match=lightglue.query(s, db))
        times.append((t1 - t0, time.perf_counter() - t1))
    speed = np.mean(times, 0) * 1000

    # 圖 1：混淆矩陣（同場次，涵蓋所有位置）
    P = res[BEST][res[BEST].test == "same"]
    ids = [n["id"] for n in fmap.places if n["id"] in set(P.true)]
    nums = [fmap.nodes[i]["num"] for i in ids]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6))
    for ax, name in zip(axes, (BASE, BEST)):
        d = res[name][res[name].test == "same"]
        M = pd.crosstab(d.true, d.pred, normalize="index").reindex(index=ids, columns=ids, fill_value=0).values
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
        for (i, j), v in np.ndenumerate(M):
            if v:
                ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=9, color="white" if v > .55 else "#1b2a41")
        ax.set(xticks=range(len(ids)), yticks=range(len(ids)), xticklabels=nums, yticklabels=nums,
               xlabel="系統判斷的位置編號", ylabel="實際位置編號", title=f"{name}（同場次，每列為 100%）")
    fig.tight_layout(); fig.savefig(OUT / "confusion_matrix.png", dpi=170); plt.close(fig)

    # 圖 2：各方法 Top-1 與 95% 信賴區間
    fig, axes = plt.subplots(1, 3, figsize=(14, .42 * len(names) + 1.9), sharey=True)
    for ax, (t, is_hard, title) in zip(axes, (("same", True, "同場次：容易認錯的走廊"), ("time", False, "不同時間：全部位置"),
                                              ("direction", True, "方向未收錄：容易認錯的走廊"))):
        for y, m in enumerate(names[::-1]):
            v = ok(m, t, hard=is_hard)
            lo, hi = wilson(v.sum(), len(v))
            color = "#1f5fa8" if m == BEST else "#8a97a8"
            ax.plot([lo * 100, hi * 100], [y, y], color=color, lw=2, solid_capstyle="round")
            ax.plot(v.mean() * 100, y, "o", color=color, ms=8)
            ax.annotate(f"{v.mean() * 100:.0f}%", (v.mean() * 100, y), (0, 8), textcoords="offset points", ha="center", fontsize=9)
        n = truth(t, is_hard)
        ax.set(xlim=(0, 104), ylim=(-.6, len(names) - .3), xlabel="Top-1（%），線段為 95% 信賴區間", yticks=range(len(names)), yticklabels=names[::-1],
               title=f"{title}\n{len(n)} 張，{len(set(n))} 個位置")
        ax.grid(axis="x", color="#e6e9ee"); ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(left=False)
    fig.tight_layout(); fig.savefig(OUT / "model_comparison.png", dpi=170); plt.close(fig)

    # 報告
    def verdict(scope, t):
        r = raw[scope, TESTS[t], BEST]
        head = f"{scope}、{TESTS[t]}：Top-1 {r['差距'] * 100:+.1f} 個百分點（改對 {r['改對']} 張、改錯 {r['改錯']} 張）"
        if solid(r):
            return f"- {head}。以照片、以位置為單位的檢定都顯著，**資料足以支持「有進步」**。"
        why = []
        if r["校正後 p"] >= .05:
            why.append(f"校正後 p = {pval(r['校正後 p'])}")
        if r["以位置為單位 p"] >= .05:
            why.append(f"以位置為單位 p = {pval(r['以位置為單位 p'])}")
        if r["位置數"] < 6:
            why.append(f"只有 {r['位置數']} 個位置，少於 6 個時這項檢定不可能低於 0.05")
        return f"- {head}。**資料不足以下定論**：{'；'.join(why)}。"

    def fewer(t, nodes=None):
        a, b = (ok(m, t, hard=True) for m in (BASE, BEST))
        return f"{TESTS[t]} {len(a)} 張，錯題 {(~a).sum()} → {(~b).sum()}"

    def text_effect(d, m):
        return f"{m} 錯題 {(~d[m]).sum()} → {(~d[m + '+描述']).sum()}"
    same_top = [m for m in names if m != BEST and mcnemar(ok(BEST, "same"), ok(m, "same"))[2] >= .05]
    wrong = Counter((r.true, r.pred) for r in P.itertuples() if not r.top1).most_common(5)
    day_n, night_n = Counter(db.nodes[day]), Counter(db.nodes[night])
    few = [f"{label[i]}（{day_n[i]} 張）" for i in label if day_n[i] < 5]
    src = pd.read_csv(DATA / "descriptions.csv", encoding="utf-8-sig").source.unique()
    lines = ["# 定位評估結果（程式自動產生）", "", "## 摘要", "",
             f"- **局部特徵比對（LightGlue）在容易認錯的走廊**：{'；'.join(fewer(t) for t in TESTS)}。",
             f"- **照片加一句描述**（同一批容易認錯的照片，描述為模擬）：方向有收錄時，{text_effect(covered, BASE)}、{text_effect(covered, BEST)}；"
             f"方向未收錄時，{text_effect(blind, BASE)}、{text_effect(blind, BEST)}。",
             "- **資料庫沒拍到的方向，所有方法都會大幅退步**：每個位置要把一整圈拍完整，比換模型更重要。", "",
             "LightGlue 的進步，樣本夠不夠支持：", "",
             *[verdict(k, t) for k in ("全部位置", "容易認錯的走廊") for t in TESTS], "",
             "## 1. 測試怎麼做", "",
             f"照片 {len(db.nodes)} 張：晚上 {night.sum()} 張、{len(night_n)} 個位置；白天 {day.sum()} 張、{len(day_n)} 個位置。", "",
             table(scale, ["測試", "張數", "位置數", "容易認錯的張數", "容易認錯的位置數"]), "",
             "- **同場次**：晚上照片抽一張查其他張。門檻與重新排序的權重用它決定，成績偏樂觀。",
             "- **不同時間**：白天照片查晚上資料庫，拍攝方向也不完全相同。最接近實際使用，但位置還太少。",
             "- **方向未收錄**：同場次再拿掉前後相鄰的兩張。照片是站在原地轉圈拍的，相鄰畫面會重疊；拿掉後資料庫裡就沒有那個方向的畫面，"
             "只能靠其他方向猜。這是最壞情況，不代表一般準確率。",
             f"- **容易認錯的走廊**：依平面圖事先選定，{'；'.join(k + ' ' + '、'.join(str(fmap.nodes[i]['num']) for i in v) + ' 號' for k, v in HARD.items())}。"
             "不是看哪些照片答錯才挑，否則進步會被高估。", "",
             "## 2. 各方法比較", "", "Top-1（括號為 95% 信賴區間）與 Recall@5。隨機猜約 7%。", "",
             table(acc, ["方法"] + [f"{v} Top-1" for v in TESTS.values()] + [f"{v} R@5" for v in TESTS.values()]), "",
             f"同場次測試裡，與 {BEST} 沒有顯著差別的方法：{'、'.join(same_top) or '無'}。", "",
             "## 3. 容易認錯的走廊：錯幾次", "",
             table(hard, ["方法"] + [f"{TESTS[t]}｜{k}" for t in TESTS for k in HARD]), "",
             *([] if any(day_n[i] for i in HARD["北側走廊"]) else ["北側走廊沒有白天照片，所以還沒有不同時間的結果。", ""]),
             "## 4. 樣本數夠不夠", "",
             "每種方法都與只用 DINOv2 比較同一批照片。「p」是 McNemar 精確檢定，「校正後 p」是 Holm 多重比較校正。"
             "同場次的照片也用來選過重新排序的權重，那部分的差距會略為高估。"
             "同一位置的照片彼此相關，因此再以位置為單位檢定一次；兩種都小於 0.05 才算有足夠證據。", "",
             table(sig, ["範圍", "測試", "方法", "Top-1 差距", "改對", "改錯", "p", "校正後 p", "差距 95% 區間", "以位置為單位 p", "位置數"]), "",
             f"要有 80% 的機會偵測到差距，大約需要幾張測試照片（以 {BEST} 與 DINOv2 目前的不一致比例估計，並假設照片互相獨立，所以是下限）：", "",
             table(need, ["測試", "目前張數", "目前位置數", "結果不一致比例", "差 5 個百分點", "差 10 個百分點", "差 20 個百分點"]), "",
             "## 5. 只有照片 vs 照片加描述", "",
             f"題目是容易認錯走廊的 {L.photo.nunique()} 張照片，每張配一句描述，分「方向有收錄」與「方向未收錄」兩種情況。描述與 `data/landmarks.json` 的位置說明比對："
             "門牌相符直接加分，其餘用多語句向量（multilingual-e5-small）。描述的權重用留一個位置的交叉驗證決定。", "",
             f"**描述來源：{'；'.join(src)}。** 撰寫時照片已打亂、不顯示位置，也還沒看到任何結果，但仍不是真實使用者寫的，"
             "只能當作可行性測試。正式結論請換成同學寫的描述（改 `data/descriptions.csv` 後重跑）。", "",
             table(lang, ["情況", "方法", "Top-1", "錯題", "改對", "改錯", "p", "以位置為單位 p"]), "",
             "依描述內容分開看：", "",
             table(split, ["情況", "描述", "張數", "只有描述", BASE, f"{BASE}＋描述", BEST, f"{BEST}＋描述"]), "",
             "## 6. 最常見的誤判", "", f"{BEST}，同場次：", "",
             *([f"- {label[a]} 被誤認為 {label[b]}：{n} 張" for (a, b), n in wrong] or ["- 沒有誤判"]), "",
             "## 7. 拒絕機制（無法定位）", "",
             "門檻由同場次決定。「未知拒絕率」是把正確位置從資料庫整個移除後再查詢；相鄰位置常拍到同一片景物，所以偏嚴格。"
             f"最後一欄是 {len(unknown)} 張未收錄的南側電梯口照片。", "",
             table(reject, ["方法", "門檻"] + [f"{TESTS[t]}：{c}" for t in ("time", "direction") for c in ("已知接受率", "未知拒絕率", "接受後準確率")] + ["南側電梯口拒絕"]), "",
             "## 8. 速度", "", f"特徵擷取 {speed[0]:.0f} ms，LightGlue 重新排序 {speed[1]:.0f} ms（{lightglue.matcher.device.upper()}）。", "",
             "## 限制", "",
             f"- 白天照片少於 5 張的位置：{'、'.join(few)}。不同時間的結論只涵蓋 {len(set(truth('time')))} 個位置。" if few else "- 各位置都有白天照片。",
             f"- 有 {len(photo_map()['photos'])} 張照片放錯資料夾，已在 `data/photo_map.json` 改成實際拍攝的位置（用場景比對確認）。",
             "- 同場次與方向未收錄的照片都是同一晚拍的，光線相同。真正換一天、換方向再拍一次的資料，目前只有白天那 26 張。",
             "- 重新排序的權重是用 DINOv2 + ORB／LightGlue 在同場次照片上選的，其他組合直接沿用，沒有各自調整。",
             "- 其他樓層的照片尚未收集；放進 `data/unknown` 後重跑即可。", "- 相似度與吻合點數都不是機率，未經校正。"]
    (OUT / "report.md").write_text("\n".join(lines), "utf-8-sig")
    long = [{"方法": m, "測試": TESTS[t], "範圍": s, "張數": len(ok(m, t, hard=h)), "Top-1": ok(m, t, hard=h).mean(), "Top-3": ok(m, t, "top3", h).mean(),
             "Recall@5": ok(m, t, "recall5", h).mean()} for m in names for t in TESTS for s, h in (("全部位置", False), ("容易認錯的走廊", True))]
    detail = pd.concat([d.assign(method=m) for m, d in res.items()])
    for f, d in (("summary", pd.DataFrame(long)), ("significance", pd.DataFrame(sig_raw)), ("language", L), ("predictions", detail)):
        d.to_csv(OUT / f"{f}.csv", index=False, encoding="utf-8-sig")
    print("\n" + "\n".join(lines[2:16]))
    print(f"\n完整結果在：{OUT}")


if __name__ == "__main__":
    main()
