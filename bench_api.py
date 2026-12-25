"""快速引擎的準確率、拒絕門檻與速度：uv run bench_api.py（約 1–2 分鐘）

照片從原檔位元組開始走和 API 相同的流程，每次都把被測照片自己從資料庫移除。
門檻只用「晚上照片」決定，寫入 data/threshold.json 的 api；白天照片只用來檢查。
"""
import json, time
from engine import Engine, decode
from core import DATA, ROOT, photo_dir
import numpy as np
import pandas as pd
from significance import wilson


def main():
    e, root, rows = Engine(), photo_dir(), []
    db, night = e.db, e.db.conds == "night"
    for q, p in enumerate(db.paths):
        data, t = (root / p).read_bytes(), time.perf_counter()
        f = e.features(decode(data))
        mask = night.copy()
        mask[q] = False
        r = {"photo": p, "true": db.nodes[q], "test": "same" if night[q] else "time"}
        for name, m in (("", mask), ("unknown_", mask & (db.nodes != db.nodes[q]))):   # unknown：把正確位置整個移除
            sub, matches = e.candidates(*f, m)
            if not name:
                r["ms"] = (time.perf_counter() - t) * 1000
            out = sub.locate(f[0], None, matches.get)
            r[name + "pred"], r[name + "matches"] = out["location_id"], out["confidence"]
        rows.append(r)
    d = pd.DataFrame(rows)
    d["ok"] = d.pred == d.true
    s = d[d.test == "same"]
    grid = np.unique(np.r_[s.matches, s.unknown_matches])
    th = int(max(grid, key=lambda t: (s.matches >= t).mean() - (s.unknown_matches >= t).mean()))
    f = DATA / "threshold.json"
    f.write_text(json.dumps({**json.loads(f.read_text("utf-8")), "api": th}, indent=1, ensure_ascii=False), "utf-8")
    lines = [f"吻合點門檻：{th}（只用晚上照片決定）", "",
             "| 測試 | 張數 | Top-1（95% CI） | 接受已知位置 | 接受時正確 | 拒絕模擬未知 |", "|---|---|---|---|---|---|"]
    for t, title in (("same", "同場次（晚上）"), ("time", "不同時間（白天→晚上）")):
        x = d[d.test == t]
        y, (lo, hi) = x.matches >= th, wilson(x.ok.sum(), len(x))
        lines.append(f"| {title} | {len(x)} | {x.ok.mean():.1%}（{lo:.0%}–{hi:.0%}） | {y.mean():.1%} | {x[y].ok.mean():.1%} | {(x.unknown_matches < th).mean():.1%} |")
    unknown = [e.candidates(*e.features(decode(p.read_bytes()))) for p in sorted((DATA / "unknown").glob("*.jpg"))]
    lines += ["", f"真正的未知照片（南側電梯口）拒絕：{sum(max(m.values()) < th for _, m in unknown)}/{len(unknown)}",
              "", f"單張推論（{e.device}）：中位數 {d.ms.median():.0f} ms，95% 在 {d.ms.quantile(.95):.0f} ms 以內"]
    (ROOT / "results" / "api_benchmark.md").write_text("# API 快速引擎（程式自動產生）\n\n" + "\n".join(lines) + "\n", "utf-8")
    d.to_csv(ROOT / "results" / "api_benchmark.csv", index=False, encoding="utf-8-sig")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
