"""小樣本統計：信賴區間、成對檢定、需要多少照片。"""
import itertools, math
import numpy as np
from scipy.stats import binomtest, norm


def wilson(k, n):
    r = binomtest(int(k), int(n)).proportion_ci(.95, "wilson")
    return r.low, r.high


def mcnemar(a, b):
    """成對比較 a（新）與 b（基準）：多對幾張、多錯幾張、精確雙尾 p"""
    up, down = int((a & ~b).sum()), int((~a & b).sum())
    return up, down, binomtest(up, up + down).pvalue if up + down else 1.0


def holm(ps):
    """Holm 多重比較校正"""
    order, out, top = np.argsort(ps), np.empty(len(ps)), 0
    for r, i in enumerate(order):
        top = max(top, min(1, (len(ps) - r) * ps[i]))
        out[i] = top
    return out


def cluster_test(a, b, groups):
    """同一位置的照片彼此相關，因此以「位置」為單位做正負號翻轉檢定。回傳 (差異的 95% 區間, p, 位置數)"""
    g = np.unique(groups)
    s = np.array([(a[groups == x].astype(int) - b[groups == x]).sum() for x in g], float)
    n = np.array([(groups == x).sum() for x in g])
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(g), (10000, len(g)))
    ci = np.percentile(s[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    signs = (np.array(list(itertools.product((1, -1), repeat=len(g)))) if len(g) <= 14 else rng.choice((1, -1), (20000, len(g))))
    return tuple(ci), float((np.abs(signs @ s) >= abs(s.sum()) - 1e-9).mean()), len(g)


def photos_needed(gain, discordant, power=.8, alpha=.05):
    """成對設計（McNemar）要偵測到 gain 的 Top-1 差距，需要幾張測試照片。discordant：兩種方法結果不同的比例"""
    d = max(discordant, gain)
    return math.ceil((norm.isf(alpha / 2) * math.sqrt(d) + norm.isf(1 - power) * math.sqrt(max(d - gain ** 2, 0))) ** 2 / gain ** 2)
