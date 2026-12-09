"""v24 案 F'：15点の上限で予算が余ったときだけ、買い目を入れ替えて予算を使う（既定は今の F のまま。`--fill on` のときだけ）。

入れ替えの中身（判断）：
- まず今の F（bets.mixed）で選ぶ。**15点に達していて、使っていない金額があるときだけ**、次の入れ替えをする。それ以外は F とまったく同じ
- 入れ替え：選んだ組から1点外し、候補から1点入れる（点数は同じ・合計は 12,000円以下）。押さえる確率（上位10頭の並びのうち、
  どれかの組で押さえた並びの P の合計＝貪欲法と同じ物差し）が一番増える組み合わせを選び、増えなくなるまで繰り返す
  （1点ずつの金額は「推定配当 × 金額 ≥ 5万円 × k」なので、押さえた並びが来れば払戻は5万円以上＝押さえる確率が予測の達成確率と同じ物差し）
- 最後に、全頭の並びで数えた予測の達成確率が F より下がっていたら F に戻す（上がる限り、を守る）
- 入れ替えで**新しく入れる組の金額**は、オッズのずれの分の余裕を持たせる：その組の券種 × オッズの帯の r（確定 ÷ 20分前）の
  下側 20% 点を、重賞のずれのサンプル（v18 の jusho）から取り（足りなければ平場、それも足りなければ仮の分布 log r ~ 正規(0, 0.10)）、
  「推定配当 × r の下側 × 金額 ≥ 5万円 × k」にする（r の下側が 1 を超えるときは 1。F の組の金額は変えない）
- 候補（上位10頭・4券種）、100円単位、合計 12,000円以下・15点以下は F と同じ
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import bets, market, realodds

LOWER_Q = 0.20                 # r の下側に使う点（20% 点）
MIN_SAMPLES = 30               # 券種 × 帯の組でこれより少なければ次の出どころ
ASSUMED_LOG_SD = 0.10          # 仮の分布 log r ~ 正規(0, 0.10)
Z_LOWER = -0.8416212335729143  # 標準正規の 20% 点


def band_of(odds: float) -> str:
    i = int(np.searchsorted(realodds.ODDS_BINS[1:-1], odds, side="right"))
    return realodds.ODDS_BIN_LABELS[i]


def lower_table(samples: pd.DataFrame | None, q: float = LOWER_Q) -> dict:
    """(券種, 帯) → (r の下側, 出どころ, サンプル数)。重賞 → 平場 → 仮の分布の順（v18 の jusho と同じ）。"""
    out = {}
    assumed = math.exp(Z_LOWER * ASSUMED_LOG_SD) if abs(q - 0.20) < 1e-12 else None
    if assumed is None:
        from statistics import NormalDist
        assumed = math.exp(NormalDist().inv_cdf(q) * ASSUMED_LOG_SD)
    for kind in realodds.KIND_TYPES:
        for band in realodds.ODDS_BIN_LABELS:
            out[(kind, band)] = (assumed, "仮の分布", 0)
    if samples is None or samples.empty:
        return out
    if "区分" not in samples.columns:
        raise SystemExit("ずれのサンプルに「区分」がありません。`py -m src.raceday drift` を流し直してください")
    for (kind, band), _ in list(out.items()):
        for src in ("重賞", "平場"):
            g = samples.loc[(samples["区分"] == src) & (samples["券種"] == kind) & (samples["帯"] == band), "r"]
            if len(g) >= MIN_SAMPLES:
                out[(kind, band)] = (float(np.quantile(g.astype(float), q)), src, int(len(g)))
                break
    return out


def load_lower_table(q: float = LOWER_Q) -> dict:
    """保存したずれのサンプル（data/raceday/drift_samples.csv.gz）から。無ければ仮の分布だけ。"""
    from . import raceday
    path = raceday.drift_samples_path()
    samples = pd.read_csv(path, encoding="utf-8-sig", compression="gzip") if path.exists() else None
    return lower_table(samples, q)


def mixed_fill(P: np.ndarray, Q: dict, p: np.ndarray, posts: np.ndarray, budget: int = bets.BUDGET,
               target: float = bets.TARGET, h: int = bets.TOP_H, margin: float = 1.0,
               max_points: int | None = None, lower: dict | None = None, max_iter: int = 60,
               base: bets.Plan | None = None) -> bets.Plan:
    """F'：bets.mixed で選び、15点に達して予算が余ったときだけ入れ替える。戻り値の plan.fill に入れ替えの記録。

    base：同じ入力で計算済みの F（試算で二度計算しないため）。"""
    plan = base if base is not None else bets.mixed(P, Q, p, posts, budget=budget, target=target, h=h, margin=margin,
                                                    max_points=max_points)
    plan.fill = {"入れ替え": False, "余り（F）": int(budget - plan.invest), "上限で余り": False, "外した": [], "入れた": [],
                 "予測（F）": plan.predicted}
    if max_points is None or len(plan.bets) < max_points or plan.invest >= budget:
        return plan
    plan.fill["上限で余り"] = True
    n = len(p)
    h = min(h, n)
    order = np.argsort(-p, kind="mergesort")[:h]
    outcomes, cands, M = bets.coverage_structure(h)
    po = bets._subtensor(P, order, outcomes)
    kind_code, _ = bets.candidate_index(h)
    q_c = bets._candidate_probs(Q, order, h)
    rate = np.array([market.PAYOUT_RATE[k] for k in bets.KINDS])[kind_code]
    kind_arr = np.array(bets.KINDS)[kind_code]
    with np.errstate(divide="ignore", invalid="ignore"):
        est = np.where(q_c > 0, 100.0 * rate / q_c, np.nan)                    # 100円あたりの推定配当
        rlo = np.array([min(1.0, (lower or {}).get((k, band_of(e / 100)), (1.0,))[0]) if np.isfinite(e) else np.nan
                        for k, e in zip(kind_arr, est)])
        stake_new = np.ceil(target * margin / (est * rlo)) * 100              # 入れる組：ずれの下側でも届く金額
    pos_of = {int(posts[order[x]]): x for x in range(h)}
    S, stakes = [], {}
    for b in plan.bets:
        pos = tuple(pos_of[x] for x in b.combo)
        key = tuple(sorted(pos)) if b.kind in ("3連複", "馬連") else pos
        c = cands.index((b.kind, key))
        S.append(c)
        stakes[c] = int(b.stake)
    base_S = list(S)
    for _ in range(max_iter):
        cnt = M[S].sum(axis=0)
        spent = sum(stakes[c] for c in S)
        best = (1e-12, None, None)
        in_S = np.zeros(len(cands), dtype=bool)
        in_S[S] = True
        for i in S:
            after = cnt - M[i]
            loss = float(po @ (M[i] * (after == 0)))
            gains = M @ (po * (after == 0))
            avail = budget - spent + stakes[i]
            ok = np.isfinite(stake_new) & (stake_new <= avail) & ~in_S
            if not ok.any():
                continue
            delta = np.where(ok, gains - loss, -np.inf)
            j = int(np.argmax(delta))
            if delta[j] > best[0]:
                best = (float(delta[j]), i, j)
        if best[1] is None:
            break
        _, i, j = best
        S[S.index(i)] = j
        stakes.pop(i)
        stakes[j] = int(stake_new[j])
    if sorted(S) == sorted(base_S):
        return plan
    def bet_of(c, stake):
        k, combo = cands[c]
        horses = tuple(int(posts[order[x]]) for x in combo)
        return bets.Bet(k, tuple(sorted(horses)) if k in ("3連複", "馬連") else horses, int(stake))
    new_bets = [bet_of(c, stakes[c]) for c in S]
    cand = bets.Plan(plan.name + "（入れ替え）", new_bets)
    cand.predicted = bets.predicted_success(cand, P, Q, posts, target)
    if cand.predicted <= plan.predicted:                                     # 全頭の並びで下がるなら F のまま
        return plan
    added = [c for c in S if c not in base_S]
    removed = [c for c in base_S if c not in S]
    cand.fill = {**plan.fill, "入れ替え": True,
                 "外した": [b for b in plan.bets if (b.kind, b.combo) in {(bet_of(c, 0).kind, bet_of(c, 0).combo) for c in removed}],
                 "入れた": [bet_of(c, stakes[c]) for c in added],
                 "r の下側": {(bet_of(c, 0).kind, bet_of(c, 0).combo): float(rlo[c]) for c in added}}
    return cand


def hit_lower_reference(samples: pd.DataFrame | None, q: float = LOWER_Q) -> pd.DataFrame:
    """v26 の追記（参考・決定にも当日の金額にも使わない）：実際に当たった組の r の下側（20% 点）を、区分 × 券種 × 帯で。"""
    if samples is None or samples.empty or "当たり" not in samples.columns:
        return pd.DataFrame()
    h = samples.loc[samples["当たり"].astype(bool)]
    if h.empty:
        return pd.DataFrame()
    rows = []
    for (grp, kind, band), g in h.groupby(["区分", "券種", "帯"]):
        allg = samples.loc[(samples["区分"] == grp) & (samples["券種"] == kind) & (samples["帯"] == band), "r"]
        rows.append({"区分": grp, "券種": kind, "帯": band, "当たった組": len(g),
                     "当たった組の r の 20% 点": float(np.quantile(g["r"].astype(float), q)),
                     "全部の組の r の 20% 点": float(np.quantile(allg.astype(float), q)) if len(allg) else np.nan})
    return pd.DataFrame(rows)
