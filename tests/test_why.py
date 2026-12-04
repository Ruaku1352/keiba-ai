"""v22：なぜこの組を選ばなかったか（src/why.py）。本物のシート・タスクスケジューラ・JV-Link には触れない。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import bets, market, raceday, why  # noqa: E402
from test_parity import _live_day  # noqa: E402
from test_raceday import env, root  # noqa: E402,F401


def test_trace_matches_bets_mixed():
    rng = np.random.default_rng(3)
    for n in (8, 12, 16):
        for seed in range(5):
            q = rng.dirichlet(np.ones(n))
            p = q * np.exp(rng.normal(0, 0.3, n))
            p /= p.sum()
            P = market.trifecta_tensor(p, 0.85, 0.75)
            Q = market.combo_probabilities(market.trifecta_tensor(q, 0.85, 0.75))
            posts = np.arange(1, n + 1)
            plan = bets.mixed(P, Q, p, posts, margin=1.4, max_points=15)
            tr = why.trace_mixed(P, Q, p, posts, margin=1.4, max_points=15)
            got = [(tr["cands"][c][0], tuple(int(posts[tr["order"][x]]) for x in tr["cands"][c][1]), int(tr["stake"][c]))
                   for c in tr["chosen"]]
            got = [(k, tuple(sorted(c)) if k in ("3連複", "馬連") else c, s) for k, c, s in got]
            assert got == [(b.kind, b.combo, b.stake) for b in plan.bets]
            assert tr["stop"]
            effs = [s["効率（新しく押さえる確率÷金額）"] for s in tr["steps"]]
            assert all(np.isfinite(effs))


def test_parse_combo():
    assert why._parse_combo("3連複:14-2-1") == ("3連複", (1, 2, 14))
    assert why._parse_combo("3連単:1→2→14") == ("3連単", (1, 2, 14))
    assert why._parse_combo("馬単:8-3") == ("馬単", (8, 3))
    with pytest.raises(SystemExit):
        why._parse_combo("ワイド:1-2")


def test_why_rebuilds_saved_plan_and_explains(env, capsys):
    ds, date, ids = _live_day(env)
    rid = ids[0]
    fin = raceday.read_json(raceday.day_dir(date) / rid / "final.json")
    picked = fin["買い目"][0]
    spec = f"{picked['券種']}:{'-'.join(map(str, picked['馬番']))}"
    capsys.readouterr()
    assert raceday.main(["--data", str(env), "why", "--date", date, "--race", str(int(rid[-2:])), "--venue",
                         fin["レース"]["競馬場名"], "--combo", spec, "--combo", "3連単:1-2-3", "--at", "both"]) == 0
    out = capsys.readouterr().out
    print(out)
    assert "0. 作り直しの確認：保存した買い目と 一致" in out
    assert "=== 1. 馬ごと" in out and "=== 2. 選ばれた組" in out and "止まった理由" in out and "=== 3. 指定した組" in out
    st = pd.read_csv(raceday.day_dir(date) / f"why_{rid}_final_steps.csv", encoding="utf-8-sig")
    assert len(st) == fin["点数"] and (st["効率（新しく押さえる確率÷金額）"] > 0).all()
    ct = pd.read_csv(raceday.day_dir(date) / f"why_{rid}_final_combos.csv", encoding="utf-8-sig")
    assert ct["選ばれなかった理由"].iloc[0].startswith("選ばれた")
    assert isinstance(ct["選ばれなかった理由"].iloc[1], str) and ct["選ばれなかった理由"].iloc[1]
    assert (raceday.day_dir(date) / f"why_{rid}_仮と最終.csv").exists()


def test_why_reasons_cover_cases():
    """切れ目より低い組・上位10頭の外の組の理由。"""
    n = 14
    q = np.linspace(2, 0.2, n)
    q /= q.sum()
    p = q.copy()
    P = market.trifecta_tensor(p, 0.85, 0.75)
    Q = market.combo_probabilities(market.trifecta_tensor(q, 0.85, 0.75))
    posts = np.arange(1, n + 1)
    tr = why.trace_mixed(P, Q, p, posts, margin=1.4, max_points=15)
    r = {"debug": {"馬番": posts, "p": p, "P": P, "Q": Q}, "prep": {"係数": {"k": 1.4}}}
    ct = why.combo_table(r, tr, [("3連単", (14, 13, 12)), ("3連単", (10, 9, 8))])
    assert "上位10頭の外" in ct["選ばれなかった理由"].iloc[0]
    assert ct["選ばれなかった理由"].iloc[1] in ("切れ目より効率が低かった",) or "重なって" in ct["選ばれなかった理由"].iloc[1] \
        or ct["選ばれなかった理由"].iloc[1].startswith("選ばれた")


def test_prov_final_summary(env, capsys):
    ds, date, ids = _live_day(env)
    capsys.readouterr()
    assert raceday.main(["--data", str(env), "prov-final", "--since", "20000101"]) == 0
    out = capsys.readouterr().out
    t = pd.read_csv(raceday.raceday_dir() / "prov_vs_final.csv", dtype={"レースID": str}, encoding="utf-8-sig")
    assert set(t["レースID"]) == set(ids) and "通算" in out
    assert (t["共通の組"] <= t[["仮の点数", "最終の点数"]].min(axis=1)).all()
