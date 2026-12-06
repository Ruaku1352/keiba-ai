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


def test_why_uses_odds_version_recorded_in_saved_plan(env, capsys):
    """v22b：本番の回はオッズを作成時刻の数秒あとに取る。why はその版（保存した取得時刻）で作り直す。"""
    from datetime import timedelta
    from src import odds, realodds, trackbias
    ds, date, ids = _live_day(env)
    prep = raceday.read_json(raceday.day_dir(date) / "prep.json")
    r0 = prep["レース"][0]
    rid = str(r0["レースID"])
    for f in ("latest.json", "provisional.json", "final.json"):
        (raceday.day_dir(date) / rid / f).unlink(missing_ok=True)
    rr = ds.race_result
    race = rr.loc[rr["レースID"].astype(str) == rid].sort_values("馬番")
    posts = race["馬番"].astype(int).to_numpy()
    base = race["単勝オッズ"].astype(float).to_numpy()
    post = raceday.post_time(date, r0["発走時刻"])
    t_run = post - timedelta(minutes=20)

    def write(label, when, mult):
        w = odds.OddsWriter(odds.odds_dir(env) / "rt" / date, label=label)
        o = base * mult
        w.add(odds.OddsRecord("O1", rid, date, "1", 20200101, f"{when:%m%d%H%M}", posts.astype(np.int32),
                              np.round(o * 10).astype(np.int32), np.ones(len(posts), np.int16)),
              fetched_at=f"{when:%Y-%m-%d %H:%M:%S}")
        w.flush()
    rng = np.random.default_rng(0)
    write("runA", t_run + timedelta(seconds=2), np.exp(rng.normal(0, 0.4, len(posts))))   # その回で取った版（作成時刻の2秒あと）

    class LiveLatest:                                   # 本番と同じ：その時点で保存してある一番新しい版
        timing: dict = {}

        def fetch_results(self, now):
            d = raceday.day_results_from_raw(raceday.load_rt_results(raceday.day_dir(date) / "rt_results"), date)
            start = trackbias.start_minutes(d["発走時刻"])
            return d.loc[(start <= now.hour * 60 + now.minute - 20).to_numpy()], True, "速報"

        def fetch_odds(self, keys, now):
            return ""

        def odds(self, r, now):
            return realodds.load_race_odds(odds.odds_dir(env) / "rt" / date, r)
    raceday.run_once({**prep, "レース": [r0]}, LiveLatest(), t_run, log=lambda *a: None)
    fin = raceday.read_json(raceday.day_dir(date) / rid / "final.json")
    assert fin["オッズの取得時刻"] == f"{t_run + timedelta(seconds=2):%Y-%m-%d %H:%M:%S}"
    write("runB", t_run + timedelta(minutes=10), np.exp(rng.normal(0, 0.4, len(posts))))   # 次の回の版（使ってはいけない）
    r = why.rebuild(date, rid, "final", env)
    assert r["snap"]["取得時刻"] == fin["オッズの取得時刻"] and r["一致"] and r["予測の差"] < 1e-12
    assert not [n for n in r["メモ"] if "取得時刻" in n]
    assert "保存した買い目の取得時刻" in r["オッズの選び方"] and "使ったレース" in r["当日の結果の選び方"]
    # 取得時刻の記録が無い古い買い目は、作成時刻までに取った版（v22 の探し方）
    old = dict(fin)
    old.pop("オッズの取得時刻")
    raceday.write_json(raceday.day_dir(date) / rid / "final.json", old)
    r2 = why.rebuild(date, rid, "final", env)
    assert r2["snap"]["取得時刻"] < fin["オッズの取得時刻"] and "記録が無い" in r2["オッズの選び方"]
