"""v24 案 F'（15点の上限で予算が余ったときだけ入れ替える）。本物のシート・タスクスケジューラ・JV-Link には触れない。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import bets, fill, market, raceday, v9  # noqa: E402
from test_v8 import v8_env  # noqa: E402,F401


def _race(n, seed, conc=0.6):
    rng = np.random.default_rng(seed)
    q = rng.dirichlet(np.ones(n) * conc)
    p = q * np.exp(rng.normal(0, 0.3, n))
    p /= p.sum()
    return (market.trifecta_tensor(p, 0.85, 0.75), market.combo_probabilities(market.trifecta_tensor(q, 0.85, 0.75)),
            p, np.arange(1, n + 1))


def test_fill_only_when_capped_with_leftover_and_never_worse():
    lower = fill.lower_table(None)
    capped = swapped = 0
    for seed in range(120):
        P, Q, p, posts = _race(int(8 + seed % 10), seed)
        f = bets.mixed(P, Q, p, posts, margin=1.4, max_points=15)
        x = fill.mixed_fill(P, Q, p, posts, margin=1.4, max_points=15, lower=lower)
        cap = len(f.bets) == 15 and f.invest < bets.BUDGET
        assert x.fill["上限で余り"] == cap
        if not x.fill["入れ替え"]:
            assert [(b.kind, b.combo, b.stake) for b in x.bets] == [(b.kind, b.combo, b.stake) for b in f.bets]
            assert x.predicted == f.predicted
        else:
            swapped += 1
            assert cap and x.predicted > f.predicted
            assert len(x.bets) <= 15 and x.invest <= bets.BUDGET and x.invest > f.invest
            keep = {(b.kind, b.combo): b.stake for b in f.bets}
            for b in x.bets:                                   # F の組の金額は変えない
                if (b.kind, b.combo) in keep:
                    assert b.stake == keep[(b.kind, b.combo)]
            for b in x.fill["入れた"]:                          # 入れた組は r の下側でも 5万円 × k に届く
                ix = [int(h) - 1 for h in b.combo]
                qv = Q[b.kind][tuple(ix)] if b.kind in ("3連単", "3連複") else Q[b.kind][ix[0], ix[1]]
                est = market.estimated_payout(float(qv), b.kind)
                r = x.fill["r の下側"][(b.kind, b.combo)]
                assert est * r * b.stake / 100 >= 50_000 * 1.4 - 1e-6 and r <= 1.0
        capped += cap
    assert capped > 10 and swapped > 5


def test_lower_table_sources():
    n = fill.MIN_SAMPLES
    s = pd.concat([pd.DataFrame({"区分": "重賞", "券種": "3連複", "帯": "10〜50倍", "r": np.linspace(0.8, 1.2, n)}),
                   pd.DataFrame({"区分": "平場", "券種": "馬連", "帯": "10〜50倍", "r": np.linspace(0.6, 1.0, n)}),
                   pd.DataFrame({"区分": "重賞", "券種": "馬連", "帯": "10〜50倍", "r": np.full(n - 1, 2.0)})])
    t = fill.lower_table(s)
    assert t[("3連複", "10〜50倍")][1] == "重賞" and t[("3連複", "10〜50倍")][0] == pytest.approx(np.quantile(np.linspace(0.8, 1.2, n), 0.2))
    assert t[("馬連", "10〜50倍")][1] == "平場"                                       # 重賞が 29 個 → 平場
    assert t[("3連単", "〜10倍")][1] == "仮の分布" and t[("3連単", "〜10倍")][0] == pytest.approx(np.exp(-0.8416 * 0.1), abs=1e-4)


def test_compute_plan_fill_setting(root):
    from test_raceday import COEFS, _race as race_df, _snap
    off = raceday.compute_plan(race_df(), _snap(), COEFS, None, results_ok=False)
    on = raceday.compute_plan(race_df(), _snap(), dict(COEFS, 入れ替え=True), None, results_ok=False)
    assert off["買い方"] == "F" and on["買い方"].startswith("F'")
    assert not raceday.fill_on(COEFS) and raceday.fill_on(dict(COEFS, 入れ替え=True))
    if on["入れ替え"] is None:                                                # 上限で余らなければ同じ
        assert [(b["券種"], b["組番"], b["金額"]) for b in on["買い目"]] == [(b["券種"], b["組番"], b["金額"]) for b in off["買い目"]]
    else:
        assert on["予測の達成確率"] > off["予測の達成確率"]


def test_freeze_and_prep_fill_flag(root, capsys):
    from test_raceday import COEFS
    raceday.write_json(raceday.raceday_dir() / "coefs" / "coefs_20261031.json", dict(COEFS))
    assert raceday.main(["freeze", "--fill", "on"]) == 0
    assert raceday.read_json(raceday.frozen_path())["入れ替え"] is True and "入れ替え" in capsys.readouterr().out
    assert raceday.main(["freeze"]) == 0                                            # 指定しなければ元の係数の値（無ければ off）
    assert raceday.read_json(raceday.frozen_path())["入れ替え"] is False


@pytest.fixture()
def root(tmp_path, monkeypatch):
    from src import predict
    monkeypatch.setattr(predict, "data_root", lambda: tmp_path)
    return tmp_path


def test_fill_check_and_decide_on_synthetic(v8_env, capsys):  # noqa: F811
    from src import v8
    from test_v8 import _write_synthetic_odds
    assert v8.main(["--data", str(v8_env), "--rounds", "10", "tilt", "--sample", "5"]) == 0
    assert v8.main(["--data", str(v8_env), "--rounds", "10", "odds-targets", "--n-flat", "60"]) == 0
    targets = pd.read_csv(v8_env.parent / "v8" / "odds_targets.csv", dtype={"レースID": str}, encoding="utf-8-sig")
    _write_synthetic_odds(v8_env, targets)
    capsys.readouterr()
    assert v9.main(["--data", str(v8_env), "--rounds", "10", "fill-check", "--draws", "1"]) == 0
    out = capsys.readouterr().out
    assert "=== 2. 確定オッズでの比べ方" in out and "=== 2b." in out and "r の下側（20% 点）" in out
    s = pd.read_csv(v8_env.parent / "v9" / "fill" / "check" / "fill_summary.csv", encoding="utf-8-sig")
    assert list(s["区分"]) == ["平場"]
    assert v9.main(["--data", str(v8_env), "--rounds", "10", "fill-decide", "--draws", "1"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("ルール：F' にするのは") and "■ 決定：有馬記念は" in out
    assert v9.decided_fill() in (True, False)
    assert v9.main(["--data", str(v8_env), "--rounds", "10", "fill-decide", "--draws", "1"]) == 1     # 1回だけ
    assert "すでに行われています" in capsys.readouterr().out
