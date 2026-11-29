"""v23：本番の流れ（raceday.compute_plan）と検証の流れ（v9 の F）の照合（src/parity.py）。

本物のシート・タスクスケジューラ・JV-Link には触れない（合成データと保存したファイルだけ）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src import parity, raceday  # noqa: E402
from test_v8 import v8_env  # noqa: E402,F401
from test_raceday import env, root  # noqa: E402,F401


def test_parity_runs_on_synthetic_data(v8_env, capsys):  # noqa: F811
    from src import v8
    assert v8.main(["--data", str(v8_env), "--rounds", "10", "tilt", "--sample", "5"]) == 0
    capsys.readouterr()
    assert raceday.main(["--data", str(v8_env), "parity", "--years", "2014,2015", "--n", "15", "--calib-n", "40",
                         "--rounds", "10"]) == 0
    out = capsys.readouterr().out
    print(out)
    t = pd.read_csv(raceday.raceday_dir() / "parity" / "parity_races.csv", dtype={"レースID": str}, encoding="utf-8-sig")
    assert set(t["区分"]) <= {"平場", "重賞"} and len(t) > 0
    assert "=== 1." in out and "=== 3." in out and "■ 見立て" in out
    assert (raceday.raceday_dir() / "parity" / "calibration_v9_flat.csv").exists()


def _live_day(env):
    """合成データの重賞の日を「本番で動いた日」として作る：速報の結果（rt_results）・速報オッズ（rt）・prep・final。"""
    from datetime import datetime, timedelta
    from src import jvmap, odds, realodds
    ds = jvmap.build_dataset(env)
    rr = ds.race_result
    graded = rr.loc[rr["リステッド・重賞競走"].isin(["G1", "G2", "G3", "G"])]
    day = pd.to_datetime(graded["レース日付"]).sort_values().iloc[-1]
    date = f"{day:%Y%m%d}"
    ids = graded.loc[pd.to_datetime(graded["レース日付"]) == day, "レースID"].astype(str).unique()
    # 速報の結果：その日の RA・SE（速報の CSV には _seq の列が無い）
    raw = jvmap.load_raw(env)
    rt = raceday.day_dir(date) / "rt_results"
    rt.mkdir(parents=True, exist_ok=True)
    for t in ("RA", "SE"):
        x = raw[t]
        x = x.loc[(x["id.Year"].astype(str) == date[:4]) & (x["id.MonthDay"].astype(str).str.zfill(4) == date[4:])]
        x.drop(columns=[c for c in ("_seq",) if c in x.columns]).to_csv(rt / f"{t}.csv", index=False, encoding="utf-8-sig")
    # 速報オッズ（単勝だけ・朝9時に取った版）
    w = odds.OddsWriter(odds.odds_dir(env) / "rt" / date, label="0B30")
    for rid in ids:
        r = rr.loc[rr["レースID"].astype(str) == rid].sort_values("馬番")
        posts = r["馬番"].astype(int).to_numpy()
        o = r["単勝オッズ"].astype(float).to_numpy()
        w.add(odds.OddsRecord("O1", rid, date, "1", 20200101, f"{date[4:]}0900", posts.astype(np.int32),
                              np.round(o * 10).astype(np.int32), np.ones(len(posts), np.int16)),
              fetched_at=f"{date[:4]}-{date[4:6]}-{date[6:]} 09:00:00")
    w.flush()
    prep = raceday.prep_replay(ds, date)
    raceday.write_json(raceday.day_dir(date) / "prep.json", prep)

    class LiveLike:
        timing: dict = {}

        def fetch_results(self, now):
            d = raceday.day_results_from_raw(raceday.load_rt_results(rt), date)
            from src import trackbias
            start = trackbias.start_minutes(d["発走時刻"])
            return d.loc[(start <= now.hour * 60 + now.minute - 20).to_numpy()], True, "速報"

        def fetch_odds(self, keys, now):
            return ""

        def odds(self, rid, now):
            return realodds.load_race_odds(odds.odds_dir(env) / "rt" / date, rid, before=now.strftime("%Y-%m-%d %H:%M:%S"))
    for r in prep["レース"]:
        post = raceday.post_time(date, r["発走時刻"])
        raceday.run_once(prep, LiveLike(), post - timedelta(minutes=20), log=lambda *a: None)
    return ds, date, ids


def test_parity_live_reproduces_saved_plans(env, capsys):
    ds, date, ids = _live_day(env)
    for rid in ids:
        assert (raceday.day_dir(date) / rid / "final.json").exists()
    capsys.readouterr()
    assert raceday.main(["--data", str(env), "parity-live", "--date", date]) == 0
    out = capsys.readouterr().out
    print(out)
    base = raceday.raceday_dir() / "parity"
    res = pd.read_csv(base / "parity_live_results.csv", dtype={"レースID": str}, encoding="utf-8-sig")
    assert res["速報にある"].all() and (res["着順 の食い違い"] == 0).all() and (res["馬が合わない"] == 0).all()
    p = pd.read_csv(base / "parity_live_p.csv", dtype={"レースID": str}, encoding="utf-8-sig")
    assert set(p["レースID"]) == set(ids)
    assert p["本番の入力で作り直すと保存した買い目と同じ"].astype(bool).all()        # 作り直しが本番と同じ（照合の道具の確かめ）
    st = pd.read_csv(base / "parity_live_style.csv", dtype={"レースID": str}, encoding="utf-8-sig")
    assert len(st) > 0 and "=== 2." in out


def test_calibration_table_bands():
    pred = pd.Series([0.10, 0.115, 0.125, 0.128, 0.14, 0.2])
    hit = pd.Series([1, 0, 1, 1, 0, 1])
    hot = pd.Series([0, 0, 1, 0, 0, 1])
    t = parity.calibration_table(pred, hit, hot)
    assert list(t["レース数"]) == [2, 2, 2]
    assert list(t["どれか1点でも当たった割合"]) == [0.5, 1.0, 0.5]


def test_first_mismatch_order():
    o = {"q の差の最大": 0.0, "脚質スコアの差の最大": 0.0, "傾向の差の最大": 0.2, "項の差の最大": 0.0,
         "使えたレース数（検証）": 2, "使えたレース数（本番）": 2, "p の差の最大": 0.1, "3連単の確率の差の最大": 0.1,
         "推定配当の元の確率（Q）の差の最大": 0.0, "買い目が一致": False, "予測の差": 0.1}
    assert parity.first_mismatch(o, True) == "当日の傾向"
    assert parity.first_mismatch(o, False) == "頭数"
    o.update({"傾向の差の最大": 0.0})
    assert parity.first_mismatch(o, True) == "p（市場＋3b）"
