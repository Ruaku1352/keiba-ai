"""v23：本番の流れ（raceday.compute_plan）と検証の流れ（v9 の F）が、同じ答えを出すかの確認（記述だけ）。

- parity：過去のレースで、検証の流れ（A）と、同じレースを compute_plan に通したもの（B）を比べる
- parity-live：当日の自動実行が動いた日について、本番で使った入力（速報の結果・脚質スコア・p）と、確定データで作り直した入力を比べる
- どちらも F の選び方・当日の自動実行・既定は変えない。12/15 の決定には使わない。案の数にも数えない
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import bets, market, predict, raceday, realodds, tilt

TOL = 1e-6                # 確率・項の「一致」とみなす差。検証の表は float32 で保存しているので、1e-8 程度の差は丸めの違い
TERM_COLS = tilt.DAY_TERMS
STAGES = ["頭数", "q（市場）", "脚質スコア", "当日の傾向", "p（市場＋3b）", "組の確率（Henery）", "買い目", "予測の達成確率"]


def parity_dir() -> Path:
    d = raceday.raceday_dir() / "parity"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _maxdiff(a, b) -> float:
    a, b = np.asarray(a, dtype="float64"), np.asarray(b, dtype="float64")
    if a.shape != b.shape:
        return np.inf
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(np.where(both_nan, 0.0, a - b))
    d = np.where(np.isnan(d), np.inf, d)                   # 片方だけ NaN は食い違い
    return float(d.max()) if d.size else 0.0


def _bet_key(kind: str, combo) -> tuple:
    c = tuple(int(x) for x in combo)
    return (kind, tuple(sorted(c)) if kind in ("馬連", "3連複") else c)


def fold_coefs(coef_table: pd.DataFrame, fold) -> dict | None:
    """v8 tilt の 3b の係数の表から、その fold の β・θ を compute_plan の形に。"""
    r = coef_table.loc[coef_table["検証fold"].astype(str) == str(fold)]
    if r.empty:
        return None
    r = r.iloc[0]
    return {"β": [float(r["β（市場）"])] + [float(r[f"θ（{c}）"]) for c in TERM_COLS], "項": list(TERM_COLS)}


def compare_race(rows_a: pd.DataFrame, style_a: pd.Series, coef: dict, g: float, d: float,
                 targets: pd.DataFrame, day_results: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """1レース：A（検証の表の値）と B（compute_plan）を比べる。rows_a は v8 の傾きの表（そのレースの行）。"""
    a = rows_a.sort_values("馬番").copy()
    a["馬番"] = pd.to_numeric(a["馬番"], errors="coerce").astype(int)
    posts_a = a["馬番"].to_numpy()
    q_a = a["市場確率"].to_numpy(dtype="float64")
    p_a = a["tilt3b"].to_numpy(dtype="float64")
    P_a = market.trifecta_tensor(p_a, g, d)
    Q_a = market.combo_probabilities(market.trifecta_tensor(q_a, g, d))
    plan_a = bets.mixed(P_a, Q_a, p_a, posts_a, margin=raceday.MARGIN, max_points=raceday.MAX_POINTS)
    bets_a = sorted((_bet_key(b.kind, b.combo), int(b.stake)) for b in plan_a.bets)

    snap = {"単勝": {int(h): float(o) for h, o in zip(a["馬番"], pd.to_numeric(a["単勝オッズ"], errors="coerce"))
                     if pd.notna(o) and o > 0}}
    dbg: dict = {}
    coefs_b = {**coef, "γ": g, "δ": d, "k": raceday.MARGIN, "m": 1.0}
    raceday.compute_plan(targets, snap, coefs_b, day_results, results_ok=True, debug=dbg)
    posts_b = dbg["馬番"]
    bets_b = sorted((_bet_key(k, c), s) for k, c, s in dbg["買い目"])

    out = {"頭数（検証）": len(posts_a), "頭数（本番）": len(posts_b)}
    same_posts = len(posts_a) == len(posts_b) and (posts_a == posts_b).all()
    terms_b = dbg["項"].set_index("馬番").reindex(posts_a) if same_posts else None
    horses = pd.DataFrame({"馬番": posts_a, "q（検証）": q_a, "p（検証）": p_a,
                           "脚質スコア（検証）": style_a.to_numpy(dtype="float64")})
    for c in TERM_COLS + ["当日_内枠傾向", "当日_前残り傾向", "当日_使えたレース数"]:
        horses[f"{c}（検証）"] = pd.to_numeric(a[c], errors="coerce").to_numpy(dtype="float64") if c in a.columns else np.nan
    if same_posts:
        horses["q（本番）"] = dbg["q"]
        horses["p（本番）"] = dbg["p"]
        horses["脚質スコア（本番）"] = pd.to_numeric(targets.set_index(pd.to_numeric(targets["馬番"]).astype(int))["脚質スコア"],
                                                errors="coerce").reindex(posts_a).to_numpy(dtype="float64")
        for c in TERM_COLS + ["当日_内枠傾向", "当日_前残り傾向", "当日_使えたレース数"]:
            horses[f"{c}（本番）"] = pd.to_numeric(terms_b[c], errors="coerce").to_numpy(dtype="float64") \
                if c in terms_b.columns else np.nan
        out["q の差の最大"] = _maxdiff(q_a, dbg["q"])
        out["脚質スコアの差の最大"] = _maxdiff(horses["脚質スコア（検証）"], horses["脚質スコア（本番）"])
        # 項は fillna(0) して使う（検証も本番も同じ）。脚質が欠けた馬は項が 0 になる
        out["項の差の最大"] = max(_maxdiff(horses[f"{c}（検証）"].fillna(0), horses[f"{c}（本番）"].fillna(0)) for c in TERM_COLS)
        out["傾向の差の最大"] = max(_maxdiff(horses[f"{c}（検証）"], horses[f"{c}（本番）"])
                              for c in ("当日_内枠傾向", "当日_前残り傾向"))
        out["使えたレース数（検証）"] = horses["当日_使えたレース数（検証）"].max()
        out["使えたレース数（本番）"] = horses["当日_使えたレース数（本番）"].max()
        out["p の差の最大"] = _maxdiff(p_a, dbg["p"])
        out["3連単の確率の差の最大"] = _maxdiff(P_a, dbg["P"])
        out["推定配当の元の確率（Q）の差の最大"] = max(_maxdiff(Q_a[k], dbg["Q"][k]) for k in Q_a)
    else:
        for c in ("q の差の最大", "脚質スコアの差の最大", "項の差の最大", "傾向の差の最大", "p の差の最大",
                  "3連単の確率の差の最大", "推定配当の元の確率（Q）の差の最大"):
            out[c] = np.nan
    out["買い目が一致"] = bets_a == bets_b
    out["点数（検証）"], out["点数（本番）"] = len(bets_a), len(bets_b)
    out["予測（検証）"], out["予測（本番）"] = plan_a.predicted, dbg["予測"]
    out["予測の差"] = abs(plan_a.predicted - dbg["予測"])
    out["最初に食い違う所"] = first_mismatch(out, same_posts)
    return out, horses


def first_mismatch(o: dict, same_posts: bool) -> str:
    if not same_posts:
        return "頭数"
    if o["q の差の最大"] > TOL:
        return "q（市場）"
    if o["脚質スコアの差の最大"] > TOL:
        return "脚質スコア"
    if o["傾向の差の最大"] > TOL or o["項の差の最大"] > TOL or o["使えたレース数（検証）"] != o["使えたレース数（本番）"]:
        return "当日の傾向"
    if o["p の差の最大"] > TOL:
        return "p（市場＋3b）"
    if o["3連単の確率の差の最大"] > TOL or o["推定配当の元の確率（Q）の差の最大"] > TOL:
        return "組の確率（Henery）"
    if not o["買い目が一致"]:
        return "買い目"
    if o["予測の差"] > TOL:
        return "予測の達成確率"
    return "一致"


def _targets_for(rr: pd.DataFrame, rid: str) -> pd.DataFrame:
    """prep のドライラン（prep_replay・build_prep）と同じ作り方の対象の行（結果の列は空、脚質スコアは本番の作り方）。"""
    t = predict.blank_results(rr.loc[rr["レースID"].astype(str) == rid])
    t = t.copy()
    t["脚質スコア"] = raceday.style_scores(rr, t)
    t["着順"] = np.nan
    for c in raceday.TARGET_COLUMNS:
        if c not in t.columns:
            t[c] = np.nan
    t["レースID"] = t["レースID"].astype(str)
    return t[raceday.TARGET_COLUMNS]


def calibration_table(pred: pd.Series, hit: pd.Series, hot: pd.Series, edges=(0.12, 0.13)) -> pd.DataFrame:
    """予測の達成確率の帯ごとに、どれか1点でも当たったレースの割合（と熱い当たりの割合）。"""
    from . import trifecta
    e = [-np.inf, *edges, np.inf]
    labels = [f"{edges[0]:.0%} 未満"] + [f"{a:.0%}〜{b:.0%}" for a, b in zip(edges[:-1], edges[1:])] + [f"{edges[-1]:.0%} 以上"]
    band = pd.cut(pred.astype(float), e, labels=labels, right=False)
    rows = []
    for lab in labels:
        m = (band == lab).to_numpy()
        n = int(m.sum())
        if not n:
            rows.append({"予測の達成確率の帯": lab, "レース数": 0})
            continue
        h, k = int(hit[m].astype(bool).sum()), int(hot[m].astype(bool).sum())
        lo, hi = trifecta.wilson_interval(h, n)
        rows.append({"予測の達成確率の帯": lab, "レース数": n, "予測の達成確率（平均）": float(pred[m].mean()),
                     "どれか1点でも当たった割合": h / n, "その下限": lo, "その上限": hi, "熱い当たりの割合": k / n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1・3：parity（過去のレースで A と B を比べる）と、検証の平場の較正の表
# ---------------------------------------------------------------------------
def run_parity(args) -> int:
    from . import v8
    print("※ 記述だけ。F の選び方・当日の自動実行・既定は変えない。12/15 の決定には使わない。案の数にも数えない")
    years = [int(y) for y in str(args.years).split(",") if y.strip()]
    ns = argparse_ns(args)
    clock = v8._Clock()
    ds = v8._load(ns, clock)
    base = v8._oof(ns, ds, "base")
    merged, coef_tables, _ = v8.tilt_tables(ns, ds, base)
    disc_f = v8.fold_discounts(merged, "市場確率", base.table)
    clock.step("脚質スコア（検証の作り方）を計算中 ...")
    style = tilt.style_frame(ds)[["レースID", "血統登録番号", "脚質スコア"]]
    style["レースID"] = style["レースID"].astype(str)
    m = merged.copy()
    m["レースID"] = m["レースID"].astype(str)
    m = m.merge(style, on=["レースID", "血統登録番号"], how="left")
    m = m.loc[pd.to_datetime(m["レース日付"]).dt.year.isin(years)]
    rng = np.random.default_rng(args.seed)
    rr = ds.race_result.copy()
    rr["レースID"] = rr["レースID"].astype(str)
    picked = []
    for kind, sel in (("平場", ~m["重賞"]), ("重賞", m["重賞"])):
        ids = np.array(sorted(m.loc[sel, "レースID"].unique()))
        if len(ids) > args.n:
            ids = rng.choice(ids, args.n, replace=False)
        picked += [(kind, r) for r in sorted(ids)]
    clock.step(f"{len(picked)} レースを、検証の流れ（A）と本番の流れ（B：compute_plan）で計算中 ...")
    races, horses = [], []
    for kind, rid in picked:
        a = m.loc[m["レースID"] == rid]
        fold = a["fold"].iloc[0]
        coef = fold_coefs(coef_tables["3b"], fold)
        base_row = {"区分": kind, "レースID": rid, "日付": f"{pd.to_datetime(a['レース日付'].iloc[0]):%Y-%m-%d}", "fold": fold}
        if coef is None or fold not in disc_f or not np.isfinite(a["tilt3b"].astype(float)).all():
            races.append({**base_row, "最初に食い違う所": "（比べられない：係数・確率が無い）"})
            continue
        g, d, _ = disc_f[fold]
        date = f"{pd.to_datetime(a['レース日付'].iloc[0]):%Y%m%d}"
        try:
            targets = _targets_for(rr, rid)
            post = raceday.post_time(date, str(targets["発走時刻"].iloc[0]).zfill(4))
            src = raceday.ReplaySource(ds, date)
            day, _, _ = src.fetch_results(post - timedelta(minutes=raceday.FINAL_BEFORE))   # 本番と同じ締切（発走40分前まで）
            o, h = compare_race(a, a["脚質スコア"], coef, g, d, targets, day)
        except Exception as e:                              # そのレースだけ。理由を残す
            races.append({**base_row, "最初に食い違う所": f"（本番の流れで計算できない: {type(e).__name__}: {e}）"})
            continue
        races.append({**base_row, "γ": g, "δ": d, **o})
        horses.append(h.assign(区分=kind, レースID=rid))
    clock.step("完了\n")
    rt = pd.DataFrame(races)
    ht = pd.concat(horses, ignore_index=True) if horses else pd.DataFrame()
    show_parity_summary(rt)
    out = parity_dir()
    rt.to_csv(out / "parity_races.csv", index=False, encoding="utf-8-sig")
    ht.to_csv(out / "parity_horses.csv", index=False, encoding="utf-8-sig")
    # 3：検証（v9）の平場の較正（予測の達成確率の帯 × どれか1点でも当たった割合）
    if not args.no_calibration:
        flat = m.loc[~m["重賞"]] if args.calib_all_years else merged.loc[~merged["重賞"]]
        ids = np.array(sorted(flat["レースID"].astype(str).unique()))
        if args.calib_n and len(ids) > args.calib_n:
            ids = rng.choice(ids, args.calib_n, replace=False)
        clock.step(f"検証の平場 {len(ids):,} レースで F の予測と当たりを計算中（較正の表）...")
        sub = merged.loc[merged["レースID"].astype(str).isin(set(ids))]
        from . import v9
        plans = v9.f_plan_races(sub, ds.payout_df, disc_f, "平場", {})
        pr = pd.DataFrame([{"レースID": p["レースID"], "予測": p["プラン"][float(raceday.MARGIN)]["予測"],
                            "当たり": any(b["実際の払戻"] > 0 for b in p["買い目"]),
                            "熱い": sum(b["実際の払戻"] * b["金額"] / 100 for b in p["買い目"]) >= raceday.TARGET}
                           for p in plans])
        cal_v9 = calibration_table(pr["予測"], pr["当たり"], pr["熱い"]) if not pr.empty else pd.DataFrame()
        print(f"\n=== 3. 較正：検証（v9 の F・平場 {len(pr):,} レース。確定オッズの検証の形） ===")
        _print(cal_v9)
        cal_v9.to_csv(out / "calibration_v9_flat.csv", index=False, encoding="utf-8-sig")
    show_practice_calibration(out)
    print(f"\n保存: {out / 'parity_races.csv'}（レースごと）・parity_horses.csv（馬ごと）・calibration_*.csv")
    return 0


def argparse_ns(args):
    """v8 の読み込み関数が見る項目（data・folds・refresh・rounds）。"""
    from types import SimpleNamespace
    return SimpleNamespace(data=args.data, folds=getattr(args, "folds", None), refresh=False,
                           rounds=getattr(args, "rounds", predict.DEFAULT_ROUNDS))


def _print(t: pd.DataFrame) -> None:
    if t is None or t.empty:
        print("（ありません）")
        return
    s = t.copy()
    for c in s.columns:
        if any(k in str(c) for k in ("割合", "下限", "上限", "予測の達成確率（平均）")):
            s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(s.to_string(index=False))


def show_parity_summary(rt: pd.DataFrame) -> None:
    print("=== 1. 同じ入力なら同じ答えか（A：検証の流れ v9 の F ／ B：本番の流れ compute_plan。係数・γ・δ は検証のその fold と同じ） ===")
    if rt.empty:
        print("（比べたレースがありません）")
        return
    checks = [("頭数", lambda g: g["頭数（検証）"] == g["頭数（本番）"], None),
              ("q（市場）", lambda g: g["q の差の最大"] <= TOL, "q の差の最大"),
              ("脚質スコア", lambda g: g["脚質スコアの差の最大"] <= TOL, "脚質スコアの差の最大"),
              ("当日の傾向（内枠・前残り）", lambda g: g["傾向の差の最大"] <= TOL, "傾向の差の最大"),
              ("当日の傾向の項", lambda g: g["項の差の最大"] <= TOL, "項の差の最大"),
              ("使えたレース数", lambda g: g["使えたレース数（検証）"] == g["使えたレース数（本番）"], None),
              ("p（市場＋3b）", lambda g: g["p の差の最大"] <= TOL, "p の差の最大"),
              ("3連単の確率（Henery）", lambda g: g["3連単の確率の差の最大"] <= TOL, "3連単の確率の差の最大"),
              ("買い目と金額", lambda g: g["買い目が一致"].astype(bool), None),
              ("予測の達成確率", lambda g: g["予測の差"] <= TOL, "予測の差")]
    ok_rows = rt.loc[~rt["最初に食い違う所"].astype(str).str.startswith("（")]
    for kind, g in ok_rows.groupby("区分", sort=False):
        print(f"\n--- {kind}（{len(g)} レース） ---")
        for name, f, col in checks:
            try:
                ok = f(g).fillna(False)
            except KeyError:
                continue
            mx = "" if col is None else f"・差の最大 {pd.to_numeric(g[col], errors='coerce').replace(np.inf, np.nan).max():.3g}"
            print(f"  {name:<18} 一致 {int(ok.sum())} / {len(g)}（{ok.mean():.1%}）{mx}")
        cnt = g["最初に食い違う所"].value_counts()
        print("  最初に食い違う所: " + " / ".join(f"{k} {v}" for k, v in cnt.items()))
    bad = rt.loc[rt["最初に食い違う所"].astype(str).str.startswith("（")]
    if not bad.empty:
        print(f"\n  比べられなかったレース {len(bad)}: " + " / ".join(f"{k} {v}" for k, v in bad["最初に食い違う所"].value_counts().items()))
    mism = ok_rows.loc[ok_rows["最初に食い違う所"] != "一致"]
    print("\n■ 見立て：" + ("本番の流れと検証の流れは、比べたレースでは一致している" if mism.empty and not ok_rows.empty else
                          f"一致しないレースがある（{len(mism)} / {len(ok_rows)}）。最初に食い違う所が多いのは「"
                          f"{mism['最初に食い違う所'].value_counts().index[0] if not mism.empty else ''}」。"
                          "parity_races.csv・parity_horses.csv で中身を確かめる（直すのは確認のあと）"))


def show_practice_calibration(out: Path) -> None:
    path = raceday.practice_dir() / "records.csv"
    print("\n=== 3. 較正：練習（本番の形・平場。20分前ごろのオッズ） ===")
    if not path.exists():
        print("（練習の記録がありません）")
        return
    rec = pd.read_csv(path, dtype={"レースID": str}, encoding="utf-8-sig")
    rec = rec.loc[rec["区分"] == "平場"]
    cal = calibration_table(rec["予測の達成確率"], rec["的中"], rec["熱い"]) if not rec.empty else pd.DataFrame()
    _print(cal)
    cal.to_csv(out / "calibration_practice_flat.csv", index=False, encoding="utf-8-sig")
    print("    予測の達成確率は「5万円以上になる確率」。どれか1点でも当たる確率とは別のものなので、同じ値にはならない（帯ごとの並び方を見る）")


# ---------------------------------------------------------------------------
# 2：parity-live（本番で実際に使った入力と、確定データで作り直した入力）
# ---------------------------------------------------------------------------
LIVE_COLS = ["着順", "_4コーナー順位", "発走時刻", "公式出走頭数", "競馬場コード", "芝・ダート区分", "馬番"]


def live_dates(since: str = "20261031") -> list[str]:
    base = raceday.raceday_dir()
    return sorted(d.name for d in base.glob("2*") if d.is_dir() and d.name >= since and (d / "prep.json").exists())


def compare_day_results(live: pd.DataFrame, conf: pd.DataFrame) -> pd.DataFrame:
    """速報（0B12）から作った当日の結果と確定データを、レースごとに比べる（当日の傾向の計算に使う列）。"""
    rows = []
    k = ["レースID", "馬番"]
    lv = live.assign(レースID=live["レースID"].astype(str), 馬番=pd.to_numeric(live["馬番"], errors="coerce"))
    cf = conf.assign(レースID=conf["レースID"].astype(str), 馬番=pd.to_numeric(conf["馬番"], errors="coerce"))
    for rid, c in cf.groupby("レースID", sort=True):
        l_ = lv.loc[lv["レースID"] == rid]
        row = {"レースID": rid, "R": int(rid[-2:]), "速報にある": not l_.empty, "頭数（確定）": len(c), "頭数（速報）": len(l_)}
        if not l_.empty:
            j = c.merge(l_, on=k, how="outer", suffixes=("（確定）", "（速報）"), indicator=True)
            row["馬が合わない"] = int((j["_merge"] != "both").sum())
            for col in LIVE_COLS[:-1]:
                a = j.get(f"{col}（確定）")
                b = j.get(f"{col}（速報）")
                if a is None or b is None:
                    row[f"{col} の食い違い"] = "列なし"
                    continue
                an, bn = pd.to_numeric(a, errors="coerce"), pd.to_numeric(b, errors="coerce")
                if an.notna().any() or bn.notna().any():
                    diff = ~((an == bn) | (an.isna() & bn.isna()))
                else:
                    diff = a.astype(str) != b.astype(str)
                row[f"{col} の食い違い"] = int(diff.sum())
            c4 = pd.to_numeric(j.get("_4コーナー順位（速報）"), errors="coerce")
            row["速報で4角が欠けた馬"] = int((c4.isna() | (c4 <= 0)).sum())
            c4c = pd.to_numeric(j.get("_4コーナー順位（確定）"), errors="coerce")
            row["確定で4角が欠けた馬"] = int((c4c.isna() | (c4c <= 0)).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _arrived(date: str, live: pd.DataFrame, at: datetime) -> pd.DataFrame:
    """その時刻までに届いていた速報の結果（result_times.csv があれば初めて取れた時刻で。無ければ全部）。"""
    path = raceday.day_dir(date) / "result_times.csv"
    if not path.exists() or live.empty:
        return live
    t = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    col = next((c for c in t.columns if "時刻" in c and "発走" not in c), None)
    if col is None:
        return live
    first = t.drop_duplicates("レースID").set_index("レースID")[col]
    # 「初めて取れた時刻」は時刻だけ（HH:MM:SS。その日の分）
    ok = {rid for rid, v in first.items() if str(v) not in ("", "nan") and str(v)[-8:] <= at.strftime("%H:%M:%S")}
    return live.loc[live["レースID"].astype(str).isin(ok)]


def _cutoff(day: pd.DataFrame, post: datetime) -> pd.DataFrame:
    """本番と同じ締切：対象の発走の 40 分前までに発走したレース。"""
    if day is None or day.empty:
        return day
    from . import trackbias
    start = trackbias.start_minutes(day["発走時刻"])
    return day.loc[(start <= post.hour * 60 + post.minute - (raceday.CUTOFF_MIN + raceday.DELAY_MIN)).to_numpy()]


def run_parity_live(args) -> int:
    from . import jvmap
    print("※ 記述だけ。本番で使った入力（速報の結果・脚質スコア・p）と、あとから確定データで作り直した入力を比べる")
    dates = [d for d in (args.date.split(",") if args.date else live_dates()) if d]
    if not dates:
        print("当日の自動実行の記録（data\\raceday\\<日付>\\prep.json）がありません")
        return 1
    ds = jvmap.build_dataset(args.data)
    rr = ds.race_result.copy()
    rr["レースID"] = rr["レースID"].astype(str)
    style_v = tilt.style_frame(ds)[["レースID", "血統登録番号", "脚質スコア"]].assign(
        レースID=lambda x: x["レースID"].astype(str))
    out = parity_dir()
    res_all, terms_all, style_all, p_all = [], [], [], []
    for date in dates:
        prep = raceday.read_json(raceday.day_dir(date) / "prep.json")
        conf_day = rr.loc[pd.to_datetime(rr["レース日付"]) == pd.Timestamp(date)]
        rt = raceday.day_dir(date) / "rt_results"
        live_day = pd.DataFrame()
        if (rt / "RA.csv").exists() and (rt / "SE.csv").exists():
            try:
                live_day = raceday.day_results_from_raw(raceday.load_rt_results(rt), date)
            except Exception as e:
                print(f"[{date}] 速報の結果を読めない: {type(e).__name__}: {e}")
        print(f"\n[{date}] 確定データ {conf_day['レースID'].nunique()} レース・速報の結果 "
              f"{live_day['レースID'].nunique() if not live_day.empty else 0} レース")
        if conf_day.empty:
            print("  確定データがまだありません（月曜の fetch のあとに）")
            continue
        if not live_day.empty:
            cmp = compare_day_results(live_day, conf_day).assign(日付=date)
            res_all.append(cmp)
            have = cmp.loc[cmp["速報にある"]]
            bad4 = int((have["速報で4角が欠けた馬"] > have["確定で4角が欠けた馬"]).sum()) if not have.empty else 0
            print(f"  当日の結果：速報にあるレース {len(have)}・4角の位置が速報で欠けたレース {bad4}・"
                  f"着順の食い違いのあるレース {int((have.get('着順 の食い違い', 0) != 0).sum()) if not have.empty else 0}")
        targets_all = pd.DataFrame(prep["対象"])
        targets_all["レースID"] = targets_all["レースID"].astype(str)
        for r in prep["レース"]:
            rid = str(r["レースID"])
            post = raceday.post_time(date, r["発走時刻"])
            fin = raceday.read_json(raceday.day_dir(date) / rid / "final.json")
            at = datetime.strptime(fin["作成時刻"], "%Y-%m-%d %H:%M:%S") if fin else post - timedelta(minutes=raceday.FINAL_BEFORE)
            tg = targets_all.loc[targets_all["レースID"] == rid].copy()
            # 脚質スコア：本番（prep）の値と、検証の作り方の値
            sv = tg[["レースID", "血統登録番号", "馬番", "脚質スコア"]].merge(
                style_v, on=["レースID", "血統登録番号"], how="left", suffixes=("（本番）", "（検証の作り方）"))
            style_all.append(sv.assign(日付=date))
            n_nan = int(pd.to_numeric(sv["脚質スコア（本番）"], errors="coerce").isna().sum())
            d_style = _maxdiff(sv["脚質スコア（本番）"], sv["脚質スコア（検証の作り方）"])
            # 当日の傾向：本番の入力（その時刻までに届いた速報）と確定データ
            live_in = _cutoff(_arrived(date, live_day, at), post) if not live_day.empty else live_day
            conf_in = _cutoff(conf_day, post)
            tl, used_l = raceday.day_terms(tg, live_in) if live_in is not None and not live_in.empty else (None, [])
            tc, used_c = raceday.day_terms(tg, conf_in)
            trow = {"日付": date, "レースID": rid, "レース": f"{r['競馬場名']}{int(rid[-2:])}R {r['競走名']}",
                    "使えたレース（本番）": "・".join(used_l), "使えたレース（確定）": "・".join(used_c)}
            for c in ("当日_内枠傾向", "当日_前残り傾向", "当日_使えたレース数"):
                trow[f"{c}（本番）"] = float(tl[c].iloc[0]) if tl is not None and c in tl.columns else np.nan
                trow[f"{c}（確定）"] = float(tc[c].iloc[0]) if c in tc.columns else np.nan
            terms_all.append(trow)
            # p：本番の入力で作り直した p（＝本番の p）と、確定データ・同じ時刻のオッズで作り直した p
            prow = {"日付": date, "レースID": rid, "レース": trow["レース"], "脚質スコアが欠けた馬（本番）": n_nan,
                    "脚質スコアの差の最大": d_style}
            snap = realodds.load_race_odds(realodds.odds.odds_dir(args.data) / "rt" / date, rid,
                                           before=at.strftime("%Y-%m-%d %H:%M:%S"))
            if not snap or not fin:
                prow["メモ"] = "最終の買い目かその時刻のオッズが無い"
                p_all.append(prow)
                continue
            try:
                d1, d2 = {}, {}
                ok_live = bool(fin.get("当日の結果を使えた", True))
                raceday.compute_plan(tg, dict(snap), prep["係数"], live_in, ok_live, debug=d1)
                tg2 = tg.drop(columns=["脚質スコア"]).merge(style_v, on=["レースID", "血統登録番号"], how="left")
                raceday.compute_plan(tg2, dict(snap), prep["係数"], conf_in, True, debug=d2)
            except Exception as e:
                prow["メモ"] = f"作り直せない: {type(e).__name__}: {e}"
                p_all.append(prow)
                continue
            saved = sorted((_bet_key(b["券種"], b["馬番"]), int(b.get("元の金額", b["金額"]))) for b in fin["買い目"])
            again = sorted((_bet_key(k, c), s) for k, c, s in d1["買い目"])
            conf_b = sorted((_bet_key(k, c), s) for k, c, s in d2["買い目"])
            prow.update({"本番の入力で作り直すと保存した買い目と同じ": saved == again,
                         "p の差の最大（本番 − 確定データ）": _maxdiff(d1["p"], d2["p"]) if len(d1["p"]) == len(d2["p"]) else np.nan,
                         "買い目が同じ（本番と確定データ）": again == conf_b,
                         "予測（本番）": d1["予測"], "予測（確定データ）": d2["予測"], "メモ": ""})
            p_all.append(prow)
    sections = [("当日の結果（速報 vs 確定）", res_all, "parity_live_results.csv"),
                ("当日の傾向（本番 vs 確定）", terms_all, "parity_live_terms.csv"),
                ("脚質スコア（本番 vs 検証の作り方）", style_all, "parity_live_style.csv"),
                ("本番の重賞の p", p_all, "parity_live_p.csv")]
    for title, parts, name in sections:
        t = pd.concat(parts, ignore_index=True) if parts and isinstance(parts[0], pd.DataFrame) else pd.DataFrame(parts)
        t.to_csv(out / name, index=False, encoding="utf-8-sig")
        if name == "parity_live_terms.csv" and not t.empty:
            print("\n=== 2. 当日の傾向（本番の入力 vs 確定データ） ===")
            with pd.option_context("display.width", 300, "display.max_columns", 30):
                print(t.to_string(index=False))
        if name == "parity_live_style.csv" and not t.empty:
            n = pd.to_numeric(t["脚質スコア（本番）"], errors="coerce")
            v = pd.to_numeric(t["脚質スコア（検証の作り方）"], errors="coerce")
            same = ((n - v).abs() <= 1e-6) | (n.isna() & v.isna())
            print(f"\n=== 2. 脚質スコア：{len(t)} 頭のうち一致 {int(same.sum())}・本番で欠けた（NaN）馬 {int(n.isna().sum())}"
                  f"（検証の作り方でも欠けた馬 {int(v.isna().sum())}） ===")
        if name == "parity_live_p.csv" and not t.empty:
            print("\n=== 2. 本番の重賞の p（本番の入力で作り直した p と、確定データ・同じ時刻のオッズで作り直した p） ===")
            with pd.option_context("display.width", 300, "display.max_columns", 30):
                print(t.to_string(index=False))
    print(f"\n保存: {out}（parity_live_*.csv）")
    return 0
