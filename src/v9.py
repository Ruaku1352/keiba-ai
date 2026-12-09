"""v9：重賞で1回だけ行う確認のテスト（内容と判定のルールは結果を見る前に固定したもの）。

    py -m src.v9 confirm        F・F2・B を重賞（fold 2〜5、2014年〜2026-10-25）で比べ、判定を出す

■ 比べる3つ（これ以外の案の重賞での成績は計算しない）
  F  : 券種混合（3連単・3連複・馬単・馬連）・金額の余裕 ×1.4・15点まで・予算 12,000円。
       確率 = 市場（単勝の確定オッズ）＋当日の傾向（3b。同じ日・同じ競馬場・同じ芝ダで発走40分以上前に発走したレース）。
       係数はその fold より前の fold の平場で推定（v8 の tilt と同じ）。3連単などは Henery 型（γ・δ は市場の確率について前の fold の平場で）
  F2 : 買い方・金額・点数・予算は F と同じ。確率 ∝ exp(0.5·log モデル + 0.5·log 市場)（レース内で正規化）。
       モデルは B と同じ今のモデル。3b は入れない。γ・δ はこの確率について前の fold の平場で推定
  F・F2 とも、配当の推定は市場の確率と払戻率から（v8 と同じ）
  B  : 今のモデルの上位6頭の3連単BOX（120点・12,000円）

■ 判定（主指標）
  1レースごとに「払戻の合計 ≥ 50,000円」（熱い当たり）。同じレース同士の対応のある比較で F − B と F2 − B の差の
  97.5% 区間（候補が2つなので 95% より厳しく。方法は v8 と同じ Newcombe 法10・正確な McNemar）。
  下限が 0 を超えた案を合格。両方合格なら達成率の高いほう、片方だけならその案、どちらも合格しなければ B のまま。

■ やり直しの扱い
  結果は data/v9/confirm_<日時>/ に毎回別に保存し、前の結果は消さない。2回目以降は --rerun-reason（直したことの説明）が要る。
  data/v9/confirm_runs.csv に、実行ごとの日時・判定・理由を残す。
"""

from __future__ import annotations

import argparse
import statistics
import zlib
from datetime import datetime

import numpy as np
import pandas as pd

from . import bets, market, predict
from . import trifecta as tri
from . import v8

TARGET = bets.TARGET
MARGIN = 1.4
MAX_POINTS = 15
BOX_SIZE = 6
UNTIL = "2026-10-25"
CONFIRM_Z = statistics.NormalDist().inv_cdf(1 - 0.025 / 2)      # 97.5% 区間
NAMES = {"F": "F（券種混合・市場＋3b）", "F2": "F2（券種混合・モデル0.5＋市場0.5）", "B": "B（モデルの上位6頭BOX）"}
RULE = ("F − B と F2 − B の達成率の差の 97.5% 区間の下限が 0 を超えた案を合格。両方合格なら達成率の高いほう、"
        "片方だけならその案を採用、どちらも合格しなければ B のまま")


def v9_dir():
    d = predict.data_root() / "v9"
    d.mkdir(parents=True, exist_ok=True)
    return d


def add_f2(table: pd.DataFrame) -> pd.DataFrame:
    """F2 の確率：exp(0.5·log モデル + 0.5·log 市場) をレース内で正規化。"""
    t = table.copy()
    u = 0.5 * np.log(t["prob"].astype("float64").clip(lower=1e-12)) + \
        0.5 * np.log(t["市場確率"].astype("float64").clip(lower=1e-12))
    e = np.exp(u - u.groupby(t["レースID"]).transform("max"))
    t["F2確率"] = e / e.groupby(t["レースID"]).transform("sum")
    t.loc[t["prob"].isna() | t["市場確率"].isna(), "F2確率"] = np.nan
    return t


def graded_rows(table: pd.DataFrame, folds, until: str) -> pd.DataFrame:
    t = table.loc[table["重賞"] & table["fold"].isin(set(folds))]
    return t.loc[pd.to_datetime(t["レース日付"]) <= pd.Timestamp(until)]


def evaluate(t: pd.DataFrame, payout: pd.DataFrame, disc_f: dict, disc_f2: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """重賞を1レースずつ、F・F2・B で評価する（1レース・1案1行）。どれかが作れないレースは全部の案から外す（同じレースで比べる）。

    戻り値: (結果, 外したレースとその理由)
    """
    t, starts = market.race_slices(t)
    pay = payout.set_index("レースID")
    rows, skipped = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        r = t.iloc[a:b]
        rid = r["レースID"].iloc[0]
        fold = r["fold"].iloc[0]
        q = r["市場確率"].to_numpy(dtype="float64")
        pf = r["tilt3b"].to_numpy(dtype="float64")
        p2 = r["F2確率"].to_numpy(dtype="float64")
        pm = r["prob"].to_numpy(dtype="float64")
        posts = pd.to_numeric(r["馬番"], errors="coerce").to_numpy()
        why = None
        if rid not in pay.index:
            why = "払戻が無い"
        elif b - a < 4:
            why = "出走4頭未満"
        elif not (np.isfinite(q).all() and (q > 0).all()):
            why = "単勝オッズが欠けている"
        elif not (np.isfinite(pf).all() and np.isfinite(p2).all() and np.isfinite(pm).all() and np.isfinite(posts).all()):
            why = "確率か馬番が欠けている"
        elif fold not in disc_f or fold not in disc_f2:
            why = "その fold の γ・δ が無い"
        wins = bets.winning_combos(pay.loc[rid]) if why is None else None
        if why is None and not wins["3連単"]:
            why = "3連単の払戻が無い"
        if why:
            skipped.append({"レースID": rid, "理由": why})
            continue
        posts = posts.astype(int)
        g, d, _ = disc_f[fold]
        Q = market.combo_probabilities(market.trifecta_tensor(q, g, d))       # 配当の推定は F・F2 とも市場から
        plan_f = bets.mixed(market.trifecta_tensor(pf, g, d), Q, pf, posts, margin=MARGIN, max_points=MAX_POINTS)
        g2, d2, _ = disc_f2[fold]
        plan_f2 = bets.mixed(market.trifecta_tensor(p2, g2, d2), Q, p2, posts, margin=MARGIN, max_points=MAX_POINTS)
        plan_b = bets.box(pm, posts, size=BOX_SIZE)
        base = {"レースID": rid, "レース日付": r["レース日付"].iloc[0], "fold": fold,
                "グレード": str(r["リステッド・重賞競走"].iloc[0]), "頭数": b - a}
        for key, plan in (("F", plan_f), ("F2", plan_f2), ("B", plan_b)):
            rows.append({**base, "案": NAMES[key], "投資": plan.invest, "払戻": bets.realized(plan, wins),
                         "点数": len(plan.bets),
                         "予測の達成確率": plan.predicted if key != "B" else np.nan,
                         "買い目": "; ".join(f"{x.kind} {'-'.join(map(str, x.combo))} {x.stake}円" for x in plan.bets)})
    return pd.DataFrame(rows), pd.DataFrame(skipped, columns=["レースID", "理由"])


def summary(rows: pd.DataFrame, by=("案",)) -> pd.DataFrame:
    out = []
    for key, g in rows.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        n = len(g)
        hot = int((g["払戻"] >= TARGET).sum())
        lo, hi = tri.wilson_interval(hot, n)
        pred = g["予測の達成確率"].mean()
        out.append({**dict(zip(by, key)), "レース数": n, "熱い当たり": hot, "達成率": hot / n, "下限": lo, "上限": hi,
                    "的中率": float((g["払戻"] > 0).mean()),
                    "回収率": float(g["払戻"].sum() / g["投資"].sum()) if g["投資"].sum() else np.nan,
                    "平均点数": float(g["点数"].mean()), "平均投資": float(g["投資"].mean()),
                    "予測の達成確率（平均）": pred, "予測 − 実際": pred - hot / n if pd.notna(pred) else np.nan})
    return pd.DataFrame(out)


def paired(rows: pd.DataFrame, x: str, y: str, z: float = CONFIRM_Z) -> dict:
    hot = rows.assign(熱い=rows["払戻"] >= TARGET).pivot_table(index="レースID", columns="案", values="熱い",
                                                               aggfunc="first")
    both = hot[[x, y]].dropna()
    t = tri.paired_proportion_test(both[x].astype(bool).to_numpy(), both[y].astype(bool).to_numpy(), z)
    return {"比較": f"{x} − {y}", "レース数": t["n"], "前者だけ熱い当たり": t["xだけ"], "後者だけ熱い当たり": t["yだけ"],
            "両方": t["両方"], "差": t["差"], "差の下限": t["差下限"], "差の上限": t["差上限"], "p値": t["p値"]}


def judge(rows: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """判定のルール。戻り値: (採用する案のキー F / F2 / B, F − B・F2 − B の表)。"""
    tab = pd.DataFrame([paired(rows, NAMES["F"], NAMES["B"]), paired(rows, NAMES["F2"], NAMES["B"])])
    tab["合格"] = tab["差の下限"] > 0
    passed = [k for k, ok in zip(("F", "F2"), tab["合格"]) if ok]
    if not passed:
        return "B", tab
    if len(passed) == 1:
        return passed[0], tab
    rate = summary(rows).set_index("案")["達成率"]
    return max(passed, key=lambda k: rate[NAMES[k]]), tab


def hot_payout_distribution(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for name, g in rows.groupby("案", sort=False):
        h = g.loc[g["払戻"] >= TARGET, "払戻"]
        out.append({"案": name, "件数": len(h), "中央値": h.median() if len(h) else np.nan,
                    "第1四分位": h.quantile(0.25) if len(h) else np.nan,
                    "第3四分位": h.quantile(0.75) if len(h) else np.nan, "最大": h.max() if len(h) else np.nan})
    return pd.DataFrame(out)


def _previous_runs():
    path = v9_dir() / "confirm_runs.csv"
    return (pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()), path


def _cmd_confirm(args) -> int:
    prev, runs_path = _previous_runs()
    if not prev.empty and not args.rerun_reason:
        print("確認のテストはすでに実行されています（data/v9/confirm_runs.csv）:")
        print(prev.to_string(index=False))
        print("\n実装のバグを直してやり直すときだけ、--rerun-reason \"直したこと\" を付けて実行してください"
              "（F・F2・B の定義と判定のルールは変えない。前の結果は消さずに残す）")
        return 1
    clock = v8._Clock()
    ds = v8._load(args, clock)
    base = v8._oof(args, ds, "base")
    merged, _, _ = v8.tilt_tables(args, ds, base)
    folds = [f.name for f in v8._folds(args)][1:]                           # fold 2〜5
    clock.step("γ・δ を推定中（F：市場の確率 / F2：モデル0.5＋市場0.5。どちらも前の fold の平場で）...")
    disc_f = v8.fold_discounts(merged, "市場確率", base.table)
    b2 = add_f2(base.table)
    disc_f2 = v8.fold_discounts(b2.loc[b2["fold"].isin(set(merged["fold"]))], "F2確率", b2)
    k = ["レースID", "血統登録番号"]
    t = graded_rows(merged, folds, args.until).merge(b2[k + ["F2確率"]], on=k, how="left")
    clock.step(f"重賞 {t['レースID'].nunique():,} レースで F・F2・B を計算中 ...")
    rows, skipped = evaluate(t, ds.payout_df, disc_f, disc_f2)
    # 3b の確率を作れない重賞（1着が同着・単勝オッズが欠けている）も、外したレースとして数える
    every = graded_rows(base.table, folds, args.until)["レースID"].unique()
    lost = sorted(set(every) - set(t["レースID"]))
    skipped = pd.concat([skipped, pd.DataFrame({"レースID": lost, "理由": "1着が同着か単勝オッズが欠けている"})],
                        ignore_index=True)
    clock.step("完了\n")
    if rows.empty:
        print("評価できる重賞がありません")
        return 1
    adopt, tab = judge(rows)
    verdict = {"F": f"F を採用（{NAMES['F']}）", "F2": f"F2 を採用（{NAMES['F2']}）",
               "B": "B のまま（どちらも合格しなかった）"}[adopt]
    span = f"{pd.to_datetime(rows['レース日付']).min():%Y-%m-%d} 〜 {pd.to_datetime(rows['レース日付']).max():%Y-%m-%d}"
    print("=" * 110)
    print(f"■ 判定：{verdict}")
    for _, r in tab.iterrows():
        print(f"  {r['比較']}: 差 {r['差']:+.2%}  97.5% 区間 [{r['差の下限']:+.2%}, {r['差の上限']:+.2%}]  p値 {r['p値']:.4f}"
              f"  → {'合格' if r['合格'] else '不合格'}")
    print(f"  重賞 {rows['レースID'].nunique():,} レース（{span}、fold {', '.join(folds)}）。外したレース {len(skipped):,}")
    print(f"  ルール（結果を見る前に決めたもの）：{RULE}")
    print("=" * 110)
    print("\n=== 判定に使った比較（同じレース。97.5% 区間） ===")
    v8._show(tab, pct=("差",))
    ref = pd.DataFrame([paired(rows, NAMES["F"], NAMES["F2"])])
    print("\n=== 参考：F − F2（判定には使わない。97.5% 区間） ===")
    v8._show(ref, pct=("差",))
    summ = summary(rows)
    print("\n=== 参考：達成率（Wilson 95% 区間）・的中率・回収率・点数・投資・予測の達成確率 ===")
    v8._show(summ, pct=("率", "限", "確率（", "予測 −"), money=("投資",))
    grade = summary(rows, by=("グレード", "案"))
    print("\n=== 参考：グレード別（数が少ないので参考のみ） ===")
    v8._show(grade[["グレード", "案", "レース数", "熱い当たり", "達成率", "下限", "上限"]], pct=("率", "限"))
    by_fold = summary(rows, by=("fold", "案"))
    print("\n=== 参考：fold ごと ===")
    v8._show(by_fold[["fold", "案", "レース数", "熱い当たり", "達成率", "下限", "上限"]], pct=("率", "限"))
    dist = hot_payout_distribution(rows)
    print("\n=== 参考：熱い当たりになったレースの払戻の分布（円） ===")
    v8._show(dist, money=("中央値", "四分位", "最大"))
    if len(skipped):
        print("\n=== 外したレース（理由別） ===")
        print(skipped.groupby("理由").size().to_string())
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = v9_dir() / f"confirm_{stamp}"
    n = 2
    while out.exists():                                     # 前の結果は上書きしない
        out = v9_dir() / f"confirm_{stamp}_{n}"
        n += 1
    out.mkdir(parents=True)
    for name, df in [("judgement", tab.assign(判定=verdict, ルール=RULE)), ("f_minus_f2", ref), ("summary", summ),
                     ("by_grade", grade), ("by_fold", by_fold), ("hot_payouts", dist), ("races", rows),
                     ("skipped", skipped)]:
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    log = pd.concat([prev, pd.DataFrame([{"実行日時": stamp, "判定": verdict, "重賞のレース数": rows["レースID"].nunique(),
                                          "F−B 下限": tab["差の下限"].iloc[0], "F2−B 下限": tab["差の下限"].iloc[1],
                                          "やり直しの理由": args.rerun_reason or "", "保存先": str(out)}])],
                    ignore_index=True)
    log.to_csv(runs_path, index=False, encoding="utf-8-sig")
    print(f"\n  保存: {out}（実行の記録: {runs_path}）")
    if not prev.empty:
        print(f"\n[記録] やり直し（理由: {args.rerun_reason}）。前回までの判定:")
        print(prev[["実行日時", "判定", "やり直しの理由"]].to_string(index=False))
    print(f"\n■ 判定（再掲）：{verdict}")
    return 0


# ---------------------------------------------------------------------------
# v11 2：点数の少ない買い目の「勝者の呪い」の確認（記述だけ。判定には使わない。案の数にも数えない）
# ---------------------------------------------------------------------------
POINT_BUCKETS = [(1, 1, "1点"), (2, 3, "2〜3点"), (4, 6, "4〜6点"), (7, 99, "7点以上")]
CONC_BINS = [0, 0.3, 0.5, 0.7, 0.9, 1.0001]


def _bucket(n: int) -> str:
    return next(label for lo, hi, label in POINT_BUCKETS if lo <= n <= hi)


def curse_rows(t: pd.DataFrame, payout: pd.DataFrame, disc_f: dict, kind: str, final_odds: dict | None = None):
    """F の買い目を作り直し、レースごと（点数・予測・実際・集中度）と買い目ごと（推定配当・当たる確率・確定オッズ）の行。"""
    from . import realodds
    t, starts = market.race_slices(t)
    pay = payout.set_index("レースID")
    races, bet_rows = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        r = t.iloc[a:b]
        rid = r["レースID"].iloc[0]
        fold = r["fold"].iloc[0]
        q = r["市場確率"].to_numpy(dtype="float64")
        pf = r["tilt3b"].to_numpy(dtype="float64")
        posts = pd.to_numeric(r["馬番"], errors="coerce").to_numpy()
        if rid not in pay.index or b - a < 4 or fold not in disc_f or not (np.isfinite(q).all() and (q > 0).all()
                                                                            and np.isfinite(pf).all() and np.isfinite(posts).all()):
            continue
        wins = bets.winning_combos(pay.loc[rid])
        if not wins["3連単"]:
            continue
        posts = posts.astype(int)
        g, d, _ = disc_f[fold]
        Q = market.combo_probabilities(market.trifecta_tensor(q, g, d))
        P = market.trifecta_tensor(pf, g, d)
        Pc = market.combo_probabilities(P)
        plan = bets.mixed(P, Q, pf, posts, margin=MARGIN, max_points=MAX_POINTS)
        if not plan.bets:
            continue
        index = {int(x): i for i, x in enumerate(posts)}
        T = None
        if final_odds is not None and str(rid) in final_odds:
            T = realodds.payout_tables(final_odds[str(rid)], posts)
        pb = []
        for x in plan.bets:
            ix = [index[h] for h in x.combo]
            look = (lambda M: M[tuple(ix)]) if x.kind in ("3連単", "3連複") else (lambda M: M[ix[0], ix[1]])
            p_b = float(look(Pc[x.kind]))
            est = market.estimated_payout(float(look(Q[x.kind])), x.kind)
            key = tuple(sorted(x.combo)) if x.kind in ("3連複", "馬連") else tuple(x.combo)
            real = float(look(T[x.kind])) if T is not None else np.nan
            pb.append(p_b)
            bet_rows.append({"区分": kind, "レースID": rid, "券種": x.kind, "金額": x.stake, "当たる確率（予測）": p_b,
                             "推定配当": est, "確定オッズの配当": real if np.isfinite(real) else np.nan,
                             "確定÷推定": real / est if np.isfinite(real) and est > 0 else np.nan,
                             "当たった": key in wins.get(x.kind, {})})
        realized = bets.realized(plan, wins)
        races.append({"区分": kind, "レースID": rid, "点数": len(plan.bets), "点数の区分": _bucket(len(plan.bets)),
                      "予測の達成確率": plan.predicted, "熱い": realized >= TARGET,
                      "集中度": max(pb) / sum(pb) if sum(pb) > 0 else np.nan})
    return pd.DataFrame(races), pd.DataFrame(bet_rows)


def _rate_table(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(by, sort=False, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        n, hot = len(g), int(g["熱い"].sum())
        lo, hi = tri.wilson_interval(hot, n)
        pred = float(g["予測の達成確率"].mean())
        out.append({**dict(zip(by, key)), "レース数": n, "予測の達成確率（平均）": pred, "実際の達成率": hot / n,
                    "下限": lo, "上限": hi, "実際 − 予測": hot / n - pred})
    return pd.DataFrame(out)


def _cmd_curse(args) -> int:
    from . import realodds
    clock = v8._Clock()
    ds = v8._load(args, clock)
    base = v8._oof(args, ds, "base")
    merged, _, _ = v8.tilt_tables(args, ds, base)
    folds = [f.name for f in v8._folds(args)][1:]
    disc_f = v8.fold_discounts(merged, "市場確率", base.table)
    graded = graded_rows(merged, folds, args.until)
    flat = merged.loc[~merged["重賞"] & merged["fold"].isin(set(folds))]
    path = v8.experiment.v8_dir() / "odds_targets.csv"
    targets = pd.read_csv(path, dtype={"レースID": str}, encoding="utf-8-sig") if path.exists() else pd.DataFrame()
    if not args.flat_all:
        ids = set(targets.loc[targets["区分"] == "平場サンプル", "レースID"]) if not targets.empty else set()
        if not ids:
            rng = np.random.default_rng(0)
            u = flat["レースID"].unique()
            ids = set(rng.choice(u, size=min(5000, len(u)), replace=False))
        flat = flat.loc[flat["レースID"].astype(str).isin(ids)]
    odds_ids = set(targets["レースID"]) if not targets.empty else set()
    clock.step(f"確定オッズを読み込み中（取り直した {len(odds_ids):,} レース）...")
    final_odds = realodds.load_final_odds(odds_ids, base=args.data) if odds_ids else {}
    clock.step(f"F の買い目を作り直し中（重賞 {graded['レースID'].nunique():,}・平場 {flat['レースID'].nunique():,} レース）...")
    r1, b1 = curse_rows(graded, ds.payout_df, disc_f, "重賞", final_odds)
    r2, b2 = curse_rows(flat, ds.payout_df, disc_f, "平場", final_odds)
    clock.step("完了\n")
    races = pd.concat([r1, r2], ignore_index=True)
    bets_df = pd.concat([b1, b2], ignore_index=True)
    print("※ 記述だけ（判定には使わない。案の数にも数えない）。F の定義は変えない")
    print("\n=== 1 最終の点数ごとの、予測の達成確率と実際（Wilson 95% 区間） ===")
    races["点数の区分"] = pd.Categorical(races["点数の区分"], [x[2] for x in POINT_BUCKETS], ordered=True)
    t1 = _rate_table(races.sort_values("点数の区分"), ["区分", "点数の区分"])
    v8._show(t1, pct=("率", "限", "確率（", "−"))
    print("\n=== 2 買い目ごとの 確定オッズの配当 ÷ 推定配当（取り直した確定オッズがあるレースだけ）。比の5区間ごとに、"
          "予測の当たる確率の合計と実際の的中数 ===")
    bb = bets_df.loc[bets_df["確定÷推定"].notna()].copy()
    t2 = pd.DataFrame()
    if len(bb) >= 5:
        bb["比の区間"] = pd.qcut(bb["確定÷推定"].rank(method="first"), 5, labels=[f"第{i}五分位" for i in range(1, 6)])
        rows = []
        for (k, band), g in bb.groupby(["区分", "比の区間"], observed=True):
            rows.append({"区分": k, "比の区間": band, "買い目の数": len(g),
                         "確定÷推定（範囲）": f"{g['確定÷推定'].min():.2f}〜{g['確定÷推定'].max():.2f}",
                         "確定÷推定（中央値）": float(g["確定÷推定"].median()),
                         "予測の的中数（当たる確率の合計）": float(g["当たる確率（予測）"].sum()),
                         "実際の的中数": int(g["当たった"].sum()),
                         "実際 ÷ 予測": float(g["当たった"].sum() / g["当たる確率（予測）"].sum())})
        t2 = pd.DataFrame(rows)
        v8._show(t2)
        print("    確定÷推定 が小さい（推定配当を高く見すぎた）組ほど、実際の的中が予測より少なければ「勝者の呪い」に近い形")
    else:
        print("（確定オッズのある買い目がありません。v8 の odds-targets と fetch-odds --targets のあとに）")
    print("\n=== 3 集中度（予測の当たる確率が一番大きい買い目 ÷ 買い目全体の当たる確率の合計）ごとの、予測と実際 ===")
    races["集中度の区間"] = pd.cut(races["集中度"], CONC_BINS, right=False,
                               labels=["〜0.3", "0.3〜0.5", "0.5〜0.7", "0.7〜0.9", "0.9〜"])
    t3 = _rate_table(races.sort_values("集中度の区間"), ["区分", "集中度の区間"])
    v8._show(t3, pct=("率", "限", "確率（", "−"))
    out = v9_dir() / "curse"
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [("by_points", t1), ("by_ratio", t2), ("by_concentration", t3), ("races", races), ("bets", bets_df)]:
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"\n  保存: {out}")
    return 0


# ---------------------------------------------------------------------------
# v12 1：付け替えの効果の試算（記述だけ・F の中身は変えない。当日の運用の確認として扱い、案の数に数えない）
# ---------------------------------------------------------------------------
REBALANCE_M = (1.00, 1.05, 1.10, 1.15, 1.20)
ASSUMED_LOG_SD = 0.10            # 仮の分布：log r ~ 正規(0, 0.10)
MIN_DRIFT_SAMPLES = 30           # 集めたデータで、券種 × オッズの帯の組がこれより少なければ仮の分布で引く


REBALANCE_K = (1.0, 1.1, 1.2, 1.3, 1.4)


def f_plan_races(t: pd.DataFrame, payout: pd.DataFrame, disc_f: dict, kind: str, final_odds: dict,
                 ks=(MARGIN,), fill: bool = False, lower: dict | None = None) -> list[dict]:
    """curse と同じ F の買い目（1レース1つ）を、最初の金額の余裕 k ごとに選び直す（確率の表はレースごとに1回だけ作る）。

    買い目ごとに確定オッズ（倍。無ければ None）と、当たったときの実際の払戻（100円あたり）。
    戻り値の各レース：{"区分", "レースID", "プラン": {k: {"買い目", "予測", "点数", "投資"}}, "買い目": k = 1.4（または最初の k）の買い目}
    """
    from . import realodds
    t, starts = market.race_slices(t)
    pay = payout.set_index("レースID")
    out = []
    for a, b in zip(starts[:-1], starts[1:]):
        r = t.iloc[a:b]
        rid, fold = r["レースID"].iloc[0], r["fold"].iloc[0]
        q = r["市場確率"].to_numpy(dtype="float64")
        pf = r["tilt3b"].to_numpy(dtype="float64")
        posts = pd.to_numeric(r["馬番"], errors="coerce").to_numpy()
        if rid not in pay.index or b - a < 4 or fold not in disc_f or not (np.isfinite(q).all() and (q > 0).all()
                                                                            and np.isfinite(pf).all() and np.isfinite(posts).all()):
            continue
        wins = bets.winning_combos(pay.loc[rid])
        if not wins["3連単"]:
            continue
        posts = posts.astype(int)
        g, d, _ = disc_f[fold]
        Q = market.combo_probabilities(market.trifecta_tensor(q, g, d))
        P = market.trifecta_tensor(pf, g, d)
        T = realodds.payout_tables(final_odds[str(rid)], posts) if str(rid) in final_odds else None
        index = {int(x): i for i, x in enumerate(posts)}
        plans = {}
        for k in ks:
            if fill:                                         # v24：F'（15点で予算が余ったときだけ入れ替え）
                from . import fill as fill_mod
                plan = fill_mod.mixed_fill(P, Q, pf, posts, margin=k, max_points=MAX_POINTS, lower=lower)
            else:
                plan = bets.mixed(P, Q, pf, posts, margin=k, max_points=MAX_POINTS)
            if not plan.bets:
                continue
            rows = []
            for x in plan.bets:
                ix = [index[h] for h in x.combo]
                fin = None
                if T is not None:
                    v = T[x.kind][tuple(ix)] if x.kind in ("3連単", "3連複") else T[x.kind][ix[0], ix[1]]
                    fin = float(v) / 100 if np.isfinite(v) and v > 0 else None
                key = tuple(sorted(x.combo)) if x.kind in ("3連複", "馬連") else tuple(x.combo)
                rows.append({"券種": x.kind, "組": key, "金額": int(x.stake), "確定オッズ": fin,
                             "実際の払戻": wins.get(x.kind, {}).get(key, 0.0)})
            plans[float(k)] = {"買い目": rows, "予測": plan.predicted, "点数": len(rows),
                               "投資": int(sum(x["金額"] for x in rows))}
        if len(plans) != len(ks):
            continue                                        # どれかの k で買い目が無いレースは全部の条件から外す（同じレースで比べる）
        first = plans.get(float(MARGIN), next(iter(plans.values())))
        out.append({"区分": kind, "レースID": str(rid), "プラン": plans, "買い目": first["買い目"]})
    return out


def _band(odds: float) -> str:
    from . import realodds
    i = int(np.searchsorted(realodds.ODDS_BINS[1:-1], odds, side="right"))
    return realodds.ODDS_BIN_LABELS[i]


DRIFT_SOURCES = ("all", "jusho", "jusho-hit")
DRIFT_SOURCE_LABELS = {"all": "全部のサンプル（区分を問わない）",
                       "jusho": "重賞のサンプル（足りない組は平場、平場も足りなければ仮の分布）",
                       "jusho-hit": "当たらなかった組は jusho のまま。当たった組は jusho で引いた log r を、平場で測った"
                                    "「当たった組 − 全部の組」の log r の中央値の差だけずらす（v26）"}
DRIFT_USED_KEYS = {"all": ("集めたデータ", "仮の分布"), "jusho": ("重賞", "平場", "仮の分布"),
                   "jusho-hit": ("重賞", "平場", "仮の分布", "当たり：セルのずらし", "当たり：券種のずらし",
                                 "当たり：全部のずらし", "当たり：ずらしなし")}
HIT_SHIFT_LEVELS = ("セル", "券種", "全部")


class DriftSampler:
    """r（確定 ÷ 20分前）を、券種 × オッズの帯ごとに引く。集めたデータが足りない組は仮の分布（log r ~ 正規(0, 0.10)）。

    source="all"：区分を問わず全部のサンプルから（v12〜v17 の動き）。
    source="jusho"（v18）：重賞（G1/G2/G3/G）のサンプルから。その組の重賞が MIN_DRIFT_SAMPLES 個未満なら同じ組の平場から、
    平場も足りなければ仮の分布から。
    key（レース・券種・組・何回目）を渡すと、同じ買い目には条件（k・m）が違っても同じ r を引く（対応のある比較のため）。
    """

    def __init__(self, mode: str, samples: pd.DataFrame | None, seed: int = 0, source: str = "all"):
        if source not in DRIFT_SOURCES:
            raise ValueError(f"ずれの出どころは {DRIFT_SOURCES} のどれか: {source}")
        self.mode = mode
        self.source = source
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.groups: dict = {}                    # 出どころ → {(券種, 帯): log r}
        self.shift: dict = {}                     # v26：(券種, 帯) → (ずらし幅, どの単位, 平場の当たった組の数)
        self.shift_rows: list = []
        if mode == "data" and samples is not None and not samples.empty:
            if source == "all":
                self.groups["集めたデータ"] = self._groups(samples)
            else:
                if "区分" not in samples.columns:
                    raise SystemExit("ずれのサンプルに「区分」（重賞・平場）がありません。`py -m src.raceday drift` を流し直してください")
                for name in ("重賞", "平場"):
                    self.groups[name] = self._groups(samples.loc[samples["区分"] == name])
                if source == "jusho-hit":
                    if "当たり" not in samples.columns:
                        raise SystemExit("ずれのサンプルに「当たり」（実際に当たった組か）がありません。"
                                         "月曜の fetch のあとに `py -m src.raceday drift` を流し直してください（v26）")
                    self._build_shift(samples)
        self.order = [k for k in DRIFT_USED_KEYS[source] if k not in ("仮の分布",) and not k.startswith("当たり")]
        self.used = {k: 0 for k in DRIFT_USED_KEYS[source]}
        self.cells: dict = {}                     # (券種, 帯) → {出どころ: 引いた数}
        self._cache: dict = {}

    def _build_shift(self, samples: pd.DataFrame) -> None:
        """平場で、当たった組と全部の組の log r の中央値の差（セル → 券種 → 全部。当たった組が 30 個以上の単位）。"""
        s = samples.loc[samples.get("払戻あり", pd.Series(True, index=samples.index)).astype(bool)].copy()
        s["lr"] = np.log(s["r"].astype("float64"))
        s["当たり"] = s["当たり"].astype(bool)
        flat, graded = s.loc[s["区分"] == "平場"], s.loc[s["区分"] == "重賞"]

        def delta(g):
            h = g.loc[g["当たり"], "lr"]
            return (float(h.median() - g["lr"].median()), int(len(h))) if len(h) else (float("nan"), 0)
        d_all, n_all = delta(flat)
        by_kind = {k: delta(g) for k, g in flat.groupby("券種")}
        cells = sorted(set(map(tuple, s[["券種", "帯"]].drop_duplicates().to_numpy())))
        for kind, band in cells:
            g = flat.loc[(flat["券種"] == kind) & (flat["帯"] == band)]
            dc, nc = delta(g) if not g.empty else (float("nan"), 0)
            dk, nk = by_kind.get(kind, (float("nan"), 0))
            if nc >= MIN_DRIFT_SAMPLES:
                use, level = dc, "セル"
            elif nk >= MIN_DRIFT_SAMPLES:
                use, level = dk, "券種"
            elif n_all > 0:
                use, level = d_all, "全部"
            else:
                use, level = 0.0, "ずらしなし"
            self.shift[(kind, band)] = (use, level, nc)
            gg = graded.loc[(graded["券種"] == kind) & (graded["帯"] == band)]
            dg, ng = delta(gg) if not gg.empty else (float("nan"), 0)
            self.shift_rows.append({"券種": kind, "帯": band, "平場の当たった組": nc, "平場のずらし幅（セル）": dc,
                                    "券種のずらし幅": dk, "券種の当たった組": nk, "全部のずらし幅": d_all, "全部の当たった組": n_all,
                                    "使ったずらし幅": use, "使った単位": level,
                                    "重賞の当たった組（参考）": ng, "重賞で測った差（参考・決定には使わない）": dg})
        self.shift_all = (d_all, n_all)

    def shift_table(self) -> pd.DataFrame:
        """v26：どのセルで、どのずらし幅を使ったか（重賞で測った差は参考）。"""
        from . import realodds
        t = pd.DataFrame(self.shift_rows)
        if t.empty:
            return t
        kinds = ["馬連", "馬単", "3連複", "3連単"]
        t["_k"] = t["券種"].map(lambda x: kinds.index(x) if x in kinds else 99)
        t["_b"] = t["帯"].map(lambda x: realodds.ODDS_BIN_LABELS.index(x) if x in realodds.ODDS_BIN_LABELS else 99)
        return t.sort_values(["_k", "_b"]).drop(columns=["_k", "_b"]).reset_index(drop=True)

    @staticmethod
    def _groups(samples: pd.DataFrame) -> dict:
        out = {}
        for (k, b), g in samples.groupby(["券種", "帯"]):
            if len(g) >= MIN_DRIFT_SAMPLES:
                out[(k, b)] = np.log(g["r"].to_numpy(dtype="float64"))
        return out

    def draw(self, kind: str, final_odds: float, key=None, hit: bool = False) -> float:
        """hit：実際に当たった組か（jusho-hit のときだけ効く。当たった組は引いた r を exp(ずらし幅) 倍する）。"""
        base = self._draw_base(kind, final_odds, key)
        if self.source != "jusho-hit" or not hit:
            return base
        cell = (kind, _band(final_odds))
        d, level, _ = self.shift.get(cell, (self.shift_all[0] if getattr(self, "shift_all", (0, 0))[1] else 0.0,
                                            "全部" if getattr(self, "shift_all", (0, 0))[1] else "ずらしなし", 0))
        if key is None or ("当たり", key) not in self._cache:
            self.used[f"当たり：{level}のずらし" if level != "ずらしなし" else "当たり：ずらしなし"] += 1
            if key is not None:
                self._cache[("当たり", key)] = True
        return float(base * np.exp(d))

    def _draw_base(self, kind: str, final_odds: float, key=None) -> float:
        if key is not None and key in self._cache:
            return self._cache[key]
        rng = self.rng if key is None else np.random.default_rng([self.seed, zlib.crc32(repr(key).encode())])
        # 帯は本来 20分前のオッズで決めるが、試算では確定オッズの帯で代わりにする
        cell = (kind, _band(final_odds))
        name, lr = "仮の分布", None
        for src in self.order:
            lr = self.groups.get(src, {}).get(cell)
            if lr is not None:
                name = src
                break
        self.used[name] += 1
        self.cells.setdefault(cell, {k: 0 for k in self.used if not k.startswith("当たり")})[name] += 1
        r = float(np.exp(lr[rng.integers(len(lr))])) if lr is not None else float(np.exp(rng.normal(0.0, ASSUMED_LOG_SD)))
        if key is not None:
            self._cache[key] = r
        return r

    def cell_table(self) -> pd.DataFrame:
        """券種 × 帯ごとに、どの出どころから何個引いたか。"""
        from . import realodds
        kinds = ["馬連", "馬単", "3連複", "3連単"]
        rows = [{"券種": k, "帯": b, **v} for (k, b), v in self.cells.items()]
        if not rows:
            return pd.DataFrame(columns=["券種", "帯", *self.used])
        t = pd.DataFrame(rows)
        t["_k"] = t["券種"].map(lambda x: kinds.index(x) if x in kinds else 99)
        t["_b"] = t["帯"].map(lambda x: realodds.ODDS_BIN_LABELS.index(x) if x in realodds.ODDS_BIN_LABELS else 99)
        return t.sort_values(["_k", "_b"]).drop(columns=["_k", "_b"]).reset_index(drop=True)

    def used_text(self) -> str:
        return " / ".join(f"{k} {v:,}" for k, v in self.used.items())


def simulate_bets(rows_in: list[dict], m: float | None, sampler: DriftSampler | None, key=None) -> dict:
    """買い目を付け替えて（20分前のオッズ = 確定 ÷ r）、実際の払戻で評価する。m が None なら付け替えなし、sampler が None ならずれなし。"""
    from . import raceday
    rows = []
    for b in rows_in:
        pre = None
        if b["確定オッズ"]:
            k = None if key is None else (key, b["券種"], b.get("組"))
            pre = b["確定オッズ"] / (sampler.draw(b["券種"], b["確定オッズ"], k, hit=bool(b.get("実際の払戻"))) if sampler else 1.0)
        rows.append({"金額": b["金額"], "本物のオッズ": pre})
    goal = TARGET * (m if m is not None else 1.0)
    moved = raceday.rebalance(rows, target=goal) if m is not None else {"点数": 0, "回した金額": 0}
    short = any(r["本物のオッズ"] and r["金額"] < raceday.stake_to_reach(r["本物のオッズ"], goal) for r in rows)
    pay = sum(r["金額"] * b["実際の払戻"] / 100 for r, b in zip(rows, rows_in))
    return {"払戻": pay, "熱い": pay >= TARGET, "当たったのに届かず": 0 < pay < TARGET, "補いきれず": short,
            "付け替え": moved["点数"] > 0, "付け替えた点数": moved["点数"], "回した金額": moved["回した金額"]}


def simulate_rebalance(race: dict, m: float, sampler: DriftSampler | None) -> dict:
    """1レース（k = 1.4 の買い目）を付け替えて評価する（v12 の形）。"""
    return simulate_bets(race["買い目"], m, sampler)


def evaluate_f(race: dict) -> dict:
    return simulate_bets(race["買い目"], None, None)


def kxm_summary(races: list[dict], drift: str, draws: int, seed: int, samples: pd.DataFrame | None,
                ks=REBALANCE_K, ms=REBALANCE_M, base=(MARGIN, 1.00), drift_source: str = "all",
                sampler_out: list | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """区分 × k × m（付け替えなし・m ごと）× ずれ（なし・あり）の表と、k を行・m を列にした熱い当たりの割合の表。

    今の形（k = 1.4・m = 1.00・ずれあり。--drift none ならずれなし）との対応のある比較。ずれありは draws 回の平均
    （同じ回は、同じ買い目に同じ r を引く。区間も各回の平均）。
    """
    stoch = drift != "none"
    data_label = "集めたデータ" if drift_source == "all" else "重賞のずれ（足りない組は平場・仮の分布）"
    label_drift = f"あり（{data_label if drift == 'data' else '仮の分布 log r ~ 正規(0, 0.10)'}・{draws}回の平均）"
    sampler = DriftSampler(drift, samples, seed=seed, source=drift_source) if stoch else None
    if sampler_out is not None and sampler is not None:
        sampler_out.append(sampler)
    n_draw = draws if stoch else 1
    out, pivots = [], {}
    for kind in dict.fromkeys(r["区分"] for r in races):
        rs = [r for r in races if r["区分"] == kind]
        n = len(rs)

        def run(k, m, drifted):
            res = []
            for j in range(n_draw if drifted else 1):
                res.append([simulate_bets(r["プラン"][float(k)]["買い目"], m, sampler if drifted else None,
                                          key=(r["レースID"], j) if drifted else None) for r in rs])
            return res
        base_runs = run(base[0], base[1], stoch)
        base_hot = [np.array([x["熱い"] for x in sim]) for sim in base_runs]
        piv = {}
        for k in ks:
            plans = [r["プラン"][float(k)] for r in rs]
            pred = float(np.mean([p_["予測"] for p_ in plans]))
            pts = float(np.mean([p_["点数"] for p_ in plans]))
            inv = float(np.mean([p_["投資"] for p_ in plans]))
            cap = float(np.mean([p_["点数"] >= MAX_POINTS for p_ in plans]))
            under = float(np.mean([p_["投資"] < bets.BUDGET for p_ in plans]))
            none_hot = np.array([x["熱い"] for x in run(k, None, False)[0]])
            conds = [("付け替えなし", None, False, "")] + \
                [(f"m = {m:.2f}", m, False, "なし（確定オッズ＝20分前）") for m in ms] + \
                ([(f"m = {m:.2f}", m, True, label_drift) for m in ms] if stoch else [])
            for name, m, drifted, dlabel in conds:
                runs = run(k, m, drifted)
                stats = []
                for j in range(len(base_hot)):
                    sim = runs[j if drifted else 0]
                    hot = np.array([x["熱い"] for x in sim])
                    t = tri.paired_proportion_test(hot, base_hot[j])
                    t0 = tri.paired_proportion_test(hot, none_hot)
                    stats.append({"rate": hot.mean(), "hot": int(hot.sum()), "xだけ": t["xだけ"], "yだけ": t["yだけ"],
                                  "差": t["差"], "差下限": t["差下限"], "差上限": t["差上限"],
                                  "vs_none": t0["差"], "vs_none_lo": t0["差下限"], "vs_none_hi": t0["差上限"],
                                  "short": np.mean([x["補いきれず"] for x in sim]),
                                  "moved": np.mean([x["付け替え"] for x in sim]),
                                  "pts": np.mean([x["付け替えた点数"] for x in sim]),
                                  "yen": np.mean([x["回した金額"] for x in sim]),
                                  "miss": sum(x["当たったのに届かず"] for x in sim)})
                avg = {key: float(np.mean([s_[key] for s_ in stats])) for key in stats[0]}
                lo, hi = tri.wilson_interval(int(round(avg["hot"])), n)
                out.append({"区分": kind, "k": k, "付け替え": name, "ずれ": dlabel, "レース数": n,
                            "熱い当たりの割合": avg["rate"], "下限": lo, "上限": hi,
                            "今の形と比べてこちらだけ熱い": avg["xだけ"], "今の形だけ熱い": avg["yだけ"],
                            "差（今の形との）": avg["差"], "差の下限": avg["差下限"], "差の上限": avg["差上限"],
                            "差（同じ k の付け替えなしとの）": avg["vs_none"],
                            "その差の下限": avg["vs_none_lo"], "その差の上限": avg["vs_none_hi"],
                            "予測の達成確率（平均）": pred, "点数（平均）": pts, "金額（平均）": inv,
                            "15点の上限に当たった割合": cap, "予算を使い切れなかった割合": under,
                            "付け替えが起きた割合": avg["moved"], "付け替えた点数（平均）": avg["pts"],
                            "回した金額（平均）": avg["yen"], "補いきれなかった組があった割合": avg["short"],
                            "当たったのに届かず": avg["miss"]})
                if name == "付け替えなし" or drifted == stoch:
                    piv.setdefault(f"k = {k:.1f}", {})[name] = avg["rate"]
        pivots[kind] = pd.DataFrame(piv).T[["付け替えなし"] + [f"m = {m:.2f}" for m in ms]]
    used = dict(sampler.used) if sampler else {"集めたデータ": 0, "仮の分布": 0}
    return pd.DataFrame(out), pivots, used


def rebalance_summary(races: list[dict], drift: str, draws: int, seed: int, samples: pd.DataFrame | None,
                      ms=REBALANCE_M) -> tuple[pd.DataFrame, dict]:
    """v12 の形（k = 1.4 だけ）。"""
    table, _, used = kxm_summary(races, drift, draws, seed, samples, ks=(MARGIN,), ms=ms)
    return table, used


def _parse_list(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in str(s).split(",") if x.strip())


def _drift_samples_path(args):
    """v19：--drift-at 10 なら10分前ごろ → 確定 のずれのサンプル、それ以外は今までどおり20分前ごろ。"""
    from . import raceday
    return raceday.drift10_samples_path() if getattr(args, "drift_at", "20") == "10" else raceday.drift_samples_path()


def _rebalance_inputs(args, ks):
    """rebalance・rebalance-decide 共通：重賞と平場サンプルの F の買い目（k ごと）と、ずれのデータ。"""
    from . import raceday, realodds
    clock = v8._Clock()
    samples = None
    if args.drift == "data":
        path = _drift_samples_path(args)
        if path.exists():
            samples = pd.read_csv(path, encoding="utf-8-sig", compression="gzip")
    ds = v8._load(args, clock)
    base = v8._oof(args, ds, "base")
    merged, _, _ = v8.tilt_tables(args, ds, base)
    folds = [f.name for f in v8._folds(args)][1:]
    disc_f = v8.fold_discounts(merged, "市場確率", base.table)
    graded = graded_rows(merged, folds, args.until)
    flat = merged.loc[~merged["重賞"] & merged["fold"].isin(set(folds))]
    path = v8.experiment.v8_dir() / "odds_targets.csv"
    targets = pd.read_csv(path, dtype={"レースID": str}, encoding="utf-8-sig") if path.exists() else pd.DataFrame()
    if targets.empty:
        return None, None, clock
    flat = flat.loc[flat["レースID"].astype(str).isin(set(targets.loc[targets["区分"] == "平場サンプル", "レースID"]))]
    clock.step(f"確定オッズを読み込み中（取り直した {targets['レースID'].nunique():,} レース）...")
    final_odds = realodds.load_final_odds(set(targets["レースID"]), base=args.data)
    graded = graded.loc[graded["レースID"].astype(str).isin(set(final_odds))]
    flat = flat.loc[flat["レースID"].astype(str).isin(set(final_odds))]
    clock.step(f"F の買い目を k {len(ks)} 通りで作り直し中（重賞 {graded['レースID'].nunique():,}・平場 {flat['レースID'].nunique():,} レース）...")
    fill, lower = bool(getattr(args, "fill", False)), None
    if fill:
        from . import fill as fill_mod
        lower = fill_mod.load_lower_table()
        clock.step("買い方は F'（15点で予算が余ったら入れ替え。v24 の決定）")
    races = f_plan_races(graded, ds.payout_df, disc_f, "重賞", final_odds, ks, fill, lower) + \
        f_plan_races(flat, ds.payout_df, disc_f, "平場", final_odds, ks, fill, lower)
    return races, samples, clock


def _cmd_rebalance(args) -> int:
    from . import raceday
    ks = tuple(sorted(set(_parse_list(args.k)) | {MARGIN}))
    if args.drift == "data" and not _drift_samples_path(args).exists():
        print(f"集めたずれのデータがありません（{_drift_samples_path(args)}）。先に `py -m src.raceday drift` を。今回は仮の分布で引きます")
    races, samples, clock = _rebalance_inputs(args, ks)
    if races is None:
        print("odds_targets.csv がありません（v8 odds-targets と fetch-odds --targets のあとに）")
        return 1
    stoch = args.drift != "none"
    source = args.drift_source if args.drift == "data" else "all"
    clock.step(f"付け替えを試算中（k {len(ks)} × m {len(REBALANCE_M)}＋付け替えなし × ずれ"
               f"{'なし・あり ' + str(args.draws) + '回' if stoch else 'なし'}）...")
    smp: list = []
    table, pivots, used = kxm_summary(races, args.drift, args.draws, args.seed, samples, ks=ks, drift_source=source,
                                      sampler_out=smp)
    clock.step("完了\n")
    print("※ 当日の運用（最初の金額の余裕 k・付け替えの目標 m）の確認。記述だけで、F の買い方・確率の案としては数えない")
    base_label = "k = 1.4・m = 1.00・" + ("ずれあり" if stoch else "ずれなし")
    if stoch:
        if args.drift == "data" and samples is not None:
            src = f"集めたデータ・{DRIFT_SOURCE_LABELS[source]}（--drift-source {source}。券種 × オッズの帯。足りない組は仮の分布）"
        else:
            src = "仮の分布（log r ~ 正規(0, 0.10)）"
        print(f"ずれあり の r（確定 ÷ 20分前）の出どころ: {src}。引いた数: {smp[0].used_text()}"
              f"。乱数の種 {args.seed}。同じ回では、同じ買い目に k・m によらず同じ r を引く")
        if args.drift == "data" and samples is not None:
            _print_cells(smp[0])
    print(f"今の形 = {base_label}。対応のある比較の差の区間は 95%（ずれありは各回の平均）")
    for kind, g in table.groupby("区分", sort=False):
        print(f"\n=== {kind}（{int(g['レース数'].iloc[0]):,} レース）：熱い当たりの割合（k を行・m を列。"
              f"{'ずれあり' if stoch else 'ずれなし'}。付け替えなしはずれに関係しない） ===")
        piv = pivots[kind].map(lambda v: f"{v:.2%}")
        with pd.option_context("display.width", 200):
            print(piv.to_string())
        print(f"\n--- {kind}：くわしい表 ---")
        v8._show(g.drop(columns=["区分"]), pct=("割合", "限", "差", "確率（"), money=("金額",))
    rule = table.loc[(table["区分"] == "重賞") & (table["k"] == MARGIN) & (table["付け替え"] == "m = 1.00")
                     & table["ずれ"].str.startswith("あり")]
    if not rule.empty:
        up = float(rule["その差の上限"].iloc[0])
        print(f"\n■ 決め方（v12。重賞・k = 1.4・m = 1.00・ずれあり と 付け替えなし の差の 95% 区間の上限）：{up:+.2%} → "
              + ("付け替えをやめる（F より明らかに悪い）" if up < 0 else "付け替えを続ける（F より明らかに悪くはない）"))
    if args.drift == "data" and samples is not None:
        flat = table.loc[(table["区分"] == "平場") & (table["付け替え"] != "付け替えなし")
                         & table["ずれ"].str.startswith("あり")]
        if not flat.empty and source != DECIDE_DRIFT_SOURCE:
            print(f"\n■ （参考）--drift-source {source}。rebalance-decide はずれを --drift-source {DECIDE_DRIFT_SOURCE} で引く（v18）")
        if not flat.empty:
            best = flat.sort_values("熱い当たりの割合", ascending=False).iloc[0]
            b14 = flat.loc[flat["k"] == MARGIN].sort_values("熱い当たりの割合", ascending=False).iloc[0]
            print(f"\n■ 平場・ずれあり（集めたデータ）で一番高い (k*, m*) = (k = {best['k']:.1f}, {best['付け替え']})"
                  f"、k = 1.4 の中で一番高い m₁.₄ = {b14['付け替え']}。決めるのは `py -m src.v9 rebalance-decide`（1回だけ）")
    else:
        print("\n■ 仮の分布での下見なので、ここでは何も決めない（12月中旬に `py -m src.v9 rebalance-decide` で、集めたデータで決める）")
    out = v9_dir() / "rebalance"
    out.mkdir(parents=True, exist_ok=True)
    name = args.drift if args.drift != "data" or source == "all" else f"data_{source}"   # all は今までと同じ名前
    table.to_csv(out / f"rebalance_{name}.csv", index=False, encoding="utf-8-sig")
    for kind, piv in pivots.items():
        piv.to_csv(out / f"rebalance_{name}_pivot_{kind}.csv", encoding="utf-8-sig")
    if stoch and smp:
        smp[0].cell_table().to_csv(out / f"rebalance_{name}_drift_draws.csv", index=False, encoding="utf-8-sig")
    print(f"\n  保存: {out / f'rebalance_{name}.csv'}（k × m の表は rebalance_{name}_pivot_*.csv）")
    return 0


def _print_cells(sampler: DriftSampler) -> None:
    t = sampler.cell_table()
    print("  券種 × 帯ごとに引いた数（帯は確定オッズの帯で代わりにしている）:")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print("    " + t.to_string(index=False).replace("\n", "\n    ") if not t.empty else "    （なし）")
    if sampler.source == "jusho-hit":
        sh = sampler.shift_table()
        print("  v26 当たった組のずらし幅（log r。平場で「当たった組 − 全部の組」の中央値の差。当たった組が 30 個未満のセルは券種、"
              "それも足りなければ全部まとめた差。重賞で測った差は参考で、決定には使わない）:")
        if sh.empty:
            print("    （当たりの記録が無いので、ずらしていない）")
        else:
            show = sh.copy()
            for c in show.columns:
                if "ずらし幅" in c or "差" in c:
                    show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
            with pd.option_context("display.width", 300, "display.max_rows", 200, "display.max_columns", 20):
                print("    " + show.to_string(index=False).replace("\n", "\n    "))


DECIDE_DRIFT_SOURCE = "jusho-hit"      # v18（11/18）で jusho、v26（12/9）で jusho-hit に。どちらも rebalance-decide・fill-decide を1回も回す前に決めた
DECIDE_RULE = ("試算するレースは平場、ずれ（r）は重賞のサンプルから（券種 × 帯の重賞が 30 個未満なら平場、平場も足りなければ仮の分布。v18）。"
               "実際に当たった組は、引いた log r を平場で測った「当たった組 − 全部の組」の中央値の差だけずらす（v26。12/9）。"
               "平場・ずれありで熱い当たりの割合が一番高い (k*, m*) と、k = 1.4 の中で一番高い m₁.₄ を選ぶ。"
               "k* = 1.4 なら k は変えず m = m*。k* < 1.4 なら重賞で (k*, m*) と (1.4, m₁.₄) を対応のある比較で1回だけ比べ、"
               "差の 95% 区間の下限が 0 を超えたら (k*, m*)、超えなければ (1.4, m₁.₄)")


def decide_k_m(table: pd.DataFrame) -> dict:
    """決め方（v13。結果を見る前に決めたもの）の 1・2：平場から候補を選ぶ。戻り値に重賞の比較が要るかを入れる。"""
    flat = table.loc[(table["区分"] == "平場") & (table["付け替え"] != "付け替えなし") & table["ずれ"].str.startswith("あり")]
    best = flat.sort_values(["熱い当たりの割合", "k"], ascending=[False, False]).iloc[0]
    b14 = flat.loc[flat["k"] == MARGIN].sort_values("熱い当たりの割合", ascending=False).iloc[0]
    m_of = lambda name: float(name.split("=")[1])  # noqa: E731
    return {"k*": float(best["k"]), "m*": m_of(best["付け替え"]), "m1.4": m_of(b14["付け替え"]),
            "重賞で確かめる": float(best["k"]) < MARGIN}


def _cmd_rebalance_decide(args) -> int:
    from . import raceday
    log_path = v9_dir() / "rebalance_decision.csv"
    prev = pd.read_csv(log_path, encoding="utf-8-sig") if log_path.exists() else pd.DataFrame()
    if not prev.empty and not args.rerun_reason:
        print("k・m の決定はすでに行われています（やり直さない）:")
        print(prev.to_string(index=False))
        return 1
    args.fill = decided_fill()                               # v24：F' に決めていたら、k・m も F' で試算する
    if args.fill is None:
        print("（F' にするかはまだ決めていない（`py -m src.v9 fill-decide`）。今の F で試算します）")
    args.fill = bool(args.fill)
    print("買い方: " + ("F'（15点で予算が余ったら入れ替え）" if args.fill else "F"))
    fb = raceday.decided_final_minutes()                     # v19：最終を10分前に決めていたら、10分前 → 確定 のずれで試算する
    args.drift_at = "10" if fb == 10 else "20"
    if fb is None:
        print("（最終の時刻はまだ決めていない（`py -m src.raceday decide-final`）。20分前ごろ → 確定 のずれで試算します）")
    if not _drift_samples_path(args).exists():
        print(f"集めたずれのデータがありません（{_drift_samples_path(args)}）。`py -m src.raceday drift` のあとに")
        return 1
    args.drift = "data"
    ks = tuple(sorted(set(REBALANCE_K) | {MARGIN}))
    races, samples, clock = _rebalance_inputs(args, ks)
    if races is None:
        print("odds_targets.csv がありません")
        return 1
    flat_races = [r for r in races if r["区分"] == "平場"]
    clock.step("平場で (k*, m*) を選び中 ...")
    smp: list = []
    flat_table, _, used = kxm_summary(flat_races, "data", args.draws, args.seed, samples, ks=ks,
                                      drift_source=DECIDE_DRIFT_SOURCE, sampler_out=smp)
    c = decide_k_m(flat_table)
    lines = [f"平場：(k*, m*) = ({c['k*']:.1f}, {c['m*']:.2f})、m₁.₄ = {c['m1.4']:.2f}"]
    row = {"実行日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "買い方": "F'" if args.fill else "F",
           "ずれの出どころ": DECIDE_DRIFT_SOURCE,
           "ずれの時刻": f"{args.drift_at}分前 → 確定",
           "k*": c["k*"], "m*": c["m*"], "m1.4": c["m1.4"], "やり直しの理由": args.rerun_reason or ""}
    sampler = None
    if not c["重賞で確かめる"]:
        row.update({"決めた k": MARGIN, "決めた m": c["m*"], "重賞の比較": "なし（k* = 1.4）"})
    else:
        clock.step("重賞で (k*, m*) と (1.4, m₁.₄) を1回だけ比べ中 ...")
        graded = [r for r in races if r["区分"] == "重賞"]
        sampler = DriftSampler("data", samples, seed=args.seed, source=DECIDE_DRIFT_SOURCE)
        diffs = []
        for j in range(args.draws):
            a = np.array([simulate_bets(r["プラン"][c["k*"]]["買い目"], c["m*"], sampler, key=(r["レースID"], j))["熱い"] for r in graded])
            b = np.array([simulate_bets(r["プラン"][MARGIN]["買い目"], c["m1.4"], sampler, key=(r["レースID"], j))["熱い"] for r in graded])
            diffs.append(tri.paired_proportion_test(a, b))
        d = {k: float(np.mean([t[k] for t in diffs])) for k in ("差", "差下限", "差上限", "xだけ", "yだけ")}
        adopt = d["差下限"] > 0
        lines.append(f"重賞（{len(graded):,} レース）：(k*, m*) − (1.4, m₁.₄) = {d['差']:+.2%}  95% 区間 [{d['差下限']:+.2%}, {d['差上限']:+.2%}]"
                     f"（{args.draws}回の平均）")
        row.update({"決めた k": c["k*"] if adopt else MARGIN, "決めた m": c["m*"] if adopt else c["m1.4"],
                    "重賞の比較": f"差 {d['差']:+.4f} [{d['差下限']:+.4f}, {d['差上限']:+.4f}]"})
    # v18：出力の最初に、使ったずれの出どころと、重賞・平場・仮の分布から何個引いたか
    print(f"ずれの出どころ: --drift-source {DECIDE_DRIFT_SOURCE}（{DRIFT_SOURCE_LABELS[DECIDE_DRIFT_SOURCE]}）・"
          f"{args.drift_at}分前ごろ → 確定 のずれ")
    print(f"  平場で選ぶ段で引いた数: {smp[0].used_text()}")
    if sampler is not None:
        print(f"  重賞で確かめる段で引いた数: {sampler.used_text()}")
    _print_cells(smp[0])
    for k in DRIFT_USED_KEYS[DECIDE_DRIFT_SOURCE]:
        row[f"引いた数（{k}）"] = smp[0].used[k] + (sampler.used[k] if sampler is not None else 0)
    print(f"ルール（結果を見る前に決めたもの）：{DECIDE_RULE}")
    for x in lines:
        print(x)
    print(f"\n■ 決定：k = {row['決めた k']:.1f}・m = {row['決めた m']:.2f}。"
          f"`py -m src.raceday freeze --k {row['決めた k']} --m {row['決めた m']}` で当日の仕組みに入れる")
    pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"  記録: {log_path}")
    return 0


# ---------------------------------------------------------------------------
# v24 案 F'：15点の上限で予算が余ったときだけ入れ替える（試算と、12/15 に1回だけの決定）
# ---------------------------------------------------------------------------
DIFF = "差（F' − F）"
FP_REST = "余り（F'）"
FILL_RULE = ("F' にするのは次の3つを全部満たすときだけ（結果を見る前に決めたもの。v24・12/6）："
             "1. 平場（検証の全レース）で F' − F の熱い当たりの割合の差が正で、95% 区間の下限が 0 より上。"
             "2. 重賞で1回だけ見て、F' − F の差が負でない（点推定で 0 以上）。"
             "3. 平場のずれを入れた比べ方（--drift data --drift-source jusho と同じ入れ方）でも、F' − F の差が負でない（点推定で 0 以上）。"
             "満たさなければ F のまま。やり直さない")


def fill_decision_path():
    return v9_dir() / "fill_decision.csv"


def decided_fill() -> bool | None:
    """fill-decide の決定（F' なら True、F なら False、まだなら None）。"""
    p = fill_decision_path()
    if not p.exists():
        return None
    t = pd.read_csv(p, encoding="utf-8-sig")
    return bool(t["F' にする"].iloc[-1]) if not t.empty else None


def _rows_of(plan, posts, index, T, wins) -> list[dict]:
    rows = []
    for x in plan.bets:
        ix = [index[h] for h in x.combo]
        fin = None
        if T is not None:
            v = T[x.kind][tuple(ix)] if x.kind in ("3連単", "3連複") else T[x.kind][ix[0], ix[1]]
            fin = float(v) / 100 if np.isfinite(v) and v > 0 else None
        key = tuple(sorted(x.combo)) if x.kind in ("3連複", "馬連") else tuple(x.combo)
        rows.append({"券種": x.kind, "組": key, "金額": int(x.stake), "確定オッズ": fin,
                     "実際の払戻": wins.get(x.kind, {}).get(key, 0.0)})
    return rows


def fill_races(t: pd.DataFrame, payout: pd.DataFrame, disc_f: dict, kind: str, final_odds: dict, lower: dict,
               label: str = "", every: int = 2000) -> list[dict]:
    """レースごとに F と F' の買い目（確定オッズがあれば買い目ごとに）・予測・余り。途中経過を出す。"""
    import time as _time
    from . import fill, realodds
    t, starts = market.race_slices(t)
    pay = payout.set_index("レースID")
    out = []
    n_race = len(starts) - 1
    t0 = _time.perf_counter()
    for i, (a, b) in enumerate(zip(starts[:-1], starts[1:])):
        if every and i and i % every == 0:
            el = _time.perf_counter() - t0
            print(f"    [{label}] {i:,} / {n_race:,} レース（経過 {el / 60:.1f}分・残り約 {el / i * (n_race - i) / 60:.0f}分）", flush=True)
        r = t.iloc[a:b]
        rid, fold = r["レースID"].iloc[0], r["fold"].iloc[0]
        q = r["市場確率"].to_numpy(dtype="float64")
        pf = r["tilt3b"].to_numpy(dtype="float64")
        posts = pd.to_numeric(r["馬番"], errors="coerce").to_numpy()
        if rid not in pay.index or b - a < 4 or fold not in disc_f or not (np.isfinite(q).all() and (q > 0).all()
                                                                            and np.isfinite(pf).all() and np.isfinite(posts).all()):
            continue
        wins = bets.winning_combos(pay.loc[rid])
        if not wins["3連単"]:
            continue
        posts = posts.astype(int)
        g, d, _ = disc_f[fold]
        Q = market.combo_probabilities(market.trifecta_tensor(q, g, d))
        P = market.trifecta_tensor(pf, g, d)
        plan_f = bets.mixed(P, Q, pf, posts, margin=MARGIN, max_points=MAX_POINTS)
        if not plan_f.bets:
            continue
        plan_x = fill.mixed_fill(P, Q, pf, posts, margin=MARGIN, max_points=MAX_POINTS, lower=lower, base=plan_f)
        T = realodds.payout_tables(final_odds[str(rid)], posts) if str(rid) in final_odds else None
        index = {int(x): j for j, x in enumerate(posts)}
        rf, rx = _rows_of(plan_f, posts, index, T, wins), _rows_of(plan_x, posts, index, T, wins)
        f = plan_x.fill
        out.append({"区分": kind, "レースID": str(rid), "fold": fold, "確定オッズあり": T is not None,
                    "上限で余り": bool(f["上限で余り"]), "余り（F）": int(f["余り（F）"]), "入れ替え": bool(f["入れ替え"]),
                    "余り（F'）": int(bets.BUDGET - plan_x.invest),
                    "F": {"買い目": rf, "予測": plan_f.predicted, "点数": len(rf), "投資": plan_f.invest},
                    "F'": {"買い目": rx, "予測": plan_x.predicted, "点数": len(rx), "投資": plan_x.invest},
                    "入れた": [f"{x.kind} {_ctext(x.kind, x.combo)} {x.stake:,}円（r の下側 {f['r の下側'].get((x.kind, x.combo), 1):.3f}）"
                             for x in f.get("入れた", [])],
                    "外した": [f"{x.kind} {_ctext(x.kind, x.combo)} {x.stake:,}円" for x in f.get("外した", [])]})
    return out


def _ctext(kind, combo) -> str:
    from . import raceday
    return raceday._combo_text(kind, combo)


def _pay(rows) -> float:
    return sum(r["金額"] * r["実際の払戻"] / 100 for r in rows)


def fill_summary(races: list[dict]) -> pd.DataFrame:
    """確定オッズでの比べ方（2）：区分ごと。"""
    rows = []
    for kind in dict.fromkeys(r["区分"] for r in races):
        rs = [r for r in races if r["区分"] == kind]
        n = len(rs)
        hf = np.array([_pay(r["F"]["買い目"]) >= TARGET for r in rs])
        hx = np.array([_pay(r["F'"]["買い目"]) >= TARGET for r in rs])
        hitf = np.array([_pay(r["F"]["買い目"]) > 0 for r in rs])
        hitx = np.array([_pay(r["F'"]["買い目"]) > 0 for r in rs])
        cap = [r for r in rs if r["上限で余り"]]
        tst = tri.paired_proportion_test(hx, hf)
        lo, hi = tri.wilson_interval(int(hx.sum()), n)
        rows.append({"区分": kind, "レース数": n, "上限で余りが出たレースの割合": len(cap) / n if n else np.nan,
                     "余りの平均（そのレース）": float(np.mean([r["余り（F）"] for r in cap])) if cap else np.nan,
                     "入れ替えたレースの割合": float(np.mean([r["入れ替え"] for r in rs])) if n else np.nan,
                     "予測の達成確率 F（そのレース）": float(np.mean([r["F"]["予測"] for r in cap])) if cap else np.nan,
                     "予測の達成確率 F'（そのレース）": float(np.mean([r["F'"]["予測"] for r in cap])) if cap else np.nan,
                     "熱い当たりの割合 F": hf.mean(), "熱い当たりの割合 F'": hx.mean(), "F' の下限": lo, "F' の上限": hi,
                     "差（F' − F）": tst["差"], "差の下限": tst["差下限"], "差の上限": tst["差上限"], "p値": tst["p値"],
                     "F' だけ熱い": tst["xだけ"], "F だけ熱い": tst["yだけ"],
                     "的中のうち届かず F": float((hitf & ~hf).sum() / max(hitf.sum(), 1)),
                     "的中のうち届かず F'": float((hitx & ~hx).sum() / max(hitx.sum(), 1))})
    return pd.DataFrame(rows)


def fill_drift(races: list[dict], samples: pd.DataFrame | None, draws: int, seed: int) -> tuple:
    """ずれを入れた比べ方（2b）：20分前のオッズ = 確定オッズ ÷ r（重賞 → 平場 → 仮の分布）で付け替え（m = 1.00）、実際の払戻で判定。

    同じ回では、F と F' の同じ組に同じ r を引く。戻り値：(区分ごとの表, 券種 × 帯ごとの「確定でも届いた」割合, 引いた数)。
    """
    from . import fill, raceday
    sampler = DriftSampler("data", samples, seed=seed, source=DECIDE_DRIFT_SOURCE)
    use = [r for r in races if r["確定オッズあり"]]
    out, reach = [], []
    for kind in dict.fromkeys(r["区分"] for r in use):
        rs = [r for r in use if r["区分"] == kind]
        per = []
        for j in range(draws):
            res = {}
            for name in ("F", "F'"):
                hot, hit = [], []
                for r in rs:
                    rows = []
                    for b in r[name]["買い目"]:
                        pre = None
                        if b["確定オッズ"]:
                            pre = b["確定オッズ"] / sampler.draw(b["券種"], b["確定オッズ"], ((r["レースID"], j), b["券種"], b["組"]),
                                                                 hit=bool(b["実際の払戻"]))
                        rows.append({"金額": b["金額"], "本物のオッズ": pre, "b": b})
                    raceday.rebalance(rows, target=TARGET)
                    p_ = sum(x["金額"] * x["b"]["実際の払戻"] / 100 for x in rows)
                    hot.append(p_ >= TARGET)
                    hit.append(p_ > 0)
                    for x in rows:
                        if x["b"]["確定オッズ"] and x["本物のオッズ"]:
                            reach.append({"区分": kind, "買い方": name, "券種": x["b"]["券種"], "帯": fill.band_of(x["本物のオッズ"]),
                                          "確定でも届いた": x["金額"] * x["b"]["確定オッズ"] >= TARGET - 1e-6})
                res[name] = (np.array(hot), np.array(hit))
            hx, hf = res["F'"][0], res["F"][0]
            tst = tri.paired_proportion_test(hx, hf)
            per.append({"F": hf.mean(), "F'": hx.mean(), "差": tst["差"], "差下限": tst["差下限"], "差上限": tst["差上限"],
                        "missF": float((res["F"][1] & ~hf).sum() / max(res["F"][1].sum(), 1)),
                        "missX": float((res["F'"][1] & ~hx).sum() / max(res["F'"][1].sum(), 1))})
        a = {k: float(np.mean([p_[k] for p_ in per])) for k in per[0]}
        out.append({"区分": kind, "レース数": len(rs), "熱い当たりの割合 F": a["F"], "熱い当たりの割合 F'": a["F'"],
                    "差（F' − F）": a["差"], "差の下限": a["差下限"], "差の上限": a["差上限"],
                    "的中のうち届かず F": a["missF"], "的中のうち届かず F'": a["missX"], "回": draws})
    rt = pd.DataFrame(reach)
    if not rt.empty:
        order = {k: i for i, k in enumerate(["馬連", "馬単", "3連複", "3連単"])}
        band = {b_: i for i, b_ in enumerate(__import__("src.realodds", fromlist=["x"]).ODDS_BIN_LABELS)}
        rt = rt.groupby(["区分", "買い方", "券種", "帯"], as_index=False).agg(買い目の数=("確定でも届いた", "size"),
                                                                     確定でも届いた割合=("確定でも届いた", "mean"))
        rt = rt.sort_values(["区分", "買い方", "券種", "帯"], key=lambda c: c.map(order) if c.name == "券種"
                            else c.map(band) if c.name == "帯" else c).reset_index(drop=True)
    return pd.DataFrame(out), rt, dict(sampler.used), sampler


def _fill_inputs(args, graded_too: bool):
    from . import fill, realodds
    clock = v8._Clock()
    path = _drift_samples_path(args)
    samples = pd.read_csv(path, encoding="utf-8-sig", compression="gzip") if path.exists() else None
    lower = fill.lower_table(samples)
    ds = v8._load(args, clock)
    base = v8._oof(args, ds, "base")
    merged, _, _ = v8.tilt_tables(args, ds, base)
    folds = [f.name for f in v8._folds(args)][1:]
    disc_f = v8.fold_discounts(merged, "市場確率", base.table)
    flat = merged.loc[~merged["重賞"] & merged["fold"].isin(set(folds))]
    if args.sample:
        ids = flat["レースID"].drop_duplicates().sample(n=min(args.sample, flat["レースID"].nunique()), random_state=args.seed)
        flat = flat.loc[flat["レースID"].isin(set(ids))]
    tpath = v8.experiment.v8_dir() / "odds_targets.csv"
    targets = pd.read_csv(tpath, dtype={"レースID": str}, encoding="utf-8-sig") if tpath.exists() else pd.DataFrame()
    clock.step("確定オッズを読み込み中（取り直したレースだけ。ずれを入れた比べ方に使う）...")
    final_odds = realodds.load_final_odds(set(targets["レースID"]), base=args.data) if not targets.empty else {}
    clock.step(f"平場 {flat['レースID'].nunique():,} レースで F と F' を計算中（途中経過を出す）...")
    races = fill_races(flat, ds.payout_df, disc_f, "平場", final_odds, lower, "平場")
    if graded_too:
        graded = graded_rows(merged, folds, args.until)
        clock.step(f"重賞 {graded['レースID'].nunique():,} レースで F と F' を計算中 ...")
        races += fill_races(graded, ds.payout_df, disc_f, "重賞", final_odds, lower, "重賞")
    clock.step("完了\n")
    return races, samples, lower, clock


def _print_lower(lower: dict) -> None:
    t = pd.DataFrame([{"券種": k, "帯": b, "r の下側（20% 点）": v[0], "出どころ": v[1], "サンプル数": v[2]}
                      for (k, b), v in lower.items()])
    print("入れ替えで入れる組の金額に使う r の下側（20% 点。重賞 → 平場 → 仮の分布 log r ~ 正規(0, 0.10) の 20% 点 = 0.919）:")
    with pd.option_context("display.width", 200, "display.max_rows", 50):
        print(t.to_string(index=False))


def _fill_report(races, samples, lower, args, out_dir, show_graded: bool) -> dict:
    summ = fill_summary(races)
    _print_lower(lower)
    print("\n=== 2. 確定オッズでの比べ方（F と F'。同じレースで。差の区間は 95%） ===")
    v8._show(summ, pct=("割合", "下限", "上限", "差", "予測", "届かず"), money=("余り",))
    print("\n--- 入れ替わった買い目の例 ---")
    ex = [r for r in races if r["入れ替え"] and (show_graded or r["区分"] == "平場")][:5]
    for r in ex:
        fx = r["F'"]
        print(f"  {r['区分']} {r['レースID']}：F 余り {r['余り（F）']:,}円・予測 {r['F']['予測']:.1%} → F' 余り "
              f"{r[FP_REST]:,}円・予測 {fx['予測']:.1%}")
        print(f"     外した: {' / '.join(r['外した'])}")
        print(f"     入れた: {' / '.join(r['入れた'])}")
    from . import fill as fill_mod
    ref = fill_mod.hit_lower_reference(samples)
    print("\n（参考・来年の見直し用。決定にも当日の金額にも使わない）実際に当たった組の r の 20% 点（区分 × 券種 × 帯）:")
    if ref.empty:
        print("    （当たりの記録が無い。`py -m src.raceday drift` を流し直すと出る）")
    else:
        with pd.option_context("display.width", 200, "display.max_rows", 100):
            print("    " + ref.to_string(index=False).replace("\n", "\n    "))
    dr, reach, used, smp = fill_drift([r for r in races if show_graded or r["区分"] == "平場"], samples, args.draws, args.seed)
    print(f"\n=== 2b. ずれを入れた比べ方（--drift data --drift-source {DECIDE_DRIFT_SOURCE} と同じ入れ方・付け替え m = 1.00・"
          f"{args.draws}回の平均。確定オッズを取り直したレースだけ） ===")
    print(f"    ずれの入れ方: {DRIFT_SOURCE_LABELS[DECIDE_DRIFT_SOURCE]}")
    print("    引いた数: " + " / ".join(f"{k} {v:,}" for k, v in used.items()))
    if smp.source == "jusho-hit":
        _print_cells(smp)
    v8._show(dr, pct=("割合", "差", "下限", "上限", "届かず"))
    print("\n--- 券種 × 帯（20分前のオッズ）ごとの、確定でも5万円に届いた買い目の割合 ---")
    if not reach.empty:
        piv = reach.pivot_table(index=["区分", "券種", "帯"], columns="買い方", values="確定でも届いた割合")
        with pd.option_context("display.width", 200, "display.max_rows", 100):
            print(piv.map(lambda v: "" if pd.isna(v) else f"{v:.1%}").to_string())
    out_dir.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out_dir / "fill_summary.csv", index=False, encoding="utf-8-sig")
    dr.to_csv(out_dir / "fill_drift.csv", index=False, encoding="utf-8-sig")
    reach.to_csv(out_dir / "fill_reach.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("F", "F'")} | {"予測 F": r["F"]["予測"], "予測 F'": r["F'"]["予測"],
                   "払戻 F": _pay(r["F"]["買い目"]), "払戻 F'": _pay(r["F'"]["買い目"])} for r in races]) \
        .to_csv(out_dir / "fill_races.csv", index=False, encoding="utf-8-sig")
    print(f"\n保存: {out_dir}（fill_summary・fill_drift・fill_reach・fill_races）")
    return {"summary": summ, "drift": dr}


def _cmd_fill_check(args) -> int:
    print("※ 記述だけ（平場だけ。重賞は出さない。判断は fill-decide で1回だけ）。当日の自動実行・既定（F）は変えない")
    races, samples, lower, _ = _fill_inputs(args, graded_too=False)
    if not races:
        print("比べられるレースがありません")
        return 1
    _fill_report(races, samples, lower, args, v9_dir() / "fill" / "check", show_graded=False)
    return 0


def _cmd_fill_decide(args) -> int:
    prev = pd.read_csv(fill_decision_path(), encoding="utf-8-sig") if fill_decision_path().exists() else pd.DataFrame()
    if not prev.empty and not args.rerun_reason:
        print("F' の決定はすでに行われています（やり直さない）:")
        print(prev.to_string(index=False))
        return 1
    print(f"ルール：{FILL_RULE}")
    races, samples, lower, _ = _fill_inputs(args, graded_too=True)
    res = _fill_report(races, samples, lower, args, v9_dir() / "fill" / "decide", show_graded=True)
    s, d = res["summary"].set_index("区分"), res["drift"].set_index("区分")
    c1 = "平場" in s.index and s.loc["平場", "差（F' − F）"] > 0 and s.loc["平場", "差の下限"] > 0
    c2 = "重賞" in s.index and s.loc["重賞", "差（F' − F）"] >= 0
    c3 = "平場" in d.index and d.loc["平場", "差（F' − F）"] >= 0
    adopt = bool(c1 and c2 and c3)

    def val(t, k, c):
        return float(t.loc[k, c]) if k in t.index else float("nan")
    print("\n■ 判定")
    print(f"  1. 平場：差 {val(s, '平場', DIFF):+.2%}・95% 区間の下限 {val(s, '平場', '差の下限'):+.2%} → {'満たす' if c1 else '満たさない'}")
    print(f"  2. 重賞：差 {val(s, '重賞', DIFF):+.2%} → {'満たす' if c2 else '満たさない'}")
    print(f"  3. 平場・ずれあり：差 {val(d, '平場', DIFF):+.2%} → {'満たす' if c3 else '満たさない'}")
    print("\n■ 決定：有馬記念は " + ("F'（15点で予算が余ったら入れ替え）" if adopt else "F のまま") + "。"
          + ("このあとの `py -m src.v9 rebalance-decide` は F' で試算する。固定は `py -m src.raceday freeze … --fill on`" if adopt
             else "固定は今までどおり（--fill は付けない）"))
    row = {"実行日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "平場の差": val(s, "平場", "差（F' − F）"), "平場の下限": val(s, "平場", "差の下限"),
           "重賞の差": val(s, "重賞", "差（F' − F）"), "平場ずれありの差": val(d, "平場", "差（F' − F）"),
           "F' にする": adopt, "やり直しの理由": args.rerun_reason or ""}
    pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(fill_decision_path(), index=False, encoding="utf-8-sig")
    print(f"  記録: {fill_decision_path()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="py -m src.v9")
    parser.add_argument("--data", default=None, help="JV-Data CSV の場所（既定: data/jvlink）")
    parser.add_argument("--folds", type=int, default=None, help="先頭から何 fold だけ（動作確認用）")
    parser.add_argument("--refresh", action="store_true", help="保存済みの fold の予測を使わず作り直す")
    parser.add_argument("--rounds", type=int, default=predict.DEFAULT_ROUNDS, help="ラウンド数（既定 454）")
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("confirm", help="重賞で1回だけの確認のテスト（F・F2・B）")
    q.add_argument("--until", default=UNTIL, help=f"対象の最後の日（既定 {UNTIL}）")
    q.add_argument("--rerun-reason", default=None, help="やり直すときだけ：直した実装のバグの説明")
    q.set_defaults(func=_cmd_confirm)
    q = sub.add_parser("curse", help="v11 点数の少ない買い目の「勝者の呪い」の確認（記述だけ。重賞の F と平場の F）")
    q.add_argument("--until", default=UNTIL, help=f"重賞の対象の最後の日（既定 {UNTIL}。v9 と同じ）")
    q.add_argument("--flat-all", action="store_true", help="平場の全レース（既定は取り直したオッズのある平場サンプル 5,000）")
    q.set_defaults(func=_cmd_curse)
    q = sub.add_parser("rebalance", help="v12 付け替えの効果の試算（curse と同じレース・F の買い目。記述だけ）")
    q.add_argument("--until", default=UNTIL, help=f"重賞の対象の最後の日（既定 {UNTIL}）")
    q.add_argument("--drift", default="assumed", choices=["assumed", "data", "none"],
                   help="ずれあり の r：assumed=仮の分布（既定）/ data=raceday drift で集めたデータ / none=ずれなしだけ")
    q.add_argument("--drift-source", default="all", choices=list(DRIFT_SOURCES),
                   help="--drift data のときの r の出どころ：all=全部のサンプル（既定・今までの動き）/ "
                        "jusho=重賞のサンプル（券種 × 帯の重賞が 30 個未満なら平場、平場も足りなければ仮の分布）/ "
                        "jusho-hit=jusho ＋ 当たった組は平場で測った下がり方だけずらす（v26。rebalance-decide・fill-decide はこれ）")
    q.add_argument("--drift-at", default="20", choices=["20", "10"],
                   help="v19：--drift data のときのずれの時刻（20=20分前ごろ → 確定・既定 / 10=10分前ごろ → 確定）")
    q.add_argument("--draws", type=int, default=10, help="ずれありで r を引く回数（平均を出す。既定 10）")
    q.add_argument("--seed", type=int, default=0, help="乱数の種（既定 0）")
    q.add_argument("--k", default="1.4", help="最初の金額の余裕 k（カンマ区切り。例 1.0,1.1,1.2,1.3,1.4。1.4 は必ず入る）")
    q.set_defaults(func=_cmd_rebalance)
    for name, func, hlp in [("fill-check", _cmd_fill_check, "v24 F' と F の試算（平場だけ。記述だけ）"),
                            ("fill-decide", _cmd_fill_decide, "v24 12/15 に1回だけ：F' にするかを決める（平場・重賞・平場のずれあり）")]:
        q = sub.add_parser(name, help=hlp)
        q.add_argument("--until", default=UNTIL)
        q.add_argument("--sample", type=int, default=0, help="平場から何レース（0 で検証の全レース。既定 0）")
        q.add_argument("--draws", type=int, default=5, help="ずれを入れた比べ方で r を引く回数（既定 5）")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--drift-at", default="20", choices=["20", "10"], help=argparse.SUPPRESS)
        if name == "fill-decide":
            q.add_argument("--rerun-reason", default=None, help="やり直すときだけ：直した実装のバグの説明")
        q.set_defaults(func=func)
    q = sub.add_parser("rebalance-decide", help="v13 12月中旬に1回だけ：集めたずれのデータで k・m を決める（平場で選び、必要なら重賞で確かめる）")
    q.add_argument("--until", default=UNTIL)
    q.add_argument("--draws", type=int, default=10)
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--rerun-reason", default=None, help="やり直すときだけ：直した実装のバグの説明")
    q.set_defaults(func=_cmd_rebalance_decide)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
