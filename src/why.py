"""v22：「なぜこの組を選ばなかったか」を見る（記述だけ。F の選び方・当日の自動実行・既定は変えない）。

- why：その時刻（最終・仮）に実際に使った入力だけで買い目を作り直し、保存した買い目と一致するかを最初に出す。
  そのうえで、馬ごとの q・pf・当日の傾向の値、貪欲法で選ばれた順の組と効率、指定した組が選ばれなかった理由
- prov-final：本番の重賞すべてで、仮（60分前）の買い目と最終の買い目を、実際の払戻で並べる（記述だけ。判断には使わない）

貪欲法の中身（bets.mixed）：
- 候補は p（市場＋当日の傾向）の上位10頭（TOP_H）で作れる組（3連単・3連複・馬単・馬連）
- 金額は、市場の確率 Q からの推定配当（100 × 払戻率 ÷ Q）で「推定配当 × 金額 ≥ 5万円 × k」になる最小の 100円単位
- 「新しく押さえる確率 ÷ 金額」が一番大きい組から選ぶ。新しく押さえる確率は、上位10頭の着順の並び（1・2・3着が全部上位10頭）のうち、
  まだ押さえていない並びの P の合計。止まるのは 15点・予算（残りで買える組が無い）・候補が尽きた、のどれか
- なので効率はほぼ「P ÷ Q × 払戻率」に比例する（券種で払戻率が違う：3連単 72.5%・3連複と馬単 75%・馬連 77.5%）。
  100円単位の切り上げ、すでに押さえた並びとの重なり、上位10頭の外の馬が3着に来る並びは数えないこと、で少し変わる
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from . import bets, market, raceday, realodds

KIND_ORDER = list(bets.KINDS)
ODDS_WINDOW_SEC = 120          # v22b：保存した取得時刻から、この秒数までに取った版（同じ回の実行の版）


def _parse_combo(spec: str) -> tuple[str, tuple]:
    """"3連複:1-2-14" / "3連単:1→2→14" / "馬単:3-8" → (券種, 馬番の組。3連複・馬連は小さい順)。"""
    kind, combo = str(spec).split(":", 1)
    kind = kind.strip()
    if kind not in KIND_ORDER:
        raise SystemExit(f"券種は {KIND_ORDER} のどれか: {spec}")
    horses = tuple(int(x) for x in combo.replace("→", "-").replace(">", "-").split("-") if x.strip())
    if len(horses) != (3 if kind in ("3連単", "3連複") else 2):
        raise SystemExit(f"組の頭数が券種と合いません: {spec}")
    return kind, tuple(sorted(horses)) if kind in ("3連複", "馬連") else horses


def _combo_text(kind: str, horses) -> str:
    return raceday._combo_text(kind, horses)


def trace_mixed(P, Q, p, posts, margin: float, max_points: int, budget: int = bets.BUDGET,
                target: float = bets.TARGET, h: int = bets.TOP_H) -> dict:
    """bets.mixed と同じ計算を、途中を記録しながら行う（選ぶ結果は bets.mixed と同じ。テストで確かめている）。"""
    n = len(p)
    h = min(h, n)
    order = np.argsort(-p, kind="mergesort")[:h]
    outcomes, cands, M = bets.coverage_structure(h)
    po = bets._subtensor(P, order, outcomes)
    kind_code, _ = bets.candidate_index(h)
    q_c = bets._candidate_probs(Q, order, h)
    rate = np.array([market.PAYOUT_RATE[k] for k in bets.KINDS])[kind_code]
    with np.errstate(divide="ignore", invalid="ignore"):
        est = np.where(q_c > 0, 100.0 * rate / q_c, np.nan)
        stake = np.ceil(target * margin / est) * 100
    usable = np.isfinite(stake) & (stake <= budget)
    uncovered = np.ones(len(outcomes))
    gains = M @ po
    gain0 = gains.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio0 = np.where(usable & (gains > 1e-15), gains / stake, np.nan)
    steps, chosen, spent, stop = [], [], 0, ""
    while True:
        if len(chosen) >= max_points:
            stop = f"{max_points}点に達した"
            break
        ok = usable & (stake <= budget - spent) & (gains > 1e-15)
        if not ok.any():
            left = usable & (gains > 1e-15)
            stop = (f"予算（残り {budget - spent:,}円で買える組が無い）" if left.any() else "候補が尽きた")
            break
        ratio = np.where(ok, gains / stake, -1)
        best = int(np.argmax(ratio))
        steps.append({"候補": best, "その時点の新しく押さえる確率": float(gains[best]), "金額": int(stake[best]),
                      "効率（新しく押さえる確率÷金額）": float(ratio[best]), "それまでの金額": spent})
        chosen.append(best)
        spent += int(stake[best])
        newly = np.flatnonzero((M[best] > 0) & (uncovered > 0))
        if len(newly):
            gains -= M[:, newly] @ po[newly]
            uncovered[newly] = 0
        usable[best] = False
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_end = np.where(np.isfinite(stake) & (gains > 1e-15), gains / stake, 0.0)
    return {"order": order, "cands": cands, "stake": stake, "est": est, "q_c": q_c, "gain0": gain0, "ratio0": ratio0,
            "gain_end": gains, "ratio_end": ratio_end, "steps": steps, "chosen": chosen, "spent": spent, "stop": stop,
            "h": h, "budget": budget}


def _full_prob(P: np.ndarray, kind: str, ix: list[int]) -> float:
    """その組が当たる確率（全頭の並びで）。"""
    if kind == "3連単":
        return float(P[ix[0], ix[1], ix[2]])
    if kind == "3連複":
        import itertools
        return float(sum(P[a, b, c] for a, b, c in itertools.permutations(ix)))
    if kind == "馬単":
        return float(P[ix[0], ix[1], :].sum())
    return float(P[ix[0], ix[1], :].sum() + P[ix[1], ix[0], :].sum())


def _q_of(Q: dict, kind: str, ix: list[int]) -> float:
    return float(Q[kind][tuple(ix)] if kind in ("3連単", "3連複") else Q[kind][ix[0], ix[1]])


# ---------------------------------------------------------------------------
# その時刻の入力で作り直す
# ---------------------------------------------------------------------------
def rebuild(date: str, rid: str, at: str, data_dir=None) -> dict:
    """保存した買い目（final / provisional）を、その時刻に使った入力だけで作り直す。"""
    ddir = raceday.day_dir(date)
    prep = raceday.read_json(ddir / "prep.json")
    if prep is None:
        raise SystemExit(f"{date} の prep.json がありません")
    name = {"final": "final.json", "provisional": "provisional.json"}[at]
    saved = raceday.read_json(ddir / rid / name)
    if saved is None:
        raise SystemExit(f"{rid} の {name} がありません")
    made = datetime.strptime(saved["作成時刻"], "%Y-%m-%d %H:%M:%S")
    notes = []
    targets = pd.DataFrame(prep["対象"])
    targets["レースID"] = targets["レースID"].astype(str)
    race = targets.loc[targets["レースID"] == rid].copy()
    # オッズ：v22b：保存した買い目に記録してある取得時刻の版をそのまま使う（その回の実行で、作成時刻の数秒あとに取った版）。
    # 券種ごとの版の取得時刻が数秒ずれることがあるので、取得時刻から OODS_WINDOW_SEC 秒までを見る（次の回は 10 分後なので入らない）。
    # 記録が無い古い買い目だけ、作成時刻までに取った版を探す（v22 の探し方）
    odir = realodds.odds.odds_dir(data_dir) / "rt" / date
    got_at = str(saved.get("オッズの取得時刻") or "")
    try:
        until = (datetime.strptime(got_at[:19], "%Y-%m-%d %H:%M:%S") + timedelta(seconds=ODDS_WINDOW_SEC)).strftime("%Y-%m-%d %H:%M:%S")
        how = f"保存した買い目の取得時刻 {got_at[11:19]} の版"
    except ValueError:
        until, how = saved["作成時刻"], f"作成時刻 {saved['作成時刻'][11:19]} までに取った版（取得時刻の記録が無い）"
    snap = realodds.load_race_odds(odir, rid, before=until) if odir.exists() else None
    if snap is None:
        raise SystemExit(f"{until} までに取った速報オッズが {odir} にありません")
    if "0B31" in str(saved.get("オッズの出どころ", "")):
        for k in realodds.KIND_TYPES:
            snap.pop(k, None)
    if got_at and str(snap.get("取得時刻", "")) != got_at:
        notes.append(f"オッズの取得時刻が違う（保存 {got_at} ／ 作り直し {snap.get('取得時刻')}）")
    if saved.get("オッズの発表") and str(snap.get("発表", "")) != str(saved.get("オッズの発表")):
        notes.append(f"オッズの発表時刻が違う（保存 {saved.get('オッズの発表')} ／ 作り直し {snap.get('発表')}）")
    # 当日の結果：v22b：記録があれば、その回で使ったレース（使ったレース）だけ。記録が無ければ、その時刻までに届いていたレース
    # （result_times.csv の「初めて取れた時刻」）。どちらも版はその日の最後のもの
    day, ok = None, bool(saved.get("当日の結果を使えた", True))
    rt = ddir / "rt_results"
    used_how = ""
    if ok and (rt / "RA.csv").exists() and (rt / "SE.csv").exists():
        day = raceday.day_results_from_raw(raceday.load_rt_results(rt), date)
        if "使ったレース" in saved and not day.empty:
            nums = {int(str(x).rstrip("R")) for x in saved["使ったレース"]}
            jyo = str(race["競馬場コード"].iloc[0]) if "競馬場コード" in race.columns else str(rid)[4:6]
            rid_s = day["レースID"].astype(str)
            keep = rid_s.str[4:6].eq(str(rid)[4:6]) & rid_s.str[-2:].astype(int).isin(nums)
            if "競馬場コード" in day.columns:
                keep = day["競馬場コード"].astype(str).eq(jyo) & rid_s.str[-2:].astype(int).isin(nums)
            day = day.loc[keep.to_numpy()]
            used_how = "保存した買い目の「使ったレース」"
        else:
            from . import parity
            day = parity._arrived(date, day, made)
            used_how = "作成時刻までに届いていたレース（使ったレースの記録が無い）"
    elif ok:
        notes.append("速報の結果（rt_results）が無い。当日の傾向を作り直せない")
    dbg: dict = {}
    plan = raceday.compute_plan(race, snap, prep["係数"], day, ok, debug=dbg)
    if plan["使ったレース"] != saved.get("使ったレース", []):
        notes.append(f"当日の傾向に使ったレースが違う（保存 {saved.get('使ったレース')} ／ 作り直し {plan['使ったレース']}）")
    saved_b = sorted((b["券種"], _key(b["券種"], b["馬番"]), int(b.get("元の金額", b["金額"]))) for b in saved["買い目"])
    again_b = sorted((k, _key(k, c), s) for k, c, s in dbg["買い目"])
    same = saved_b == again_b
    if abs(float(saved.get("γ", dbg["γ"])) - dbg["γ"]) > 1e-12 or abs(float(saved.get("δ", dbg["δ"])) - dbg["δ"]) > 1e-12:
        notes.append("γ・δ が保存した値と違う（prep の係数が書き換わった可能性）")
    if not same:
        notes.append("速報の結果は、あとから同じレースの版が更新されることがある（その時刻の版は残っていない）。4角の位置などが変わると当日の傾向が変わる")
    return {"保存": saved, "作り直し": plan, "debug": dbg, "snap": snap, "prep": prep, "race": race, "一致": same,
            "予測の差": abs(float(saved["予測の達成確率"]) - dbg["予測"]), "メモ": notes, "作成時刻": made,
            "オッズの選び方": how, "当日の結果の選び方": used_how}


def _key(kind: str, horses) -> tuple:
    h = tuple(int(x) for x in horses)
    return tuple(sorted(h)) if kind in ("3連複", "馬連") else h


def horse_table(r: dict) -> pd.DataFrame:
    """馬ごと：馬番・馬名・単勝オッズ・q・pf・pf÷q・当日の傾向の値（上位10頭に印）。"""
    d, race, snap = r["debug"], r["race"], r["snap"]
    coefs = r["prep"]["係数"]
    posts = d["馬番"]
    names = race.assign(馬番=pd.to_numeric(race["馬番"], errors="coerce")).set_index("馬番")
    t = pd.DataFrame({"馬番": posts,
                      "馬名": [names["馬名表示"].get(int(x), "") if "馬名表示" in names.columns else "" for x in posts],
                      "単勝オッズ": [snap["単勝"].get(int(x)) for x in posts],
                      "q（市場）": d["q"], "pf（市場＋当日の傾向）": d["p"]})
    t["pf÷q"] = t["pf（市場＋当日の傾向）"] / t["q（市場）"]
    t["q の順位"] = t["q（市場）"].rank(ascending=False, method="first").astype(int)
    t["pf の順位"] = t["pf（市場＋当日の傾向）"].rank(ascending=False, method="first").astype(int)
    t["候補（上位10頭）"] = t["pf の順位"] <= bets.TOP_H
    terms = d.get("項")
    if terms is not None:
        tm = terms.set_index("馬番")
        n = len(posts)
        t["馬番の位置（0=内・1=外）"] = (t["馬番"] - 1) / max(n - 1, 1)
        t["脚質スコア（0=前・1=後ろ）"] = pd.to_numeric(names["脚質スコア"], errors="coerce").reindex(posts).to_numpy() \
            if "脚質スコア" in names.columns else np.nan
        for c in ("当日_内枠傾向", "当日_前残り傾向", *coefs["項"]):
            t[c] = pd.to_numeric(tm[c], errors="coerce").reindex(posts).to_numpy() if c in tm.columns else np.nan
        beta = coefs["β"]
        for c, th in zip(coefs["項"], beta[1:]):
            t[f"θ×{c}"] = th * t[c].fillna(0)
    return t.sort_values("pf の順位").reset_index(drop=True)


def step_table(r: dict, tr: dict) -> pd.DataFrame:
    d, snap = r["debug"], r["snap"]
    posts = d["馬番"]
    T = realodds.payout_tables({k: snap[k] for k in realodds.KIND_TYPES if k in snap}, posts)
    rows = []
    for i, s in enumerate(tr["steps"], 1):
        c = s["候補"]
        kind, combo = tr["cands"][c]
        ix = [int(tr["order"][x]) for x in combo]
        horses = [int(posts[x]) for x in ix]
        Pf, Qv = _full_prob(d["P"], kind, ix), _q_of(d["Q"], kind, ix)
        real = None
        if T is not None:
            v = T[kind][tuple(ix)] if kind in ("3連単", "3連複") else T[kind][ix[0], ix[1]]
            real = float(v) / 100 if np.isfinite(v) and v > 0 else None
        rows.append({"順番": i, "券種": kind, "組番": _combo_text(kind, horses), "P（当たる確率）": Pf, "Q（市場）": Qv,
                     "P÷Q": Pf / Qv if Qv > 0 else np.nan, "推定配当（100円）": float(tr["est"][c]), "金額": s["金額"],
                     "最初の時点の新しく押さえる確率": float(tr["gain0"][c]),
                     "選ばれた時点の新しく押さえる確率": s["その時点の新しく押さえる確率"],
                     "効率（新しく押さえる確率÷金額）": s["効率（新しく押さえる確率÷金額）"], "本物のオッズ（倍）": real})
    return pd.DataFrame(rows)


def combo_table(r: dict, tr: dict, specs: list[tuple[str, tuple]]) -> pd.DataFrame:
    d = r["debug"]
    posts = [int(x) for x in d["馬番"]]
    index = {x: i for i, x in enumerate(posts)}
    order_pos = {int(tr["order"][k]): k for k in range(tr["h"])}            # 馬の位置 → 上位10頭の中の位置
    cut = tr["steps"][-1]["効率（新しく押さえる確率÷金額）"] if tr["steps"] else np.nan
    rank0 = pd.Series(tr["ratio0"]).rank(ascending=False, method="min")
    chosen = set(tr["chosen"])
    remaining = tr["budget"] - tr["spent"]
    prank = pd.Series(d["p"]).rank(ascending=False, method="first").astype(int).to_numpy()
    rows = []
    for kind, horses in specs:
        row = {"券種": kind, "組番": _combo_text(kind, horses)}
        missing = [h for h in horses if h not in index]
        if missing:
            row["選ばれなかった理由"] = f"出走していない・単勝オッズが無い馬がいる（{missing}）"
            rows.append(row)
            continue
        ix = [index[h] for h in horses]
        Pf, Qv = _full_prob(d["P"], kind, ix), _q_of(d["Q"], kind, sorted(ix) if kind in ("3連複", "馬連") else ix)
        est = market.estimated_payout(Qv, kind)
        need = int(np.ceil(bets.TARGET * float(r["prep"]["係数"].get("k", raceday.MARGIN)) / est) * 100) if est > 0 else None
        row.update({"P（当たる確率）": Pf, "Q（市場）": Qv, "P÷Q": Pf / Qv if Qv > 0 else np.nan, "推定配当（100円）": est,
                    "必要な金額": need, "切れ目（最後に選ばれた組の効率）": cut})
        out_top = [(h, int(prank[index[h]])) for h in horses if index[h] not in order_pos]
        if out_top:
            row["選ばれなかった理由"] = "候補に入っていなかった（上位10頭の外：" + "・".join(f"{h}番は pf の {k} 位" for h, k in out_top) + "）"
            rows.append(row)
            continue
        pos = [order_pos[i] for i in ix]
        key = tuple(sorted(pos)) if kind in ("3連複", "馬連") else tuple(pos)
        c = tr["cands"].index((kind, key))
        r0, rend = tr["ratio0"][c], tr["ratio_end"][c]
        row.update({"最初の時点の新しく押さえる確率": float(tr["gain0"][c]), "最初の時点の効率": float(r0) if np.isfinite(r0) else np.nan,
                    "全候補の中での順位（最初の時点）": int(rank0[c]) if np.isfinite(r0) else None,
                    "候補の数": int(np.isfinite(tr["ratio0"]).sum()),
                    "最後の時点の新しく押さえる確率": float(tr["gain_end"][c]), "最後の時点の効率": float(rend)})
        if c in chosen:
            row["選ばれなかった理由"] = f"選ばれた（{tr['chosen'].index(c) + 1} 番目）"
        elif not np.isfinite(tr["stake"][c]) or tr["stake"][c] > tr["budget"]:
            row["選ばれなかった理由"] = "1点で予算を超える"
        elif rend >= cut:
            row["選ばれなかった理由"] = (f"{tr['stop']}（効率は切れ目以上だったが、" +
                                  (f"残り {remaining:,}円では買えなかった）" if tr["stake"][c] > remaining else "その前に止まった）"))
        elif np.isfinite(r0) and r0 >= cut:
            row["選ばれなかった理由"] = ("ほかの組と重なっていて新しく押さえる確率が小さくなった"
                                  f"（最初 {tr['gain0'][c]:.4f} → 最後 {tr['gain_end'][c]:.4f}）")
        else:
            row["選ばれなかった理由"] = "切れ目より効率が低かった"
        if np.isfinite(r0) and r0 > 0 and cut > r0 and c not in chosen:
            row["切れ目までに必要な倍率"] = cut / r0
            row["切れ目に届く P÷Q（目安）"] = row["P÷Q"] * cut / r0
        rows.append(row)
    return pd.DataFrame(rows)


def actual_combos(data_dir, rid: str) -> list[tuple[str, tuple]]:
    """確定データがあれば、実際に来た組（3連単・3連複・馬単・馬連）。"""
    from . import jvmap
    try:
        raw = jvmap.load_raw(data_dir, record_types=("HR",))
        pay = jvmap.prepare_payout(raw["HR"]).set_index("レースID")
    except Exception:
        return []
    if rid not in pay.index:
        return []
    wins = bets.winning_combos(pay.loc[rid])
    return [(k, c) for k in KIND_ORDER for c in wins.get(k, {})]


def _show(title: str, t: pd.DataFrame) -> None:
    print(f"\n=== {title} ===")
    if t is None or t.empty:
        print("（ありません）")
        return
    s = t.copy()
    for c in s.columns:
        if pd.api.types.is_float_dtype(s[c]):
            if "効率" in c or "切れ目（" in c:
                s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v * 1e6:.2f}")
            elif any(k in c for k in ("P（", "Q（", "q（", "pf（", "押さえる確率", "θ×", "傾向", "当日_", "位置", "スコア")):
                s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
            elif any(k in c for k in ("配当", "金額")):
                s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v:,.0f}")
            else:
                s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    with pd.option_context("display.width", 320, "display.max_columns", 40, "display.max_rows", 200):
        print(s.to_string(index=False))


def why_one(date: str, rid: str, at: str, specs, data_dir) -> dict:
    r = rebuild(date, rid, at, data_dir)
    sv = r["保存"]
    race = sv.get("レース", {})
    print(f"\n######## {date} {race.get('競馬場名', '')}{int(rid[-2:])}R {race.get('競走名', '')}（{race.get('グレード', '')}）"
          f" {'最終' if at == 'final' else '仮'}（{sv['作成時刻'][11:16]} 作成・発走 {sv.get('発走', '')}） ########")
    print(f"0. 作り直しの確認：保存した買い目と {'一致' if r['一致'] else '!!! 一致しない !!!'}"
          f"（予測の達成確率の差 {r['予測の差']:.2e}。保存 {sv['予測の達成確率']:.2%}）。"
          f"入力：オッズ {r['snap'].get('取得時刻', '')}（発表 {r['snap'].get('発表', '')}。{r['オッズの選び方']}）・"
          f"当日の結果は{r['当日の結果の選び方'] or 'なし'}・当日の傾向に使ったレース "
          f"{'・'.join(r['作り直し']['使ったレース']) or 'なし'}・{r['作り直し']['確率の出し方']}")
    for n in r["メモ"]:
        print(f"   メモ: {n}")
    d = r["debug"]
    k = float(r["prep"]["係数"].get("k", raceday.MARGIN))
    tr = trace_mixed(d["P"], d["Q"], d["p"], d["馬番"], margin=k, max_points=raceday.MAX_POINTS)
    traced = sorted((kd, _key(kd, tuple(int(d["馬番"][tr["order"][x]]) for x in cb)), int(tr["stake"][c]))
                    for c in tr["chosen"] for kd, cb in [tr["cands"][c]])
    if traced != sorted((kd, _key(kd, c), s) for kd, c, s in d["買い目"]):
        print("   !!! 記録しながらの計算が bets.mixed と一致しない（この出力の 2・3 は参考）")
    ht, st = horse_table(r), step_table(r, tr)
    if not specs:
        specs = actual_combos(data_dir, rid)
        if specs:
            print(f"   （--combo の指定が無いので、確定データの実際に来た組を入れた: {', '.join(f'{a}:{_combo_text(a, b)}' for a, b in specs)}）")
    ct = combo_table(r, tr, specs) if specs else pd.DataFrame()
    _show("1. 馬ごと（pf の順。候補は上位10頭）", ht)
    _show("2. 選ばれた組（貪欲法の順。効率は 100万倍して表示）", st)
    cut = st["効率（新しく押さえる確率÷金額）"].iloc[-1] if not st.empty else np.nan
    print(f"   切れ目（最後に選ばれた組の効率）: {cut * 1e6:.2f}（×1e-6）・止まった理由: {tr['stop']}・"
          f"使った金額 {tr['spent']:,}円（付け替える前）・{len(tr['chosen'])}点")
    if not ct.empty:
        _show("3. 指定した組", ct)
    out = raceday.day_dir(date)
    base = out / f"why_{rid}_{at}"
    ht.to_csv(f"{base}_horses.csv", index=False, encoding="utf-8-sig")
    st.to_csv(f"{base}_steps.csv", index=False, encoding="utf-8-sig")
    if not ct.empty:
        ct.to_csv(f"{base}_combos.csv", index=False, encoding="utf-8-sig")
    return {"r": r, "horses": ht, "steps": st, "combos": ct, "trace": tr}


def compare_prov_final(date: str, rid: str, a: dict, b: dict) -> pd.DataFrame:
    """4：仮と最終で、馬ごとの q・pf・pf÷q と当日の傾向の値がどう変わったか。"""
    cols = ["q（市場）", "pf（市場＋当日の傾向）", "pf÷q", "pf の順位", "単勝オッズ", "当日_内枠傾向", "当日_前残り傾向"]
    x = a["horses"].set_index("馬番")
    y = b["horses"].set_index("馬番")
    t = pd.DataFrame(index=sorted(set(x.index) | set(y.index)))
    t.index.name = "馬番"
    t["馬名"] = y["馬名"].reindex(t.index).fillna(x["馬名"].reindex(t.index))
    for c in cols:
        if c in x.columns and c in y.columns:
            t[f"{c}（仮）"] = x[c].reindex(t.index)
            t[f"{c}（最終）"] = y[c].reindex(t.index)
    t["pf÷q の変化"] = t["pf÷q（最終）"] - t["pf÷q（仮）"]
    t = t.reset_index().sort_values("pf の順位（最終）")
    t.to_csv(raceday.day_dir(date) / f"why_{rid}_仮と最終.csv", index=False, encoding="utf-8-sig")
    return t


def run_why(args) -> int:
    print("※ 記述だけ。F の選び方・当日の自動実行・既定は変えない。12 月中旬の決定には使わない。案の数にも数えない")
    date = args.date
    prep = raceday.read_json(raceday.day_dir(date) / "prep.json")
    if prep is None:
        print(f"{date} の prep.json がありません")
        return 1
    rids = [str(r["レースID"]) for r in prep["レース"] if args.race is None or int(str(r["レースID"])[-2:]) == args.race]
    if args.venue:
        rids = [x for x in rids if any(str(r["レースID"]) == x and args.venue in str(r["競馬場名"]) for r in prep["レース"])]
    if not rids:
        print("そのレースがありません（prep.json の重賞から --race で選ぶ）")
        return 1
    specs = [_parse_combo(s) for s in (args.combo or [])]
    ats = ["provisional", "final"] if args.at == "both" else [args.at]
    for rid in rids:
        got = {}
        for at in ats:
            try:
                got[at] = why_one(date, rid, at, list(specs), args.data)
            except SystemExit as e:
                print(f"\n[{rid} {at}] {e}")
        if len(got) == 2:
            t = compare_prov_final(date, rid, got["provisional"], got["final"])
            _show("4. 仮と最終の比べ方（馬ごと。最終の pf の順）", t)
            if specs or not got["final"]["combos"].empty:
                c1, c2 = got["provisional"]["combos"], got["final"]["combos"]
                if not c1.empty and not c2.empty:
                    m = c1[["券種", "組番", "P÷Q", "最初の時点の効率", "選ばれなかった理由"]].merge(
                        c2[["券種", "組番", "P÷Q", "最初の時点の効率", "選ばれなかった理由"]], on=["券種", "組番"],
                        suffixes=("（仮）", "（最終）"))
                    _show("4. 指定した組の仮と最終", m)
    print(f"\n保存: {raceday.day_dir(date) / 'why_<レースID>_<final|provisional>_*.csv'}")
    return 0


# ---------------------------------------------------------------------------
# 4b：本番の重賞すべてで「仮のまま買っていたら」
# ---------------------------------------------------------------------------
def run_prov_final(args) -> int:
    from . import jvmap, results
    print("※ 記述だけ。最終の時刻・k・m の判断には使わない。仮も最終も、付け替えたあとの金額で、確定した払戻で数える")
    base = raceday.raceday_dir()
    dates = sorted(d.name for d in base.glob("2*") if d.is_dir() and d.name >= args.since and (d / "prep.json").exists())
    raw = jvmap.load_raw(args.data, record_types=("SE", "HR", "RA"))
    payout = jvmap.prepare_payout(raw["HR"]).set_index("レースID")
    rows = []
    for date in dates:
        prep = raceday.read_json(base / date / "prep.json")
        for r in prep["レース"]:
            rid = str(r["レースID"])
            pv = raceday.read_json(base / date / rid / "provisional.json")
            fn = raceday.read_json(base / date / rid / "final.json")
            row = {"日付": date, "レースID": rid, "レース": f"{r['競馬場名']}{int(rid[-2:])}R {r['競走名']}", "グレード": r.get("グレード", "")}
            if not pv or not fn:
                row["メモ"] = "仮か最終が無い"
                rows.append(row)
                continue
            if rid not in payout.index:
                row["メモ"] = "払戻がまだ無い（月曜の fetch のあとに）"
                rows.append(row)
                continue
            h = results.race_results(raw, [rid])
            scratched = {int(x) for x in h.loc[h["異常区分"].isin(results.REFUND_IJYO), "馬番"].dropna()} if not h.empty else set()
            wins = bets.winning_combos(payout.loc[rid])
            sp, sf = raceday.score_plan(pv, wins, scratched), raceday.score_plan(fn, wins, scratched)
            kp = {(b["券種"], _key(b["券種"], b["馬番"])) for b in pv["買い目"]}
            kf = {(b["券種"], _key(b["券種"], b["馬番"])) for b in fn["買い目"]}
            row.update({"仮の作成": pv["作成時刻"][11:16], "最終の作成": fn["作成時刻"][11:16],
                        "仮の点数": pv["点数"], "最終の点数": fn["点数"], "共通の組": len(kp & kf),
                        "仮の払戻": round(sp["払戻"]), "仮の熱い": sp["熱い"], "仮の的中": sp["的中"],
                        "最終の払戻": round(sf["払戻"]), "最終の熱い": sf["熱い"], "最終の的中": sf["的中"],
                        "仮の予測": pv["予測の達成確率"], "最終の予測": fn["予測の達成確率"], "メモ": ""})
            rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        print("本番の重賞の記録がありません")
        return 1
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_rows", 200):
        print(t.to_string(index=False))
    done = t.loc[t.get("メモ", "") == ""] if "メモ" in t.columns else t
    if not done.empty:
        print(f"\n通算（{len(done)} レース）：仮 熱い {int(done['仮の熱い'].sum())}・的中 {int(done['仮の的中'].sum())}"
              f" ／ 最終 熱い {int(done['最終の熱い'].sum())}・的中 {int(done['最終の的中'].sum())}"
              f"・共通の組の平均 {done['共通の組'].mean():.1f} 点（仮 {done['仮の点数'].mean():.1f}・最終 {done['最終の点数'].mean():.1f} 点）")
        from . import trifecta
        both = trifecta.paired_proportion_test(done["仮の熱い"].astype(bool).to_numpy(), done["最終の熱い"].astype(bool).to_numpy())
        print(f"  仮だけ熱い {both['xだけ']}・最終だけ熱い {both['yだけ']}（対応のある比較。数が少ないので偶然かどうかは区別できないことが多い）")
    out = base / "prov_vs_final.csv"
    t.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n保存: {out}")
    return 0
