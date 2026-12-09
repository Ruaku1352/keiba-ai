"""v25：試した案ごとの結果の一覧（記述だけ。保存してある結果のファイルを読むだけで、計算のやり直しはしない）。

    py -m src.ledger

- data\\v8\\・data\\v9\\・data\\raceday\\・data\\jvlink\\v6_results\\ の CSV を読み、1行1案の表を作る
- ファイルが無い案・数字が残っていない列は「記録なし」
- 出力：画面に Markdown の表、`data\\ledger\\ledger.md`（docs に貼る形）・`ledger.csv`・`ledger_details.md`（各ファイルの中身の抜き書き）
- F の選び方・当日の自動実行・既定は変えない。表に載せるのは集計した数字だけ（レースごと・馬ごとの行は載せない）
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, predict

NA = "記録なし"
SMALL_SD = 0.02            # |θ×SD| がこれ未満なら「市場が織り込み済み（確率の差が約2%未満）」とみなす（v25 の判断）
COLUMNS = ["案", "中身", "フェーズ", "ファイルの日付", "評価したレース", "係数（θ・θ×SD・fold の符号）",
           "1着の予測（log-loss・AUC・キャリブレーション誤差）", "達成率（この案）", "比べた相手", "差［区間］・p値",
           "片方だけ熱い当たり（この案／相手）", "事前に決めた採用のルール", "判定", "外した理由・メモ", "結果のファイル"]


# ---------------------------------------------------------------------------
# 読み込みと書式
# ---------------------------------------------------------------------------
class Store:
    def __init__(self, root: Path | None = None, jv: Path | None = None):
        self.root = Path(root) if root else predict.data_root()
        self.jv = Path(jv) if jv else Path(config.JV_DATA_DIR)
        self.used: dict[str, str] = {}

    def path(self, rel: str) -> Path:
        return (self.jv / rel[3:]) if rel.startswith("jv/") else self.root / rel

    def csv(self, rel: str) -> pd.DataFrame | None:
        p = self.path(rel)
        if not p.exists():
            return None
        self.used[rel] = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d")
        try:
            return pd.read_csv(p, encoding="utf-8-sig")
        except Exception:
            return None

    def latest_dir(self, pattern: str) -> str | None:
        ds = sorted(d for d in self.root.glob(pattern) if d.is_dir())
        return str(ds[-1].relative_to(self.root)).replace("\\", "/") if ds else None


def _f(v) -> float:
    try:
        v = float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return float("nan")
    return v


def pct(v, sign=False) -> str:
    v = _f(v)
    return NA if not math.isfinite(v) else (f"{v:+.2%}" if sign else f"{v:.2%}")


def num(v, d=4, sign=False) -> str:
    v = _f(v)
    return NA if not math.isfinite(v) else (f"{v:+.{d}f}" if sign else f"{v:.{d}f}")


def pval(v) -> str:
    v = _f(v)
    return NA if not math.isfinite(v) else (f"{v:.2g}" if v < 0.001 else f"{v:.3f}")


def pick(df: pd.DataFrame | None, col: str, contains: str, exact: bool = False, **eq) -> pd.Series | None:
    if df is None or col not in df.columns:
        return None
    s = df[col].astype(str)
    m = (s == contains) if exact else s.str.contains(contains, regex=False)
    for k, v in eq.items():
        if k in df.columns:
            m &= df[k].astype(str) == str(v)
    r = df.loc[m]
    return None if r.empty else r.iloc[0]


def metrics(row: pd.Series | None, base: pd.Series | None = None, base_name: str = "") -> str:
    if row is None:
        return NA
    s = (f"log-loss {num(row.get('log-loss（1着）'))}・AUC {num(row.get('AUC'))}・"
         f"誤差 {num(row.get('キャリブレーション誤差'))}")
    if base is not None:
        s += (f"（{base_name}との差：log-loss {num(_f(row.get('log-loss（1着）')) - _f(base.get('log-loss（1着）')), 4, True)}・"
              f"AUC {num(_f(row.get('AUC')) - _f(base.get('AUC')), 4, True)}）")
    return s


def coef(df: pd.DataFrame | None, plan: str | None = None, terms: list[str] | None = None,
         fold_col: str = "検証fold") -> tuple[str, dict]:
    """θ の fold 平均・θ×SD の fold 平均・符号がそろっていたか。"""
    if df is None:
        return NA, {}
    d = df if plan is None or "案" not in df.columns else df.loc[df["案"].astype(str) == plan]
    if d.empty:
        return NA, {}
    cols = [c for c in d.columns if c.startswith("θ（") and d[c].notna().any()]
    if terms:
        cols = [c for c in cols if c[2:-1] in terms]
    parts, info = [], {"max_sd": float("nan"), "consistent": True, "has_sd": False}
    sds = []
    for c in cols:
        term = c[2:-1]
        v = pd.to_numeric(d[c], errors="coerce").dropna()
        if v.empty:
            continue
        sign = "全 fold で＋" if (v > 0).all() else "全 fold で−" if (v < 0).all() else "符号がそろわない"
        if sign == "符号がそろわない":
            info["consistent"] = False
        sdc = f"θ×SD（{term}）"
        txt = f"{term}：θ {v.mean():+.3f}"
        if sdc in d.columns and pd.to_numeric(d[sdc], errors="coerce").notna().any():
            sd = pd.to_numeric(d[sdc], errors="coerce").dropna()
            txt += f"・θ×SD {sd.mean():+.3f}"
            sds.append(sd.abs().max())
            info["has_sd"] = True
        else:
            txt += "・θ×SD 記録なし"
        parts.append(f"{txt}（{sign}・{len(v)} fold）")
    if sds:
        info["max_sd"] = float(max(sds))
    return ("; ".join(parts) if parts else NA), info


def paired(row: pd.Series | None, level: str = "95%") -> tuple[str, str, dict]:
    """差［区間］・p値 と 片方だけ熱い当たり。"""
    if row is None:
        return NA, NA, {}
    diff = next((row[c] for c in row.index if str(c).startswith("差") and "下限" not in str(c) and "上限" not in str(c)
                 and "同じ k" not in str(c)), float("nan"))
    lo, hi = row.get("差の下限", float("nan")), row.get("差の上限", float("nan"))
    only = [c for c in row.index if str(c).endswith(("だけ熱い当たり", "だけ熱い", "だけ当たり"))]
    mine = next((c for c in only if str(c).startswith(("こちら", "前者", "A"))), None)
    other = next((c for c in only if c != mine and pd.notna(row[c])), None)
    t1 = f"{pct(diff, True)}［{pct(lo, True)}, {pct(hi, True)}］（{level}）・p {pval(row.get('p値'))}"
    t2 = (f"{int(_f(row[mine]))} ／ {int(_f(row[other]))}" if mine and other and math.isfinite(_f(row[mine]))
          and math.isfinite(_f(row[other])) else NA)
    return t1, t2, {"diff": _f(diff), "lo": _f(lo), "hi": _f(hi)}


def rate(row: pd.Series | None, col: str = "達成率") -> str:
    if row is None:
        return NA
    v = row.get(col, row.get("熱い当たりの割合", float("nan")))
    n = row.get("レース数", row.get("重賞R数", float("nan")))
    lo, hi = row.get("下限", float("nan")), row.get("上限", float("nan"))
    s = pct(v)
    if math.isfinite(_f(lo)):
        s += f"（{pct(lo)}〜{pct(hi)}）"
    if math.isfinite(_f(n)):
        s += f"・{int(_f(n)):,} レース"
    return s


def reason(adopted: bool, info: dict, p: dict, extra: str = "") -> str:
    """外した理由（自動。判断の決まりは docs/ledger.md に書いた）。"""
    if adopted:
        return "採用（F に入っている）" + (f"。{extra}" if extra else "")
    out = []
    if info.get("has_sd") and math.isfinite(info.get("max_sd", float("nan"))) and info["max_sd"] < SMALL_SD:
        out.append(f"市場が織り込み済み（どの fold でも |θ×SD| < {SMALL_SD}）")
    d, lo = p.get("diff", float("nan")), p.get("lo", float("nan"))
    if math.isfinite(d):
        if d < 0:
            out.append(("θ は 0 ではないが、" if info.get("has_sd") and not out else "") + "達成率は下がった")
        elif math.isfinite(lo) and lo <= 0:
            out.append("達成率の差は区間に 0 を含む（上積みを確かめられない）")
    if info and not info.get("consistent", True):
        out.append("fold で係数の符号がそろわない（不安定）")
    if extra:
        out.append(extra)
    return "・".join(out) if out else NA


def files_text(store: Store, rels: list[str]) -> tuple[str, str]:
    have = [r for r in rels if store.path(r).exists()]
    date = ", ".join(sorted({store.used.get(r, datetime.fromtimestamp(store.path(r).stat().st_mtime).strftime("%Y-%m-%d"))
                             for r in have})) if have else NA
    return ("・".join(f"data\\{r.replace('jv/', 'jvlink/')}".replace("/", "\\") for r in rels) +
            ("" if have else "（無い）")), date


NO_RULE = "記録なし（平場で比べて F の形を選び、重賞は v9 で1回だけ確かめる枠組み）"


# ---------------------------------------------------------------------------
# 案ごと
# ---------------------------------------------------------------------------
def build(store: Store) -> list[dict]:
    rows: list[dict] = []

    def add(name, what, phase, files, races, coef_t, m1, rate_t, vs, diff_t, only_t, rule, verdict, why):
        f, date = files_text(store, files)
        rows.append({"案": name, "中身": what, "フェーズ": phase, "ファイルの日付": date, "評価したレース": races,
                     "係数（θ・θ×SD・fold の符号）": coef_t, "1着の予測（log-loss・AUC・キャリブレーション誤差）": m1,
                     "達成率（この案）": rate_t, "比べた相手": vs, "差［区間］・p値": diff_t,
                     "片方だけ熱い当たり（この案／相手）": only_t, "事前に決めた採用のルール": rule, "判定": verdict,
                     "外した理由・メモ": why, "結果のファイル": f})

    # 1 今のモデル・人気・ランダムの6頭BOX（物差し）
    bl, bp = store.csv("v8/baseline.csv"), store.csv("v8/baseline_paired.csv")
    for kind in ("平場", "重賞"):
        a = pick(bl, "買い方", "A", 区分=kind)
        b = pick(bl, "買い方", "B", 区分=kind)
        d1, o1, _ = paired(pick(bp, "区分", kind, exact=True))
        add(f"1 今のモデルの6頭BOX（{kind}）", "今のモデル（v6・as_of=day・454ラウンド）の上位6頭の3連単BOX。単勝人気の6頭BOX と比べる",
            "v8 1", ["v8/baseline.csv", "v8/baseline_paired.csv"], f"{kind}・fold 1〜5", "—", NA, rate(a),
            f"単勝人気の6頭BOX {rate(b)}", d1, o1, "—（物差し）", "物差し（新しい案ではない）", "記述だけ")

    # 1.5 格・着差・推移・タイム指数
    lc = store.csv("v8/levels_compare.csv")
    lv, lb = pick(lc, "確率", "levels"), pick(lc, "確率", "base")
    add("1.5 格・着差・推移・タイム指数", "v6 モデルの特徴量に格・着差・推移・タイム指数を足した（levels）", "v8 1.5", ["v8/levels_compare.csv"],
        f"平場・fold 1〜5・{int(_f(lv['レース数'])):,} レース" if lv is not None else NA, "—",
        metrics(lv, lb, "今のモデル"), NA, "今のモデル（base）", NA, NA, NO_RULE, "不採用（本番の特徴量には入れていない）",
        reason(False, {}, {}, "達成率はこの案だけでは比べていない（log-loss・AUC だけ）"))

    # 2b
    mc, mk = store.csv("v8/market_compare.csv"), store.csv("v8/market_coefs.csv")
    mm = pick(mc, "確率", "市場だけ")
    for key, name, what in [("混ぜたもの", "2b モデル＋市場の2段階", "P ∝ exp(α·log モデル + β·log 市場)（Benter の2段階）"),
                            ("オッズも特徴量", "2b オッズも特徴量に入れた1つのモデル", "市場確率の log を特徴量に足したモデル")]:
        r = pick(mc, "確率", key)
        ct = NA
        info = {}
        if key == "混ぜたもの" and mk is not None and "α（モデル）" in mk.columns:
            a = pd.to_numeric(mk["α（モデル）"], errors="coerce").dropna()
            sign = "全 fold で＋" if (a > 0).all() else "全 fold で−" if (a < 0).all() else "符号がそろわない"
            ct = f"α（モデル）{a.mean():+.3f}・β（市場）{pd.to_numeric(mk['β（市場）'], errors='coerce').mean():+.3f}（αは{sign}・{len(a)} fold。θ×SD 記録なし）"
            info = {"consistent": sign != "符号がそろわない"}
        bs = store.csv("v8/bets_summary.csv")
        s4 = pick(bs, "確率", "混ぜたもの（2b", 買い方="S4c 券種混合・券種ごと8点まで") if key == "混ぜたもの" else None
        sm = pick(bs, "確率", "市場だけ", True, 買い方="S4c 券種混合・券種ごと8点まで") if key == "混ぜたもの" else None
        add(name, what, "v8 2b", ["v8/market_compare.csv", "v8/market_coefs.csv"] + (["v8/bets_summary.csv"] if s4 is not None else []),
            f"平場・fold 2〜5・{int(_f(r['レース数'])):,} レース" if r is not None else NA, ct, metrics(r, mm, "市場だけ"),
            rate(s4) + ("（S4c）" if s4 is not None else ""), f"市場だけ {rate(sm)}（S4c）" if sm is not None else "市場だけ",
            "対応のある比較の記録なし" if s4 is not None else NA, NA, NO_RULE, "不採用（F は市場＋3b）",
            reason(False, info, {"diff": _f(s4.get('達成率')) - _f(sm.get('達成率'))} if s4 is not None and sm is not None else {}))

    # 2c
    tn = store.csv("v8/trifecta_nll.csv")
    if tn is not None:
        h = pd.to_numeric(tn["−log P（Henery）"], errors="coerce")
        hv = pd.to_numeric(tn["−log P（Harville）"], errors="coerce")
        g, dl = pd.to_numeric(tn["γ"], errors="coerce"), pd.to_numeric(tn["δ"], errors="coerce")
        ct = f"γ {g.mean():.3f}・δ {dl.mean():.3f}（{len(g)} fold）"
        m1 = f"3連単の並びの −log P（1レース平均）Henery {h.mean():.4f}・Harville {hv.mean():.4f}（差 {h.mean() - hv.mean():+.4f}）"
        races = f"平場・fold 2〜5・{int(pd.to_numeric(tn['平場レース数'], errors='coerce').sum()):,} レース（fold の合計）"
    else:
        ct = m1 = races = NA
    add("2c Henery 型（Harville と比べる）", "2・3着の段を p^γ・p^δ で計算し直す（γ・δ は前の fold の平場で）", "v8 2c", ["v8/trifecta_nll.csv"],
        races, ct, m1, NA, "Harville", NA, NA, NO_RULE, "採用（F の3連単などの確率）", reason(True, {}, {}))

    # 2e 買い方
    bs = store.csv("v8/bets_summary.csv")
    if bs is not None:
        for plan in dict.fromkeys(bs["買い方"].astype(str)):
            r = pick(bs, "確率", "市場だけ", True, 買い方=plan)
            box = pick(bs, "確率", "市場だけ", True, 買い方="S1 上位6頭BOX")
            adopted = plan.startswith("S4 ")
            add(f"2e {plan}", "買い方（確率は市場だけで並べた行）", "v8 2e", ["v8/bets_summary.csv"],
                f"平場サンプル・{int(_f(r['レース数'])):,} レース" if r is not None else NA, "—", NA, rate(r),
                f"S1 上位6頭BOX {rate(box)}", "対応のある比較の記録なし", NA, NO_RULE,
                "採用（F は券種混合。点数の上限は v8b の 15点）" if adopted else "不採用",
                reason(adopted, {}, {"diff": _f(r.get("達成率")) - _f(box.get("達成率"))} if r is not None and box is not None
                       and not adopted and not plan.startswith("S1") else {}))
    else:
        add("2e 買い方 S0〜S5", "上位6頭BOX・熱い組だけ・フォーメーション・券種混合・3連単だけ", "v8 2e", ["v8/bets_summary.csv"],
            NA, "—", NA, NA, NA, NA, NA, NO_RULE, "採用（券種混合 S4）", NA)

    # 3 当日の馬場の傾向（モデルの特徴量に）
    tb = store.csv("v8/trackbias_compare.csv")
    tbase = pick(tb, "確率", "base")
    for key in ("trackbias40", "trackbias80"):
        r = pick(tb, "確率", key)
        add(f"3 {key}", "今の特徴量に当日の馬場の傾向を足したモデル（" + ("発走40分前まで" if key.endswith("40") else "発走80分前まで") + "）",
            "v8 3", ["v8/trackbias_compare.csv"], f"平場の7R以降・{int(_f(r['レース数'])):,} レース" if r is not None else NA, "—",
            metrics(r, tbase, "今のモデル"), rate(r) + "（6頭BOX）" if r is not None else NA, f"今のモデル {rate(tbase)}",
            "対応のある比較の記録なし", NA, NO_RULE, "不採用（モデルの特徴量としては入れず、3b として市場の確率への傾きで使った）",
            reason(False, {}, {"diff": _f(r.get("達成率")) - _f(tbase.get("達成率"))} if r is not None and tbase is not None else {}))

    # 3b・3c・3b+3c と レーティング（R・3b+R・A・3b+A）
    tc, tk = store.csv("v8/tilt_compare.csv"), store.csv("v8/tilt_coefs.csv")
    rc, rk = store.csv("v8/rating_compare.csv"), store.csv("v8/rating_coefs.csv")
    fp, fs = store.csv("v8/final_compare_paired.csv"), store.csv("v8/final_compare.csv")
    tp, ts = store.csv("v8/tilt_s4c_paired.csv"), store.csv("v8/tilt_s4c.csv")
    rp, rs = store.csv("v8/rating_plan_paired.csv"), store.csv("v8/rating_plan.csv")
    plans = [("3b", "市場＋当日の傾向（3b）", "当日の内枠×枠位置・前残り×脚質（発走40分前まで・同じ日・場・芝ダ）", "v8 3b", True),
             ("3c", "市場＋開催の傾向（3c）", "開催（年・場・回）の前日までの内枠・前残りの傾向・開催日目", "v8 3c", False),
             ("3b+3c", "市場＋当日＋開催（3b+3c）", "3b と 3c を一緒に", "v8b", False),
             ("R", "市場＋レーティング", "Plackett-Luce 型（ベイズ）のレーティングの相対・伸び・不確かさ", "v8c", False),
             ("3b+R", "市場＋3b＋レーティング", "3b ＋ R", "v8c", False),
             ("A", "市場＋AtCoder型", "AtCoder 型のレーティングの相対・伸び・出走の少なさ・ばらつき", "v8c-2", False),
             ("3b+A", "市場＋3b＋AtCoder型", "3b ＋ A", "v8c-2", False)]
    for key, label, what, phase, adopted in plans:
        rating = key in ("R", "3b+R", "A", "3b+A")
        cmp_t = rc if rating else tc
        m = pick(cmp_t, "確率", label, True)
        base_m = pick(cmp_t, "確率", "市場だけ", True)
        ct, info = coef(rk if rating and rk is not None else tk, key)
        # 達成率：平場の全レース（final-compare）があればそれ、無ければ 5,000 レース（tilt・rating）
        row = pick(fp, "確率", label, True, 比べる相手="市場だけ")
        src = "final_compare"
        if row is None:
            row = pick(rp if rating else tp, "確率", label, True, **({"比べる相手": "市場だけ"} if rating and rp is not None
                                                                     and "比べる相手" in rp.columns else {}))
            src = "rating_plan" if rating else "tilt_s4c"
        rr = pick(fs, "確率", label, True) if src == "final_compare" else pick(rs if rating else ts, "確率", label, True)
        bm = pick(fs, "確率", "市場だけ", True) if src == "final_compare" else pick(rs if rating else ts, "確率", "市場だけ", True)
        d1, o1, pinfo = paired(row)
        extra = ""
        if key != "3b":
            r3 = pick(fp, "確率", label, True, 比べる相手="市場＋当日の傾向（3b）")
            if r3 is not None:
                d3, _, _ = paired(r3)
                extra = f"3b との差 {d3}"
        files = [f"v8/{'rating' if rating else 'tilt'}_compare.csv", f"v8/{'rating' if rating else 'tilt'}_coefs.csv",
                 f"v8/{src}.csv" if src == "final_compare" else f"v8/{src}_paired.csv" if src == "tilt_s4c" else "v8/rating_plan_paired.csv"]
        if src == "final_compare":
            files.append("v8/final_compare_paired.csv")
        add(key, what, phase, files,
            (f"平場・fold 2〜5・{int(_f(rr['レース数'])):,} レース（{'全レース' if src == 'final_compare' else 'サンプル'}）" if rr is not None else NA),
            ct, metrics(m, base_m, "市場だけ"), rate(rr), f"市場だけ {rate(bm)}", d1, o1, NO_RULE,
            "採用（F の確率）" if adopted else "不採用", reason(adopted, info, pinfo, extra))

    # v8b 金額の余裕・点数の上限
    ss, sp = store.csv("v8/stakes_summary.csv"), store.csv("v8/stakes_paired.csv")
    if ss is not None:
        base = pick(ss, "金額の余裕", "1.0", 点数の上限="なし")
        for _, r in ss.iterrows():
            k, cap = str(r["金額の余裕"]), str(r["点数の上限"])
            if k == "1.0" and cap == "なし":
                continue
            cond = f"余裕×{k}・{'上限なし' if cap == 'なし' else cap + '点まで'}"
            d1, o1, pinfo = paired(pick(sp, "条件", cond, True))
            adopted = k == "1.4" and cap == "15"
            add(f"v8b {cond}", "1点の金額を「推定配当 × 金額 ≥ 5万円 × 余裕」、入力する点数の上限", "v8b",
                ["v8/stakes_summary.csv", "v8/stakes_paired.csv"], f"平場サンプル・{int(_f(r['レース数'])):,} レース", "—", NA,
                rate(r), f"余裕×1.0・上限なし {rate(base)}", d1, o1, NO_RULE,
                "採用（F は余裕×1.4・15点まで）" if adopted else "不採用", reason(adopted, {}, pinfo))
    else:
        add("v8b 金額の余裕・点数の上限", "余裕 ×1.0/1.2/1.4 × 10/15/20点・上限なし", "v8b", ["v8/stakes_summary.csv"],
            NA, "—", NA, NA, NA, NA, NA, NO_RULE, "採用（余裕×1.4・15点まで）", NA)

    # v8d 本物の確定オッズで選ぶ
    ro, rpp = store.csv("v8/real_odds_summary.csv"), store.csv("v8/real_odds_paired.csv")
    base = pick(ro, "条件", "推定の配当")
    for k in ("1.0", "1.1", "1.2", "1.4"):
        cond = f"本物のオッズ・余裕×{k}"
        r = pick(ro, "条件", cond, True)
        d1, o1, pinfo = paired(pick(rpp, "条件", cond, True))
        add(f"v8d {cond}", "1点の金額を本物の確定オッズで決める（オッズが正確に分かっていたらの上限に近い）", "v8d",
            ["v8/real_odds_summary.csv", "v8/real_odds_paired.csv"], f"平場サンプル・{int(_f(r['レース数'])):,} レース" if r is not None else NA,
            "—", NA, rate(r), f"推定の配当・余裕×1.4 {rate(base)}", d1, o1, NO_RULE,
            "不採用（選ぶのは推定の配当のまま。当日は本物のオッズで付け替え＝v11）", reason(False, {}, pinfo))

    # v8d-2 伸び
    gj, gk, gm, gp = (store.csv(f"v8/growth_{x}.csv") for x in ("judgement", "coefs", "metrics", "paired"))
    j = gj.iloc[0] if gj is not None and not gj.empty else None
    ct, info = coef(gk)
    r = pick(gp, "確率", "伸び", 比べる相手="市場＋当日の傾向（3b）") if gp is not None and "比べる相手" in gp.columns else None
    d1, o1, pinfo = paired(r if r is not None else j)
    add("v8d-2 市場＋3b＋伸び", "3b に AtCoder 型の伸び（前走のパフォーマンス − レーティング）を足す", "v8d-2",
        ["v8/growth_judgement.csv", "v8/growth_coefs.csv", "v8/growth_metrics.csv", "v8/growth_paired.csv"],
        f"平場・fold 2〜5・{int(_f(j['レース数'])):,} レース" if j is not None else NA, ct,
        metrics(pick(gm, "確率", "伸び"), pick(gm, "確率", "（3b）"), "3b"), rate(pick(store.csv("v8/growth_summary.csv"), "確率", "伸び")),
        "市場＋3b", d1, o1, str(j["ルール"]) if j is not None and "ルール" in j.index else NA,
        str(j["判定"]) if j is not None else NA, reason(False, info, pinfo))

    # v8e 2・3着への来やすさ
    pj, pk, pl = store.csv("v8/place_judgement.csv"), store.csv("v8/place_coefs.csv"), store.csv("v8/place_loglik.csv")
    for key, what in [("P1", "過去の成績から見た2・3着への来やすさ（段ごとの強さを馬ごとに）"),
                      ("P2", "3連複のオッズから見た来やすさ"), ("P3", "伸びを1着の段だけに")]:
        r = pick(pj, "確率", key)
        d1, o1, pinfo = paired(r)
        ct = NA
        if pk is not None and "案" in pk.columns:
            c = pk.loc[pk["案"].astype(str) == key]
            if not c.empty:
                ph = pd.to_numeric(c.get("φ（2着の段）"), errors="coerce")
                ps = pd.to_numeric(c.get("ψ（3着の段）"), errors="coerce")
                ct = (f"φ（2着）{ph.mean():+.3f}・ψ（3着）{ps.mean():+.3f}（φ は"
                      f"{'全 fold で＋' if (ph > 0).all() else '全 fold で−' if (ph < 0).all() else '符号がそろわない'}・{len(c)} fold。θ×SD 記録なし）")
        ll = pick(pl, "確率", key)
        llb = pick(pl, "確率", "F（市場＋3b）")
        m1 = (f"並びの −log 尤度 {num(ll.iloc[1])}（F {num(llb.iloc[1])}）" if ll is not None and llb is not None else NA)
        add(f"v8e {key}", what, "v8e", ["v8/place_judgement.csv", "v8/place_coefs.csv", "v8/place_loglik.csv"],
            f"平場・{int(_f(r['レース数'])):,} レース" if r is not None else NA, ct, m1,
            rate(pick(store.csv("v8/place_summary.csv"), "確率", key)), "F（市場＋3b）", d1, o1,
            str(r["ルール"]) if r is not None and "ルール" in r.index else NA,
            ("採用" if str(r.get("採用")).lower() in ("true", "1") else "不採用") if r is not None else NA,
            reason(False, {}, pinfo))

    # v9 重賞で1回だけの確認
    cd = store.latest_dir("v9/confirm_*")
    cj = store.csv(f"{cd}/judgement.csv") if cd else None
    cs = store.csv(f"{cd}/summary.csv") if cd else None
    for key, label in (("F（", "F 券種混合・市場＋3b"), ("F2（", "F2 券種混合・モデル0.5＋市場0.5")):
        r = pick(cj, "比較", key)
        d1, o1, pinfo = paired(r, "97.5%")
        add(f"v9 {label}", "重賞で1回だけ。今のモデルの6頭BOX（B）と対応のある比較", "v9",
            [f"{cd}/judgement.csv", f"{cd}/summary.csv"] if cd else ["v9/confirm_*/judgement.csv"],
            f"重賞・fold 2〜5・{int(_f(r['レース数'])):,} レース" if r is not None else NA, "—", NA,
            rate(pick(cs, "案", key)), f"6頭BOX {rate(pick(cs, '案', 'B（'))}", d1, o1,
            str(r["ルール"]) if r is not None and "ルール" in r.index else NA, str(r["判定"]) if r is not None else NA,
            "採用（F）" if r is not None and "F を採用" in str(r.get("判定")) and key == "F（" else reason(False, {}, pinfo))

    # v12・v13 付け替え（k・m）と v24 F'・v19 最終の時刻
    for f in ("assumed", "data", "data_jusho", "none"):
        rb = store.csv(f"v9/rebalance/rebalance_{f}.csv")
        if rb is None:
            continue
        for kind in ("平場", "重賞"):
            r = rb.loc[(rb["区分"] == kind) & (pd.to_numeric(rb["k"], errors="coerce") == 1.4) & (rb["付け替え"] == "m = 1.00")
                       & rb["ずれ"].fillna("").astype(str).str.startswith("あり" if f != "none" else "なし")]
            if r.empty:
                continue
            r = r.iloc[0]
            t1 = (f"{pct(r['差（同じ k の付け替えなしとの）'], True)}［{pct(r['その差の下限'], True)}, {pct(r['その差の上限'], True)}］（95%）")
            add(f"v12 付け替え m = 1.00（{kind}・ずれ {f}）", "20分前の本物のオッズで5万円に届かない買い目へ予算の中で回す", "v12・v13",
                [f"v9/rebalance/rebalance_{f}.csv"], f"{kind}・{int(_f(r['レース数'])):,} レース", "—", NA,
                pct(r["熱い当たりの割合"]), "付け替えなし（同じ k = 1.4）", t1, NA,
                "重賞で差の 95% 区間の上限が 0 未満なら付け替えをやめる（v12）", "採用（当日の運用）" if kind == "重賞" else "—",
                "記述（当日の運用。案の数には数えない）")
    dec = store.csv("v9/rebalance_decision.csv")
    if dec is not None and not dec.empty:
        d = dec.iloc[-1]
        add("v13 k・m の決定", "平場で (k*, m*) を選び、必要なら重賞で1回だけ確かめる", "v13・v18", ["v9/rebalance_decision.csv"],
            "平場（重賞で確かめる段は必要なときだけ）", "—", NA, NA, NA, str(d.get("重賞の比較", NA)), NA,
            "docs/v10_raceday.md の v13・v18", f"k = {d.get('決めた k')}・m = {d.get('決めた m')}", "決定（案の数には数えない）")
    fd = store.csv("v9/fill_decision.csv")
    fsum = store.csv("v9/fill/decide/fill_summary.csv")
    r = pick(fsum, "区分", "平場", True)
    d1, o1, pinfo = paired(r)
    add("v24 F'（15点で余ったら入れ替え）", "15点に達して予算が余ったときだけ1点ずつ入れ替える", "v24",
        ["v9/fill_decision.csv", "v9/fill/decide/fill_summary.csv"], f"平場・{int(_f(r['レース数'])):,} レース" if r is not None else NA,
        "—", NA, pct(r.get("熱い当たりの割合 F'")) if r is not None else NA,
        f"F {pct(r.get('熱い当たりの割合 F'))}" if r is not None else "F", d1, o1, "docs/v10_raceday.md の v24 の3条件",
        ("採用（F'）" if bool(fd.iloc[-1]["F' にする"]) else "不採用（F のまま）") if fd is not None and not fd.empty else "未決定（記録なし）",
        reason(False, {}, pinfo) if fd is not None and not fd.empty and not bool(fd.iloc[-1]["F' にする"]) else NA)
    fm = store.csv("raceday/final_minutes_decision.csv")
    add("v19 最終を10分前に", "最終の買い目を作る時刻を発走20分前から10分前に", "v19", ["raceday/final_minutes_decision.csv"],
        NA, "—", NA, NA, "20分前", NA, NA, "docs/v10_raceday.md の v19 の2条件",
        (f"最終は {int(_f(fm.iloc[-1]['決めた最終の分前']))} 分前" if fm is not None and not fm.empty else "未決定（記録なし）"), NA)

    # 学習開始 1995年（v7）
    sy = store.csv("jv/v6_results/start_year.csv")
    r = pick(sy, "条件", "1995") if sy is not None and "条件" in sy.columns else None
    d1, o1, pinfo = paired(r)
    add("学習開始 1995年（2003年と比べる）", "モデルの学習を 1995年から始める", "v7（diagnose start-year）", ["jv/v6_results/start_year.csv"],
        f"重賞・5 fold・{int(_f(r['重賞R数'])):,} レース" if r is not None and "重賞R数" in r.index else NA, "—", NA,
        rate(r), "学習開始 2003年", d1, o1, "差の 95% 区間の下限が 0 を超えたら 1995年（docs/v7_weekly.md）",
        ("採用" if math.isfinite(pinfo.get("lo", float("nan"))) and pinfo["lo"] > 0 else "不採用（2003年のまま）") if r is not None else NA,
        reason(False, {}, pinfo))
    return rows


# ---------------------------------------------------------------------------
# 出力
# ---------------------------------------------------------------------------
def to_markdown(rows: list[dict]) -> str:
    def cell(v):
        return str(v).replace("|", "｜").replace("\n", " ")
    head = "| " + " | ".join(COLUMNS) + " |\n|" + "---|" * len(COLUMNS) + "\n"
    return head + "\n".join("| " + " | ".join(cell(r.get(c, NA)) for c in COLUMNS) + " |" for r in rows) + "\n"


TOTALS = """\
### 試した案の数（docs の記録から）

| フェーズ | 数 | 出どころ |
|---|---|---|
| v3 レースの選別の条件の探索 | 160 通り | docs/v4_reproducibility.md |
| v4 仮説 H1〜H4（選別は v3 の上位3条件） | 4 仮説・3 条件 | docs/v4_reproducibility.md |
| v8 のフェーズ（1.5・2b・2c・2e・3・3b・3c・v8b〜v8e） | 70 | docs/v8_validation.md |
| v24 F' | +1（合計 71） | docs/v8_validation.md の追記 |

重賞での確認（v9 confirm の F・F2）・付け替えの試算（v12・v13）・k・m の決定・最終の時刻の決定・v9 curse は、案の数に数えていない（docs の決めのとおり）。
"""


def details(store: Store) -> str:
    """各ファイルの中身（集計表だけ）を抜き書き。"""
    out = ["# 結果のファイルの中身（集計表だけ）\n"]
    rels = sorted(store.used)
    for rel in rels:
        t = store.csv(rel)
        if t is None or len(t) > 60:
            continue
        out.append(f"\n## data\\{rel.replace('jv/', 'jvlink/')}（{store.used[rel]}）\n")
        out.append(to_markdown_table(t))
    return "\n".join(out)


def to_markdown_table(t: pd.DataFrame) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if not math.isfinite(v) else f"{v:.4g}"
        return str(v).replace("|", "｜")
    cols = list(t.columns)
    return ("| " + " | ".join(map(str, cols)) + " |\n|" + "---|" * len(cols) + "\n" +
            "\n".join("| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="py -m src.ledger", description="試した案ごとの結果の一覧（保存した結果を読むだけ）")
    ap.add_argument("--data", default=None, help="JV-Data の場所（既定 data/jvlink。結果は その1つ上の data/ から読む）")
    ap.add_argument("--out", default=None, help="書き出す場所（既定 data/ledger）")
    args = ap.parse_args(argv)
    jv = Path(args.data) if args.data else Path(config.JV_DATA_DIR)
    store = Store(root=jv.parent if args.data else None, jv=jv)
    print("※ 記述だけ。保存してある結果のファイルを読むだけで、計算のやり直しはしない（案の数も増えない）")
    rows = build(store)
    md = to_markdown(rows)
    out = Path(args.out) if args.out else store.root / "ledger"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    have = sum(1 for r in rows if r["ファイルの日付"] != NA)
    text = (f"## 試した案ごとの結果（`py -m src.ledger` の出力・{stamp}）\n\n"
            f"{len(rows)} 行（結果のファイルがあった行 {have}）。区間は書いてある % 区間。"
            f"「外した理由」は自動：どの fold でも |θ×SD| < {SMALL_SD} なら「市場が織り込み済み」、差 < 0 なら「達成率は下がった」、"
            "下限 ≤ 0 なら「区間に 0 を含む」、θ の符号が fold でそろわなければ「不安定」\n\n" + md + "\n" + TOTALS)
    (out / "ledger.md").write_text(text, encoding="utf-8")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out / "ledger.csv", index=False, encoding="utf-8-sig")
    (out / "ledger_details.md").write_text(details(store), encoding="utf-8")
    print(text)
    print(f"保存: {out / 'ledger.md'}（docs/ledger.md に貼る）・{out / 'ledger.csv'}・{out / 'ledger_details.md'}（各ファイルの中身）")
    missing = [r["案"] for r in rows if r["ファイルの日付"] == NA]
    if missing:
        print(f"結果のファイルが無かった案（{len(missing)}）: " + " / ".join(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
