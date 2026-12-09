"""v10：当日の仕組み（F の買い目を、毎週末の重賞すべてで自動で作る。有馬記念のリハーサル）。

    py -m src.raceday prep      --date 20261101 [--schedule]   前の晩：翌日の重賞の準備（係数・脚質）。--schedule でタスクも登録
    py -m src.raceday update    --date 20261101                当日（タスクスケジューラが10分おきに）：速報 → 当日の傾向 → 買い目 → シート
    py -m src.raceday schedule  --date 20261101 [--remove]     タスクスケジューラへの登録・削除
    py -m src.raceday replay    --date 20261025 [--at 1520]    練習（ドライラン）：保存した速報オッズ・確定データで当日の流れを再現
    py -m src.raceday score     [--sheet]                      答え合わせ：保存した最終の買い目を実際の払戻で照合（6頭BOX と並べる）
    py -m src.raceday freeze / unfreeze                        係数を固定する（12月中旬）／固定をやめる

■ F（確認のテストで採用したもの。定義は変えない）
  券種混合（3連単・3連複・馬単・馬連）× 市場（単勝オッズ）＋当日の傾向（3b）× 金額の余裕 ×1.4 × 15点まで × 12,000円。
  当日の傾向は「同じ日・同じ競馬場・同じ芝ダで、対象レースの発走の40分以上前に発走し、**その時点で結果が届いていた**レース」。
  係数（β・θ）と γ・δ は、レースの日より前の平場（2011年〜）で推定する（検証の「前の期間の平場で」と同じ考え方）。

■ 時刻のきまり
  発走 60分前の回で「仮の買い目」、20分前の回で「最終の買い目」を保存。最終のあとは、そのレースは更新しない。
  当日の結果（0B12）が取れなかったときは「市場だけ」（単勝オッズの確率そのまま）に自動で切り替え、シートにそう出す。
  失敗しても、前の晩の準備・前回の買い目（latest / provisional / final の JSON）はそのまま残る。

■ 時計の確認
  実行のたびに、インターネットの時刻（HTTP の Date）と PC の時計を比べ、5分以上ずれていたらシートとログに大きく警告し、
  発走までの時間の判定はネットの時刻で行う。速報オッズの発表時刻が PC の時計より5分以上未来のときも警告する。
"""

from __future__ import annotations

import argparse
import email.utils
import json
import math
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import bets, config, corner, experiment, jvmap, market, predict, preprocess, realodds, tilt, trackbias

MARGIN = 1.4
MAX_POINTS = 15
BUDGET = bets.BUDGET
TARGET = bets.TARGET
HEAT_TARGETS = (50_000, 40_000, 30_000)
PROVISIONAL_BEFORE = 60          # 分
FINAL_BEFORE = 20                # 分
INTERVAL = 10                    # 分（タスクスケジューラの間隔）
CUTOFF_MIN, DELAY_MIN = 20, 20   # 当日の傾向：発走の 20 + 20 = 40 分以上前に発走したレース（検証と同じ）
EXCEPTION_RATE = 0.06            # 予測の達成確率がこれ未満なら「例外を考えてもいい場面」
CLOCK_TOLERANCE_MIN = 5
FIT_START = "2011-01-01"
SMAPPY_ORDER = ("馬連", "馬単", "3連複", "3連単")       # 投票の画面の券種の並び（馬連 → 馬単 → 3連複 → 3連単）
SHEET_TITLE = "当日の買い目"
REPLAY_SHEET_TITLE = "当日の買い目（再現）"
SCORE_SHEET_TITLE = "当日の答え合わせ"
JST = timezone(timedelta(hours=9))
STAGES = ("latest", "provisional", "final")
STAGE_LABELS = {"latest": "途中", "provisional": "仮", "final": "最終"}


def raceday_dir() -> Path:
    d = predict.data_root() / "raceday"
    d.mkdir(parents=True, exist_ok=True)
    return d


def day_dir(date: str, replay: bool = False) -> Path:
    d = raceday_dir() / ("replay" if replay else "") / date
    d.mkdir(parents=True, exist_ok=True)
    return d


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, (pd.Timestamp, datetime)):
        return o.strftime("%Y-%m-%d %H:%M:%S")
    return o


def write_json(path: Path, obj) -> None:
    """書きかけのファイルが残らないよう、別名に書いてから置き換える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def append_csv(path: Path, rows: list[dict]) -> None:
    """行を追記する。行ごとに列がそろっていなくても、見出しの名前で列を合わせる（新しい列があれば足して書き直す）。

    v10 の最初の版は見出しを最初の1回しか書かず、列の少ない行（保存済み・発走後など）がずれて入っていた。
    """
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if not path.exists():
        new.to_csv(path, index=False, encoding="utf-8-sig")
        return
    header = list(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns)
    extra = [c for c in new.columns if c not in header]
    if extra:
        old = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        pd.concat([old, new.astype(object)], ignore_index=True)[header + extra].to_csv(path, index=False, encoding="utf-8-sig")
    else:
        new.reindex(columns=header).to_csv(path, mode="a", header=False, index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# 係数（β・θ・γ・δ）
# ---------------------------------------------------------------------------
def frozen_path() -> Path:
    return raceday_dir() / "frozen_coefs.json"


def fit_coefs(ds, until: str, verbose: bool = True) -> dict:
    """until（YYYYMMDD）より前の平場（FIT_START〜）で、3b の係数と市場の γ・δ を推定する。"""
    end = pd.Timestamp(until)
    if verbose:
        print(f"[raceday] 3b の係数と γ・δ を推定中（{FIT_START} 〜 {end - pd.Timedelta(days=1):%Y-%m-%d} の平場。数分）...",
              flush=True)
    rr = ds.race_result
    terms = tilt.build_terms(ds)
    t = rr[["レースID", "血統登録番号", "レース日付", "馬番", "着順", "リステッド・重賞競走"]].copy()
    t["市場確率"] = experiment.market_probability(rr).to_numpy()
    t = t.merge(terms[["レースID", "血統登録番号"] + tilt.DAY_TERMS], on=["レースID", "血統登録番号"], how="left")
    d = pd.to_datetime(t["レース日付"])
    t = t.loc[(d >= pd.Timestamp(FIT_START)) & (d < end) & ~experiment.is_graded(t)]
    t["win"] = (pd.to_numeric(t["着順"], errors="coerce") == 1).astype(int)
    t = market._one_winner(t)
    fs, starts = market.race_slices(t)
    beta = market.fit_conditional_logit(tilt._design(fs, "市場確率", tilt.DAY_TERMS), starts, fs["win"].to_numpy())
    g, dl, n = market.fit_discount(t, "市場確率")
    return {"β": [float(b) for b in beta], "項": list(tilt.DAY_TERMS), "γ": g, "δ": dl, "推定レース数": int(len(starts) - 1),
            "期間": [FIT_START, f"{end - pd.Timedelta(days=1):%Y-%m-%d}"],
            "作成": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}


def load_or_fit_coefs(ds, until: str, refit: bool = False, verbose: bool = True) -> dict:
    """固定した係数があればそれを使う。無ければ until ごとに推定して保存（同じ until なら使い回す）。"""
    frozen = read_json(frozen_path())
    if frozen and not refit:
        if verbose:
            print(f"[raceday] 固定した係数を使います（{frozen_path().name}。推定期間 {frozen['期間'][0]}〜{frozen['期間'][1]}）")
        return {**frozen, "固定": True}
    path = raceday_dir() / "coefs" / f"coefs_{until}.json"
    saved = read_json(path)
    if saved and not refit:
        return saved
    c = fit_coefs(ds, until, verbose)
    write_json(path, c)
    return c


# ---------------------------------------------------------------------------
# 前の晩の準備
# ---------------------------------------------------------------------------
TARGET_COLUMNS = ["レースID", "レース日付", "競馬場コード", "競馬場名", "競走名", "リステッド・重賞競走", "芝・ダート区分",
                  "距離(m)", "発走時刻", "公式出走頭数", "馬番", "馬名表示", "血統登録番号", "脚質スコア", "着順"]


def style_scores(history: pd.DataFrame, targets: pd.DataFrame) -> pd.Series:
    """対象の馬の脚質スコア（過去の4角の位置の平均。検証の 3b と同じ作り方。その日より前のレースだけ）。"""
    day = pd.to_datetime(targets["レース日付"]).min()
    hist = preprocess.basic_clean(history.loc[pd.to_datetime(history["レース日付"]) < day])
    hist["_対象"] = False
    tgt = preprocess.clean_entries(predict.blank_results(targets))
    tgt["_対象"] = True
    df = pd.concat([hist, tgt], ignore_index=True)
    df = df.sort_values(["レース日付", "レースID", "馬番"], kind="mergesort").reset_index(drop=True)
    df = corner.add_running_style_features(corner.attach_corner_from_columns(df))
    t = df.loc[df["_対象"].astype(bool), ["レースID", "血統登録番号", "脚質スコア"]]
    return targets[["レースID", "血統登録番号"]].merge(t, how="left")["脚質スコア"].to_numpy()


def build_prep(ds, targets: pd.DataFrame, date: str, coefs: dict, source: str) -> dict:
    t = targets.copy()
    t["脚質スコア"] = style_scores(ds.race_result, t)
    t["着順"] = np.nan                                    # 結果は使わない（ドライランでも空にする）
    for c in TARGET_COLUMNS:
        if c not in t.columns:
            t[c] = np.nan
    races = t.drop_duplicates("レースID")
    return {"日付": date, "作成": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "出馬表": source,
            "係数": coefs, "対象": t[TARGET_COLUMNS].to_dict("records"),
            "レース": [{"レースID": str(r["レースID"]), "発走時刻": str(r["発走時刻"]), "競馬場名": r["競馬場名"],
                       "競走名": r["競走名"], "グレード": r["リステッド・重賞競走"], "芝ダ": r["芝・ダート区分"],
                       "距離": r["距離(m)"], "頭数": int((t["レースID"] == r["レースID"]).sum())}
                      for _, r in races.iterrows()]}


def prep_live(date: str, data_dir=None, refit: bool = False, verbose: bool = True) -> dict | None:
    raw = jvmap.load_raw(data_dir)
    day = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    entries = jvmap.prepare_entries(raw, from_date=day, to_date=day, graded_only=True)
    if entries.empty:
        print(f"{date} の重賞の出馬表がありません（先に `py -m src.jvlink fetch --option 1` で出馬表を取ってください）")
        return None
    if not entries["枠順確定"].all():
        print("【注意】馬番がまだそろっていないレースがあります（出走馬名表の段階）。金曜・土曜の出馬表のあとに、もう一度 prep を")
    ds = jvmap.build_dataset(data_dir)
    coefs = load_or_fit_coefs(ds, date, refit, verbose)
    p = build_prep(ds, entries, date, coefs, "出馬表（データ区分 1・2）")
    write_json(day_dir(date) / "prep.json", p)
    return p


def prep_replay(ds, date: str, refit: bool = False, verbose: bool = True) -> dict | None:
    """ドライラン用：過去のその日の重賞を、確定データの出走馬で（結果の列は使わない）。"""
    rr = ds.race_result
    d = pd.to_datetime(rr["レース日付"]) == pd.Timestamp(date)
    targets = rr.loc[d & experiment.is_graded(rr)]
    if targets.empty:
        print(f"{date} の重賞が確定データにありません")
        return None
    coefs = load_or_fit_coefs(ds, date, refit, verbose)
    p = build_prep(ds, predict.blank_results(targets), date, coefs, "確定データの出走馬（ドライラン）")
    write_json(day_dir(date, replay=True) / "prep.json", p)
    return p


def post_time(date: str, hhmm: str) -> datetime:
    s = str(hhmm).strip().zfill(4)
    return datetime(int(date[:4]), int(date[4:6]), int(date[6:]), int(s[:2]), int(s[2:]))


# ---------------------------------------------------------------------------
# 時計の確認
# ---------------------------------------------------------------------------
@dataclass
class Clock:
    pc_local: datetime
    now: datetime                    # 判定に使う日本時間（ネットの時刻が取れればそれで補正）
    offset_min: float | None         # ネットの時刻 − PC の時刻（分）
    warnings: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.warnings


def net_time_utc(url: str = "https://www.google.com", timeout: float = 5.0) -> datetime | None:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = r.headers.get("Date")
        return email.utils.parsedate_to_datetime(d).astimezone(timezone.utc) if d else None
    except Exception:
        return None


def check_clock(net=net_time_utc, pc_utc=None, pc_local=None) -> Clock:
    t0 = time.perf_counter()
    pc_utc = pc_utc or datetime.now(timezone.utc)
    pc_local = pc_local or datetime.now()
    jst_from_pc = pc_utc.astimezone(JST).replace(tzinfo=None)
    warnings = []
    server = net()
    offset = None
    if server is not None:
        offset = (server - pc_utc).total_seconds() / 60
        if abs(offset) >= CLOCK_TOLERANCE_MIN:
            warnings.append(f"PC の時計がインターネットの時刻より {offset:+.0f} 分ずれています"
                            f"（{abs(offset) / 60:.1f} 時間）。発走までの時間はインターネットの時刻で判定します。"
                            "Windows の「日付と時刻」で「時刻を自動的に設定する」→「今すぐ同期」を")
        now = server.astimezone(JST).replace(tzinfo=None) + timedelta(seconds=time.perf_counter() - t0)
    else:
        now = jst_from_pc
    if abs((pc_local - jst_from_pc).total_seconds()) >= CLOCK_TOLERANCE_MIN * 60:
        warnings.append("PC のタイムゾーンが日本（UTC+9）になっていません。Windows の「日付と時刻」でタイムゾーンを (UTC+09:00) 大阪、札幌、東京 に")
    return Clock(pc_local, now, offset, warnings)


def check_announce(clock: Clock, snap: dict | None, date: str) -> str | None:
    """速報オッズの発表時刻が、判定に使う時刻より5分以上未来なら警告（PC の時計が遅れている疑い）。"""
    if not snap or not snap.get("発表") or len(str(snap["発表"])) != 8:
        return None
    a = str(snap["発表"])
    try:
        ann = datetime(int(date[:4]), int(a[:2]), int(a[2:4]), int(a[4:6]), int(a[6:]))
    except ValueError:
        return None
    if (ann - clock.now).total_seconds() >= CLOCK_TOLERANCE_MIN * 60:
        return f"速報オッズの発表時刻 {ann:%H:%M} が、今の時刻 {clock.now:%H:%M} より先です（時計が遅れている疑い）"
    return None


# ---------------------------------------------------------------------------
# 当日の傾向・確率・買い目
# ---------------------------------------------------------------------------
def day_terms(race: pd.DataFrame, day_results: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """対象レースの馬ごとの 3b の項と、使えたレース（表示用）。day_results はその時点で届いていた当日の結果。"""
    tgt = preprocess.clean_entries(predict.blank_results(race))
    tgt["_対象"] = True
    parts = [tgt]
    if day_results is not None and not day_results.empty:
        h = preprocess.basic_clean(day_results.loc[~day_results["レースID"].isin(set(race["レースID"]))])
        h["_対象"] = False
        parts.insert(0, h)
    df = pd.concat(parts, ignore_index=True)
    df = df.sort_values(["レース日付", "レースID", "馬番"], kind="mergesort").reset_index(drop=True)
    style = df["脚質スコア"].copy() if "脚質スコア" in df.columns else None
    if "_4コーナー順位" not in df.columns:                  # 対象レースの行だけのとき（先に終わったレースが無い）
        df["_4コーナー順位"] = np.nan
    df = corner.attach_corner_from_columns(df)
    if style is not None:
        df["脚質スコア"] = style
    df = trackbias.add_track_bias_features(df, cutoff_min=CUTOFF_MIN, delay_min=DELAY_MIN)
    out = df.loc[df["_対象"].astype(bool)].sort_values("馬番")
    used = []
    if len(parts) > 1:
        r0 = race.iloc[0]
        start = trackbias.start_minutes(pd.Series([r0["発走時刻"]])).iloc[0]
        first = parts[0].groupby("レースID", sort=False).head(1)
        same = first.loc[(first["競馬場コード"].astype(str) == str(r0["競馬場コード"]))
                         & (first["芝・ダート区分"].astype(str) == str(r0["芝・ダート区分"]))]
        ok = trackbias.start_minutes(same["発走時刻"]) <= start - (CUTOFF_MIN + DELAY_MIN)
        used = sorted(f"{int(str(x)[-2:])}R" for x in same.loc[ok.to_numpy(), "レースID"])
        used = sorted(used, key=lambda s: int(s[:-1]))
    return out, used


ORDERED_KINDS = ("馬単", "3連単")                     # 着順のある券種


def _combo_text(kind: str, combo) -> str:
    """スマッピー・即PAT と同じ形：馬連・3連複は小さい順に「-」（6-8、2-8-10）、馬単・3連単は着順の順に「→」（10→11、3→8→2）。"""
    if kind in ORDERED_KINDS:
        return "→".join(str(int(x)) for x in combo)
    return "-".join(str(int(x)) for x in sorted(combo))


def sheet_text(s: str) -> str:
    """シートに文字のまま書く（先頭の ' は表示されない）。書き込みは USER_ENTERED なので、6-8 などが日付に化けないように。"""
    return "'" + s


def bet_text(b: dict) -> str:
    """保存した買い目の組番を、券種と馬番から作り直す（前の版で保存した "3-8-2" 形式の組番も正しく表示するため）。"""
    return _combo_text(b["券種"], b["馬番"]) if b.get("馬番") else str(b["組番"])


def compute_plan(race: pd.DataFrame, snap: dict, coefs: dict, day_results: pd.DataFrame | None,
                 results_ok: bool, debug: dict | None = None) -> dict:
    """1レースの F の買い目。race は prep の対象の行（1頭1行）、snap は速報オッズ（realodds.load_race_odds）。

    debug に dict を渡すと、途中の値（馬番・q・p・当日の傾向の項・組の確率・付け替える前の買い目）を入れる（v23 の照合用。
    買い目・戻り値は変わらない）。"""
    race = race.copy()
    race["馬番"] = pd.to_numeric(race["馬番"], errors="coerce")
    win = snap.get("単勝", {})
    race = race.loc[race["馬番"].isin(set(win))].sort_values("馬番")          # 単勝オッズの無い馬（取消など）は除く
    if len(race) < 4:
        raise ValueError(f"単勝オッズのある馬が {len(race)} 頭しかいません")
    race["公式出走頭数"] = len(race)
    posts = race["馬番"].astype(int).to_numpy()
    inv = 1.0 / np.array([win[int(x)] for x in posts])
    q = inv / inv.sum()
    used = []
    if results_ok:
        terms, used = day_terms(race, day_results)
        x = terms.set_index("馬番").reindex(posts)
        X = np.column_stack([np.log(np.clip(q, 1e-6, None))]
                            + [x[c].astype("float64").fillna(0).to_numpy() for c in coefs["項"]])
        u = X @ np.asarray(coefs["β"])
        e = np.exp(u - u.max())
        p = e / e.sum()
        mode = "当日の傾向を使った" if used else "当日の傾向：使えるレースがまだ無い（項は 0）"
        n_used = int(x["当日_使えたレース数"].fillna(0).max()) if "当日_使えたレース数" in x.columns else 0
    else:
        p = q
        mode = "市場だけ（当日の結果を取れなかったため自動で切り替え）"
        n_used = 0
    g, d = coefs["γ"], coefs["δ"]
    P = market.trifecta_tensor(p, g, d)
    Q = market.combo_probabilities(market.trifecta_tensor(q, g, d))
    k, m = plan_settings(coefs)
    if fill_on(coefs):                                       # v24：--fill on のときだけ F'（15点で予算が余ったときだけ入れ替える）
        from . import fill
        plan = fill.mixed_fill(P, Q, p, posts, margin=k, max_points=MAX_POINTS, lower=fill.load_lower_table())
    else:
        plan = bets.mixed(P, Q, p, posts, margin=k, max_points=MAX_POINTS)
    if debug is not None:
        debug.update({"馬番": posts.copy(), "q": q.copy(), "p": np.asarray(p, dtype="float64").copy(),
                      "項": terms.set_index("馬番").reindex(posts).reset_index() if results_ok else None,
                      "P": P, "Q": Q, "γ": g, "δ": d, "予測": plan.predicted,
                      "買い目": [(b.kind, tuple(int(x) for x in b.combo), int(b.stake)) for b in plan.bets]})
    # 目標を下げて選び直した場合（参考）。5万円の買い目より悪ければ、5万円の買い目でその目標に届く確率を使う（低い目標ほど低くならないように）
    reselect = {int(TARGET): plan.predicted}
    prev = plan.predicted
    for tg in HEAT_TARGETS[1:]:
        v = max(bets.mixed(P, Q, p, posts, target=tg, margin=k, max_points=MAX_POINTS).predicted,
                bets.predicted_success(plan, P, Q, posts, tg), prev)
        reselect[int(tg)] = v
        prev = v
    T = realodds.payout_tables({k: snap[k] for k in realodds.KIND_TYPES if k in snap}, posts)
    index = {int(x): i for i, x in enumerate(posts)}
    rows = []
    for b in plan.bets:
        ix = [index[x] for x in b.combo]
        qv = Q[b.kind][tuple(ix)] if b.kind in ("3連単", "3連複") else Q[b.kind][ix[0], ix[1]]
        est = market.estimated_payout(float(qv), b.kind)
        real = np.nan
        if T is not None:
            real = T[b.kind][tuple(ix)] if b.kind in ("3連単", "3連複") else T[b.kind][ix[0], ix[1]]
        real = float(real) if np.isfinite(real) else np.nan
        rows.append({"券種": b.kind, "組番": _combo_text(b.kind, b.combo), "馬番": list(b.combo), "金額": int(b.stake),
                     "推定配当": est, "本物のオッズ": real / 100 if np.isfinite(real) and real > 0 else None})
    rows.sort(key=lambda r: (SMAPPY_ORDER.index(r["券種"]), r["組番"]))
    moved = rebalance(rows, target=TARGET * m)
    short = [r for r in rows if r["届く"] is False]
    heat = current_heat(rows, P, Q, posts, T)
    return {"レースID": str(race["レースID"].iloc[0]), "確率の出し方": mode, "当日の結果を使えた": bool(results_ok),
            "使ったレース": used, "使ったレース数": n_used, "予測の達成確率": plan.predicted,
            "熱さ": heat, "熱さ（目標を下げて選び直した場合）": reselect,
            "例外を考えてもいい場面": bool(heat[int(TARGET)] < EXCEPTION_RATE), "k": k, "m": m,
            "買い目": rows, "点数": len(rows), "合計": int(sum(r["金額"] for r in rows)),
            "本物のオッズで確かめた": T is not None, "付け替え": moved,
            "届かない買い目": len(short), "足りない額の合計": int(sum(r["足りない額"] for r in short)),
            "オッズの発表": snap.get("発表", ""), "オッズの取得時刻": snap.get("取得時刻", ""),
            "オッズのデータ区分": snap.get("データ区分", ""), "オッズの出どころ": snap.get("出どころ", "速報"),
            "γ": g, "δ": d, "買い方": "F'（上限で余ったら入れ替え）" if fill_on(coefs) else "F",
            "入れ替え": _fill_note(plan)}


def fill_on(coefs: dict | None) -> bool:
    """v24：係数の設定の「入れ替え」（freeze --fill on・prep --fill on）。既定は off（今の F）。"""
    return bool((coefs or {}).get("入れ替え", False))


def _fill_note(plan) -> dict | None:
    f = getattr(plan, "fill", None)
    if not f or not f.get("入れ替え"):
        return None
    return {"F の余り": f["余り（F）"], "F の予測": f["予測（F）"],
            "外した": [f"{b.kind} {_combo_text(b.kind, b.combo)} {b.stake}円" for b in f["外した"]],
            "入れた": [f"{b.kind} {_combo_text(b.kind, b.combo)} {b.stake}円" for b in f["入れた"]]}


FINAL_MINUTES_RANGE = (5, 30)    # v19：最終の時刻（発走の何分前）に使える範囲


def final_minutes(coefs: dict | None) -> int:
    """v19：最終の買い目を作る時刻（発走の何分前）。係数の設定（固定・prep）から。無ければ今の既定 20 分。"""
    v = (coefs or {}).get("最終の分前")
    return int(v) if v not in (None, "") else FINAL_BEFORE


def check_final_minutes(v: int) -> int:
    v = int(v)
    if not FINAL_MINUTES_RANGE[0] <= v <= FINAL_MINUTES_RANGE[1] or v >= PROVISIONAL_BEFORE:
        raise SystemExit(f"最終の時刻は発走の {FINAL_MINUTES_RANGE[0]}〜{FINAL_MINUTES_RANGE[1]} 分前で指定してください: {v}")
    return v


def plan_settings(coefs: dict) -> tuple[float, float]:
    """最初の金額の余裕 k と付け替えの目標 m（係数の設定から。無ければ今の既定 k = 1.4・m = 1.00）。"""
    return float(coefs.get("k", MARGIN)), float(coefs.get("m", 1.0))


def current_heat(rows: list[dict], P: np.ndarray, Q: dict, posts: np.ndarray, T: dict | None) -> dict[int, float]:
    """今の買い目（付け替えたあとの金額）で、払戻が 5万・4万・3万円以上になる確率。

    当たったときの払戻は、本物のオッズがある組は本物のオッズで、無い組は推定配当で数える。
    同じ買い目で数えるので、必ず 5万 ≤ 4万 ≤ 3万 の順になる（v13 の直し。前は目標ごとに買い目を選び直していた）。
    """
    table = {}
    for kind in bets.KINDS:
        q = Q[kind]
        with np.errstate(divide="ignore", invalid="ignore"):
            est = np.where(q > 0, 100.0 * market.PAYOUT_RATE[kind] / q, np.nan)
        table[kind] = np.where(np.isfinite(T[kind]), T[kind], est) if T is not None else est
    plan = bets.Plan("今の買い目", [bets.Bet(r["券種"], tuple(int(x) for x in r["馬番"]), int(r["金額"])) for r in rows])
    return {int(tg): bets.predicted_success(plan, P, Q, posts, tg, odds=table) for tg in HEAT_TARGETS}


def stake_to_reach(odds: float, target: float = TARGET) -> int:
    """本物のオッズ（倍）で、当たったときに target に届く金額（100円単位で切り上げ）。"""
    return int(math.ceil(round(target / odds / 100, 6)) * 100)


def _check_row(r: dict) -> None:
    odds = r.get("本物のオッズ")
    if odds is None:
        r.update({"当たったときの払戻": None, "届く": None, "届く金額": None, "足りない額": 0})
        return
    need = stake_to_reach(odds)
    r.update({"当たったときの払戻": odds * r["金額"], "届く": bool(odds * r["金額"] >= TARGET - 1e-6),
              "届く金額": need, "足りない額": max(need - r["金額"], 0)})


def rebalance(rows: list[dict], target: float = TARGET) -> dict:
    """本物のオッズで 5万円に届かない買い目を、予算の中で付け替える（v11 の当日の運用ルール。F の選び方は変えない）。

    - 届かない買い目を、届く金額（100円単位で切り上げ）まで増やす。足りない額の小さい買い目から
    - 増やす分は、ほかの買い目から 100円ずつ回す。回せるのは「減らしたあとも本物のオッズで 5万円以上」の買い目だけで、
      余裕（本物のオッズでの払戻 − 5万円）が一番大きい買い目から。100円未満にはしない
    - 合計・点数は変えない。回しきれなければ回せる分だけ（残りは警告）。本物のオッズが無い買い目は対象にしない
    rows は書き換える（元の金額・付け替え の列を足す）。戻り値: {"点数": 金額が変わった買い目の数, "回した金額": 増やした額の合計}
    target：増やすときの目標と、回すときに保つ額（既定 5万円。v12 の試算で 5万円 × m に変える。「届く」の表示は 5万円のまま）
    """
    for r in rows:
        r["元の金額"] = r["金額"]
    has = [r for r in rows if r.get("本物のオッズ")]
    shorts = sorted([r for r in has if r["本物のオッズ"] * r["金額"] < target - 1e-6],
                    key=lambda r: stake_to_reach(r["本物のオッズ"], target) - r["金額"])
    for s in shorts:
        need = stake_to_reach(s["本物のオッズ"], target)
        while s["金額"] < need:
            donors = [r for r in has if r is not s and r["金額"] - 100 >= max(100, stake_to_reach(r["本物のオッズ"], target))]
            if not donors:
                break
            d = max(donors, key=lambda r: r["本物のオッズ"] * r["金額"] - target)
            d["金額"] -= 100
            s["金額"] += 100
    for r in rows:
        r["付け替え"] = r["金額"] - r["元の金額"]
        _check_row(r)
    return {"点数": sum(1 for r in rows if r["付け替え"]), "回した金額": int(sum(r["付け替え"] for r in rows if r["付け替え"] > 0))}


# ---------------------------------------------------------------------------
# 1回の実行（当日・ドライラン共通）
# ---------------------------------------------------------------------------
def load_rt_results(rt_dir) -> dict:
    """0B12 を追記した RA.csv・SE.csv を読む。

    fetch_rt_results の CSV には、ふだんの fetch の CSV にある "_seq"（取得した順）の列が無い（v10 の最初の版）。
    無ければ**ファイルの行の順**で振る（追記した順＝取得した順なので、同じ版が何回も追記されていても、後の行が新しい）。
    これからの書き出しも今のまま（列を変えると、すでに書いた CSV に追記できなくなるため）。
    """
    raw = jvmap.load_raw(rt_dir, record_types=("RA", "SE"))
    for df in raw.values():
        if "_seq" not in df.columns:
            df.insert(0, "_seq", np.arange(len(df)).astype(str))
    return raw


RESULTS_TIMEOUT = 60             # 0B12 の取り込みの時間の上限（秒）
ODDS_TIMEOUT = 30                # 0B30
ODDS31_TIMEOUT = 20              # 予備の 0B31
MAX_SAME_ERRORS = 3              # 同じエラーがこの回数続いたら、残りのレースは試さない
STALE_ODDS_MIN = 15              # この回にオッズが取れなかったとき、これより古いオッズでは買い目を作らない（分）
RUN_LIMIT_SEC = 300              # 1回の実行の上限（秒）。スリープ明けで止まった回も、これを過ぎたらすぐ終わる
NET_WAIT_SEC = 60                # ネットにつながっていないとき、つながるまで待つ上限（秒）
GAP_WARN_MIN = 15                # 前回の実行からこれ以上空いていたら「止まっていた可能性」
SCHEDULE_START = "0900"          # 当日の10分おきの実行の始まり（止まっていた可能性は、これ以降の間隔だけで見る）
SHEET_TIMEZONE = "Asia/Tokyo"     # 「最終更新から ○分」の NOW() のため、シート（ファイル）のタイムゾーンをこれにする
STALE_SHEET_MIN = 15             # シートの「最終更新から ○分」がこれを超えたら赤
JOIN_MARGIN = 5                  # 時間の上限のあと、スレッドの終わりを待つ余白（秒）


def call_with_timeout(fn, timeout: float):
    """fn を別のスレッドで動かし、timeout 秒で待つのをやめる（JV-Link の呼び出しが戻らなくても、この回は先に進む）。

    戻り値: (終わったか, 戻り値)。終わらなかったスレッドは捨てる（daemon なので、実行の終わりに一緒に終わる）。
    """
    import threading
    box: dict = {}

    def run():
        try:
            try:
                import pythoncom                            # Windows：このスレッドで COM を使えるように
                pythoncom.CoInitialize()
            except ImportError:
                pass
            box["r"] = fn()
        except BaseException as e:                         # noqa: BLE001  呼び出し元でそのまま投げ直す
            box["e"] = e
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        return False, None
    if "e" in box:
        raise box["e"]
    return True, box.get("r")


def day_results_from_raw(raw: dict, date: str) -> pd.DataFrame:
    """速報（0B12）の RA・SE から、その日の着順が確定したレース（データ区分 5〜7）の馬の行。払戻（HR）は使わない。"""
    races = jvmap.prepare_races(raw["RA"])
    races = races.loc[pd.to_datetime(races["レース日付"]) == pd.Timestamp(date)]
    if races.empty:
        return pd.DataFrame()
    return jvmap.prepare_horses(raw["SE"], races)


class LiveSource:
    """当日：JV-Link の速報（0B12 その日の結果・0B30 全券種のオッズ）。"""

    replay = False

    def __init__(self, date: str, data_dir=None, client_factory=None, struct_module=None, log=print):
        self.date, self.data_dir, self.log = date, data_dir, log
        self.client_factory = client_factory
        self.struct_module = struct_module
        self.rt_dir = day_dir(date) / "rt_results"
        self.odds_dir = realodds.odds.odds_dir(data_dir) / "rt" / date
        self.timing: dict = {}

    def _client(self):
        return self.client_factory() if self.client_factory else None

    def fetch_results(self, now: datetime) -> tuple[pd.DataFrame | None, bool, str]:
        """0B12（その日の結果）。時間の上限（RESULTS_TIMEOUT 秒）で打ち切り、取れた分だけで進める。取れなければ市場だけ。"""
        from . import jvlink
        t0 = time.perf_counter()
        if not getattr(self, "network_ok", True):
            self.timing["結果の取得（秒）"] = 0.0
            return None, False, "ネットにつながっていないので 0B12 を取らなかった（市場だけ）"
        deadline = time.time() + RESULTS_TIMEOUT

        def get(keys=None):
            return jvlink.fetch_rt_results(self.date, self.rt_dir, client=self._client(), struct_module=self.struct_module,
                                           keys=keys, log=self.log, deadline=deadline, max_same_errors=MAX_SAME_ERRORS)
        try:
            done, counts = call_with_timeout(get, RESULTS_TIMEOUT + JOIN_MARGIN)
            if not done:
                raise TimeoutError(f"0B12 が {RESULTS_TIMEOUT} 秒で終わらなかった（打ち切り）")
            codes = counts.get("エラーコード", [])
            comm = any(-499 <= c <= -400 for c in codes)
            if any("JVRTOpen" in e for e in counts["エラー"]) and not comm and not counts.get("打ち切り") \
                    and time.time() < deadline:
                # 開催日単位のキーで読めなかったときの予備：その日の全レースをレース単位のキーで
                # （通信のエラー -4xx のときはしない。v14：11/14 はここで全36レースが -413 になり長く止まった）
                keys = [k for k, _ in jvlink.race_keys_for_date(self.date, self.data_dir, graded_only=False)]
                if keys:
                    done, counts = call_with_timeout(lambda: get(keys), max(deadline - time.time(), 1) + JOIN_MARGIN)
                    if not done:
                        raise TimeoutError(f"0B12 が {RESULTS_TIMEOUT} 秒で終わらなかった（打ち切り）")
            ok = not counts["エラー"] and not counts.get("打ち切り")
            msg = (f"0B12: {sum(counts['レコード'].values())} レコード" + (f"、エラー {counts['エラー'][:3]}" if counts["エラー"] else "")
                   + (f"（ほか {len(counts['エラー']) - 3} 件）" if len(counts["エラー"]) > 3 else "")
                   + (f"、データなし {counts['データなし']}" if counts["データなし"] else "")
                   + (f"、打ち切り（{counts['打ち切り']}）" if counts.get("打ち切り") else ""))
        except Exception as e:                                 # 取り込みが失敗しても止めない（市場だけに切り替える）
            ok, msg = False, f"0B12 の取り込みに失敗: {type(e).__name__}: {e}"
        self.timing["結果の取得（秒）"] = round(time.perf_counter() - t0, 1)
        day = None
        if ok and (self.rt_dir / "RA.csv").exists() and (self.rt_dir / "SE.csv").exists():
            try:
                day = day_results_from_raw(load_rt_results(self.rt_dir), self.date)
            except Exception as e:
                ok, msg = False, msg + f" / 結果の変換に失敗: {type(e).__name__}: {e}"
        if day is not None and not day.empty:
            self._first_seen(day, now)
        return day, ok, msg

    def _first_seen(self, day: pd.DataFrame, now: datetime) -> None:
        path = day_dir(self.date) / "result_times.csv"
        seen = set(pd.read_csv(path, dtype=str, encoding="utf-8-sig")["レースID"]) if path.exists() else set()
        rows = []
        for rid, g in day.groupby("レースID", sort=False):
            if str(rid) in seen:
                continue
            post = post_time(self.date, g["発走時刻"].iloc[0])
            rows.append({"レースID": str(rid), "発走時刻": post.strftime("%H:%M"), "初めて取れた時刻": now.strftime("%H:%M:%S"),
                         "発走からの分": round((now - post).total_seconds() / 60, 1),
                         "SEデータ区分": str(g["_SEデータ区分"].iloc[0]) if "_SEデータ区分" in g.columns else ""})
        append_csv(path, rows)

    def fetch_odds(self, race_keys: list[str], now: datetime) -> str:
        """0B30（全券種）。取れなかった（エラー・データなし・失敗・時間の上限）ときは 0B31（単複枠）で単勝だけでも取る。"""
        from . import jvlink
        t0 = time.perf_counter()
        self.fallback = False
        self.got_odds = False
        if not getattr(self, "network_ok", True):
            self.timing["オッズの取得（秒）"] = 0.0
            return "ネットにつながっていないので 0B30 を取らなかった"
        ok = False

        def get(spec, limit):
            deadline = time.time() + limit
            return call_with_timeout(lambda: jvlink.fetch_rt_odds(race_keys, dataspec=spec, out_dir=self.data_dir, date=self.date,
                                                                  client=self._client(), log=self.log, deadline=deadline,
                                                                  max_same_errors=MAX_SAME_ERRORS), limit + JOIN_MARGIN)
        try:
            done, c = get("0B30", ODDS_TIMEOUT)
            if not done:
                raise TimeoutError(f"0B30 が {ODDS_TIMEOUT} 秒で終わらなかった（打ち切り）")
            msg = f"0B30: {c['レース']} レース・{c['レコード']} レコード（データなし {c['データなし']}・エラー {c['エラー']}）" + \
                (f"、打ち切り（{c['打ち切り']}）" if c.get("打ち切り") else "")
            ok = c["エラー"] == 0 and c["データなし"] == 0 and c["レース"] > 0
            self.got_odds = c["レース"] > 0 and c["レコード"] > 0
        except Exception as e:
            msg = f"0B30 の取り込みに失敗: {type(e).__name__}: {e}"
        if not ok and race_keys:
            try:
                done, c = get("0B31", ODDS31_TIMEOUT)
                if not done:
                    raise TimeoutError(f"0B31 が {ODDS31_TIMEOUT} 秒で終わらなかった（打ち切り）")
                msg += f" / 予備 0B31（単勝）: {c['レース']} レース（データなし {c['データなし']}・エラー {c['エラー']}）"
                self.fallback = c["レース"] > 0 and c["レコード"] > 0
                self.got_odds = self.got_odds or self.fallback
            except Exception as e:
                msg += f" / 予備 0B31 も失敗: {type(e).__name__}: {e}"
        self.timing["オッズの取得（秒）"] = round(time.perf_counter() - t0, 1)
        return msg

    def odds(self, race_id: str, now: datetime) -> dict | None:
        snap = realodds.load_race_odds(self.odds_dir, race_id)
        if not snap:
            return None
        if not getattr(self, "got_odds", True):
            # この回はオッズが取れなかった。保存してある古いオッズ（STALE_ODDS_MIN 分より前）では買い目を作らない（v14）
            try:
                age = (now - datetime.strptime(snap.get("取得時刻", ""), "%Y-%m-%d %H:%M:%S")).total_seconds() / 60
            except ValueError:
                age = None
            if age is None or age > STALE_ODDS_MIN:
                self.stale = f"この回はオッズが取れず、保存してあるオッズが古い（{snap.get('取得時刻', '')[11:16]} 取得）"
                return None
        if getattr(self, "fallback", False):
            # 0B30 が取れず 0B31 の単勝で作る。ほかの券種の古いオッズでは確かめない（古い値で「届く」と出さないため）
            for k in realodds.KIND_TYPES:
                snap.pop(k, None)
            snap["出どころ"] = "速報（0B31・単勝だけ。0B30 が取れなかったので予備）"
        else:
            snap["出どころ"] = "速報（0B30）"
        return snap


class ReplaySource:
    """ドライラン：その日の確定データ（結果は発走の delay 分後に届いたとみなす）と、保存した速報オッズ（無ければ確定オッズ）。"""

    replay = True

    def __init__(self, ds, date: str, data_dir=None, delay_min: float = DELAY_MIN):
        self.date, self.delay = date, delay_min
        rr = ds.race_result
        self.day = rr.loc[pd.to_datetime(rr["レース日付"]) == pd.Timestamp(date)]
        self.rt_odds = realodds.odds.odds_dir(data_dir) / "rt" / date
        self.final_odds = realodds.odds.odds_dir(data_dir)
        self.timing: dict = {}

    def fetch_results(self, now: datetime):
        if self.day.empty:
            return self.day, True, "確定データ：その日のレースなし"
        start = trackbias.start_minutes(self.day["発走時刻"])
        cut = now.hour * 60 + now.minute - self.delay
        got = self.day.loc[(start <= cut).to_numpy()]
        return got, True, f"確定データから {got['レースID'].nunique()} レース（発走の{self.delay:.0f}分後に届いたとみなす）"

    def fetch_odds(self, race_keys, now):
        return "保存したオッズを使う"

    def odds(self, race_id: str, now: datetime) -> dict | None:
        before = now.strftime("%Y-%m-%d %H:%M:%S")
        snap = realodds.load_race_odds(self.rt_odds, race_id, before=before) if self.rt_odds.exists() else None
        if snap:
            snap["出どころ"] = "保存した速報（rt-odds）"
            return snap
        snap = realodds.load_race_odds(self.final_odds, race_id, final_only=True, require_win=False)
        if snap and "単勝" in snap:
            snap["出どころ"] = "確定オッズで代用（その時点の速報が無い）"
            return snap
        # 確定オッズの単勝（O1）も無い：成績の確定単勝オッズ（SE）で代用する（ほかの券種の確定オッズがあれば確かめに使う）
        r = self.day.loc[self.day["レースID"].astype(str) == str(race_id)]
        o = pd.to_numeric(r["単勝オッズ"], errors="coerce")
        win = {int(p): float(v) for p, v in zip(pd.to_numeric(r["馬番"], errors="coerce"), o) if pd.notna(p) and v > 0}
        if not win:
            return None
        snap = {**(snap or {}), "単勝": win, "発表": "", "取得時刻": "", "データ区分": "",
                "出どころ": "成績の確定単勝オッズ（SE）で代用（O1 の保存が無い）"}
        return snap


def stage_of(now: datetime, post: datetime, final_before: int = FINAL_BEFORE) -> str:
    m = (post - now).total_seconds() / 60
    if m <= 0:
        return "発走後"
    if m <= final_before:
        return "final"
    if m <= PROVISIONAL_BEFORE:
        return "provisional"
    return "latest"


def run_once(prep: dict, source, now: datetime, clock: Clock | None = None, replay: bool = False,
             log=print) -> list[dict]:
    """1回分：取り込み → レースごとに買い目 → 保存（latest / provisional / final）。ログの行を返す。"""
    date = prep["日付"]
    ddir = day_dir(date, replay)
    t0 = time.perf_counter()
    targets = pd.DataFrame(prep["対象"])
    targets["レースID"] = targets["レースID"].astype(str)
    races = prep["レース"]
    fb = final_minutes(prep.get("係数"))
    pending = [r for r in races if not (ddir / r["レースID"] / "final.json").exists()
               and post_time(date, r["発走時刻"]) > now]
    logs = []
    if not pending:
        log("[raceday] 最終の買い目が全部そろっているか、発走後です。何もしません")
    day_results, results_ok, msg_r = source.fetch_results(now) if pending else (None, True, "")
    keys = [rt_key(date, r["レースID"]) for r in pending]
    msg_o = source.fetch_odds(keys, now) if pending else ""
    for r in races:
        rid = r["レースID"]
        post = post_time(date, r["発走時刻"])
        stage = stage_of(now, post, fb)
        rdir = ddir / rid
        row = {"実行時刻": now.strftime("%Y-%m-%d %H:%M:%S"), "PCの時刻": (clock.pc_local if clock else now).strftime("%H:%M:%S"),
               "時計のずれ（分）": None if not clock or clock.offset_min is None else round(clock.offset_min, 2),
               "レースID": rid, "発走": post.strftime("%H:%M"), "分前": round((post - now).total_seconds() / 60, 1),
               "段階": STAGE_LABELS.get(stage, stage), "結果": msg_r, "オッズ": msg_o, **source.timing}
        if (rdir / "final.json").exists():
            row["結果の要約"] = "最終の買い目は保存済み（更新しない）"
            logs.append(row)
            continue
        if stage == "発走後":
            last = read_json(rdir / "latest.json")
            if last:
                row["結果の要約"] = f"発走後。最終の買い目は作れなかった（{last['作成時刻'][11:16]} の買い目が残っています）"
            elif (rdir / "backup.json").exists():
                row["結果の要約"] = "発走後。当日の買い目は一度も作れなかった（予備の買い目を表示）"
            else:
                row["結果の要約"] = "発走後。買い目なし（一度も作れなかった）"
            logs.append(row)
            continue
        snap = source.odds(rid, now)
        warn = check_announce(clock, snap, date) if clock else None
        if warn:
            clock.warnings.append(warn)
        if not snap:
            why = getattr(source, "stale", "") or "発売前・取得の失敗"
            row["結果の要約"] = f"単勝オッズが無い（{why}）。前回の買い目のまま"
            logs.append(row)
            continue
        try:
            plan = compute_plan(targets.loc[targets["レースID"] == rid], snap, prep["係数"], day_results, results_ok)
        except Exception as e:                              # そのレースだけ失敗。前回の買い目は残る
            row["結果の要約"] = f"買い目の計算に失敗: {type(e).__name__}: {e}"
            logs.append(row)
            continue
        plan.update({"作成時刻": now.strftime("%Y-%m-%d %H:%M:%S"), "発走": post.strftime("%H:%M"),
                     "分前": row["分前"], "段階": STAGE_LABELS[stage], "レース": r,
                     "時計の警告": list(clock.warnings) if clock else []})
        write_json(rdir / "latest.json", plan)
        if stage in ("provisional", "final") and not (rdir / "provisional.json").exists():
            write_json(rdir / "provisional.json", plan)
        if stage == "final":
            write_json(rdir / "final.json", plan)
        row.update({"結果の要約": f"{plan['点数']}点 {plan['合計']:,}円 予測 {plan['予測の達成確率']:.1%}",
                    "確率の出し方": plan["確率の出し方"], "使ったレース": "・".join(plan["使ったレース"]),
                    "オッズの発表": plan["オッズの発表"], "オッズの取得時刻": plan["オッズの取得時刻"],
                    "届かない買い目": plan["届かない買い目"]})
        logs.append(row)
    for row in logs:
        row["処理時間（秒）"] = round(time.perf_counter() - t0, 1)
        row["時計の警告"] = " / ".join(clock.warnings) if clock else ""
    append_csv(ddir / "log.csv", logs)
    return logs


def rt_key(date: str, race_id: str) -> str:
    """12桁のレースID（年4 場2 回2 日2 R2）と日付 → JVRTOpen のキー（年月日8 場2 回2 日2 R2）。"""
    return str(date) + str(race_id)[4:]


# ---------------------------------------------------------------------------
# シート
# ---------------------------------------------------------------------------
def _yen(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:,.0f}"


def _plan_rows(cur: dict) -> list[list]:
    """1つの買い目（F の形）をシートの行に。付け替えた金額を正として並べ、元の金額も添える。"""
    rows: list[list] = []
    mark = "  ← 例外を考えてもいい場面（ふだんの半分の 6% 未満）" if cur["例外を考えてもいい場面"] else ""
    now50 = (cur.get("熱さ") or {}).get(int(TARGET), (cur.get("熱さ") or {}).get(str(int(TARGET))))
    now_txt = f"／今の買い目（付け替えたあと）{now50:.1%}" if now50 is not None else ""
    rows.append(["予測の達成確率（5万円以上）", f"選んだとき {cur['予測の達成確率']:.1%}{now_txt}{mark}"])
    used = "・".join(cur["使ったレース"]) if cur["使ったレース"] else "なし"
    rows.append(["当日の傾向", cur["確率の出し方"], f"使ったレース: {used}"])
    ann = cur["オッズの発表"]
    ann = f"{ann[4:6]}:{ann[6:]} 発表" if len(str(ann)) == 8 else "発表時刻なし"
    got = f"{cur['オッズの取得時刻'][11:19]} 取得・" if cur["オッズの取得時刻"] else ""
    rows.append(["オッズ", f"{ann}（{got}{cur['オッズの出どころ']}）"])
    moved = cur.get("付け替え") or {}
    if moved.get("点数"):
        rows.append(["付け替え", f"本物のオッズで付け替えた（{moved['点数']}点・{moved['回した金額']:,}円）。合計・点数は変えていない"])
    rows.append(["券種", "組番", "金額", "推定配当（100円）", "本物のオッズ（倍）", "当たったときの払戻", "確認", "付け替え"])
    for b in cur["買い目"]:
        ok = "" if b["届く"] is None else ("OK" if b["届く"] else f"届かない → {b['届く金額']:,}円で届く（+{b['足りない額']:,}円）")
        orig = b.get("元の金額", b["金額"])
        note = f"元 {orig:,}円 → {b['金額']:,}円" if orig != b["金額"] else ""
        rows.append([b["券種"], sheet_text(bet_text(b)), b["金額"], _yen(b["推定配当"]),
                     "" if b["本物のオッズ"] is None else f"{b['本物のオッズ']:.1f}", _yen(b["当たったときの払戻"]), ok, note])
    rows.append(["合計", f"{cur['点数']}点", cur["合計"]])
    if not cur["本物のオッズで確かめた"]:
        rows.append(["確認", "本物のオッズ（馬連・馬単・3連複・3連単）が取れず、届くかを確かめられなかった"])
    elif cur["届かない買い目"]:
        rows.append(["警告", f"本物のオッズで5万円に届かない買い目が {cur['届かない買い目']} 点（予算の中で回しきれなかった）。"
                             f"全部届かせるには あと +{cur['足りない額の合計']:,}円（予算 12,000円を超えるので、買い足すかは自分で判断）"])
    heat = cur["熱さ"]
    rows.append(["熱さ（参考）", "今の買い目で払戻が " + " / ".join(f"{int(k) // 10000}万円以上 {v:.1%}" for k, v in heat.items())])
    re = cur.get("熱さ（目標を下げて選び直した場合）")
    if re:
        rows.append(["", "目標を下げて選び直した場合 " + " / ".join(f"{int(k) // 10000}万円 {v:.1%}" for k, v in re.items())])
    return rows


def _backup_rows(bk: dict) -> list[list]:
    rows = [["予備の買い目", f"予備（{bk['作り方']}・{bk['作成'][5:16]} 作成）。当日の買い目を一度も作れなかったので、これを表示しています"]]
    if bk.get("買い目"):
        rows += _plan_rows(bk["買い目"])
    elif bk.get("BOX"):
        box = "・".join(str(x) for x in bk["BOX"])
        rows.append(["券種", "組番", "金額"])
        rows.append(["3連単", sheet_text(f"BOX {box}"), 12_000])
        rows.append(["合計", "120点（6頭BOX・1点100円）", 12_000])
    return rows


def render_sheet(prep: dict, replay: bool = False, clock: Clock | None = None) -> list[list]:
    date = prep["日付"]
    ddir = day_dir(date, replay)
    now_dt = clock.now if clock else datetime.now()
    now = now_dt.strftime("%Y-%m-%d %H:%M:%S")
    k, m = plan_settings(prep.get("係数", {}))
    fb = final_minutes(prep.get("係数"))
    rows: list[list] = [[f"当日の買い目（F）{'【ドライラン】' if replay else ''}", sheet_text(f"{date[:4]}-{date[4:6]}-{date[6:]}"),
                         f"最終更新 {now}", f"k = {k:.1f}・m = {m:.2f}", "お金は賭けない記録（練習）。有馬記念は同じ仕組みで買う"]]
    # v14：シートを開いたときにシートの側で計算する「最終更新から ○分」（PC が止まっていても分かる）。B2 の分が 15 を超えたら赤
    rows.append([f'=IF(B2>{STALE_SHEET_MIN},"!!!!! 最終更新から "&B2&" 分（{STALE_SHEET_MIN}分を超えた：PC が止まっている可能性） !!!!!",'
                 f'"最終更新から "&B2&" 分")',
                 f"=ROUND(TO_PURE_NUMBER(NOW()-DATE({now_dt.year},{now_dt.month},{now_dt.day})"
                 f"-TIME({now_dt.hour},{now_dt.minute},{now_dt.second}))*1440)",
                 "← 最終更新から何分たったか（シートを開いた時刻で、シートが計算）"])
    if clock and clock.warnings:
        for w in clock.warnings:
            rows.append(["!!!!! 時計の警告など !!!!!", w])
    gaps = read_json(ddir / "gaps.json") or []
    if gaps:
        rows.append(["PC が止まっていた可能性", " / ".join(f"{g['から']}〜{g['まで']}" for g in gaps)])
    for r in prep["レース"]:
        rid = r["レースID"]
        st = {s: read_json(ddir / rid / f"{s}.json") for s in STAGES}
        backup = read_json(ddir / rid / "backup.json")
        cur = st["final"] or st["latest"]
        post = post_time(date, r["発走時刻"])
        rows.append([])
        head = f"■ {r['競馬場名']}{int(rid[-2:])}R {r['競走名']}（{r['グレード']}）"
        if cur is None:
            if now_dt >= post - timedelta(minutes=fb) and backup:
                rows.append([head, f"発走 {post:%H:%M}", "状態: 当日の買い目は一度も作れなかった → 予備を表示"])
                rows += _backup_rows(backup)
            else:
                late = now_dt >= post
                state = "買い目なし（発走後。一度も作れなかった）" if late else "まだ買い目なし（発売前・オッズ待ち）"
                extra = "予備あり（最終の時刻までに作れなければ表示）" if backup else "予備なし"
                rows.append([head, f"発走 {post:%H:%M}", f"状態: {state}", extra])
            continue
        if st["final"]:
            state = "最終（これ以降は更新しない）"
        elif now_dt >= post - timedelta(minutes=fb):
            state = f"{cur['段階']}（最終の買い目を作れていない。{cur['作成時刻'][11:16]} の買い目のまま）"
        else:
            state = f"{cur['段階']}（最終は発走{fb}分前）"
        rows.append([head, f"発走 {cur['発走']}", f"状態: {state}", f"作成 {cur['作成時刻'][11:16]}（発走 {cur['分前']:.0f} 分前）"])
        rows += _plan_rows(cur)
        if st["provisional"] and st["provisional"]["作成時刻"] != cur["作成時刻"]:
            pv = st["provisional"]
            rows.append([f"仮の買い目（{pv['作成時刻'][11:16]}）",
                         sheet_text(" / ".join(f"{b['券種']} {bet_text(b)} {b['金額']:,}円" for b in pv["買い目"])),
                         f"{pv['点数']}点 {pv['合計']:,}円 予測 {pv['予測の達成確率']:.1%}"])
    return rows


def write_sheet(prep: dict, replay: bool = False, clock: Clock | None = None, settings=None, ws=None) -> str:
    from . import sheets
    values = render_sheet(prep, replay, clock)
    title = REPLAY_SHEET_TITLE if replay else SHEET_TITLE
    if ws is None:
        settings = settings or sheets.load_settings()
        ws = sheets.open_or_add_worksheet(settings, title)
    try:
        sheets.ensure_timezone(ws, SHEET_TIMEZONE)        # v15：シートのタイムゾーンが東京でないと NOW() が 9時間ずれる
    except Exception:
        pass
    sheets.write_grid(ws, values)
    try:
        sheets.ensure_red_rule(ws, "A2:E2", f"=$B$2>{STALE_SHEET_MIN}")
    except Exception:
        pass                                              # 色付けに失敗しても、文字の警告は出ている
    return title


# ---------------------------------------------------------------------------
# v16 スマホ用タブ「スマホ」：発走20分前に開くのはこのタブだけ。3列（✓・券種と組番・金額）
#
# - 重賞ごとに決まった行の枠（MOBILE_BLOCK 行）を発走順に並べる。行の位置がずれないので、チェックが他のレースに移らない
# - 最終を一度書いた枠には、その後は値も書式も書かない（チェックを消さない）。発走後は行を隠して1行にたたむ（書式だけ）
# - 値の書き込み1回・書式1回にまとめる（日付が変わった最初の回だけ、赤の条件付き書式の確認が1回増える）
# - 当日の計算・保存する JSON には触らない。シートに書けなくても買い目の保存は終わっている（update の作りのまま）
# ---------------------------------------------------------------------------
MOBILE_SHEET_TITLE = "スマホ"
MOBILE_REPLAY_SHEET_TITLE = "スマホ（再現）"
MOBILE_SAMPLE_SHEET_TITLE = "スマホ（見本）"
RESULTS_SHEET_TITLE = "成績"
MOBILE_COLS = 3
MOBILE_TOP = 3                      # 上の3行：日付 / 最終更新から○分 / 使い方の一言
MOBILE_BLOCK = 24                   # 1レースの枠（題・状態・警告3・買い目15・合計・確率・空き）
MOBILE_WARN_MAX = 3
MOBILE_WIDTHS = (34, 214, 86)       # 列の幅（ピクセル）。合計 334：スマホの縦の画面に収まる
MOBILE_FONT = {"title": 13, "state": 18, "warn": 13, "bet": 16, "total": 15, "prob": 11, "top": 14, "help": 10}
# v17：広い面を濃い色で塗らない。薄い背景＋濃い文字（背景, 文字）。色だけに頼らず、状態は必ず言葉でも書いてある
MOBILE_COLORS = {"最終": ((0.86, 0.94, 0.88), (0.09, 0.28, 0.18)), "仮": ((0.99, 0.95, 0.80), (0.42, 0.32, 0.00)),
                 "途中": ((0.92, 0.93, 0.92), (0.27, 0.32, 0.29)), "待ち": ((0.92, 0.93, 0.92), (0.27, 0.32, 0.29)),
                 "予備": ((0.99, 0.90, 0.82), (0.48, 0.24, 0.03)), "なし": ((0.98, 0.91, 0.90), (0.55, 0.11, 0.09))}
MOBILE_WARN_COLORS = ((0.98, 0.91, 0.90), (0.55, 0.11, 0.09))
MOBILE_MARK = {"最終": "✓ "}
_WEEKDAYS = "月火水木金土日"


def _rgb(c) -> dict:
    return {"red": c[0], "green": c[1], "blue": c[2]}


def mobile_view(race: dict, date: str, st: dict, backup: dict | None, now: datetime,
                warnings: list[str] | tuple = (), final_before: int = FINAL_BEFORE) -> dict:
    """1レース分の表示の中身（状態・警告・買い目）。保存した JSON を読むだけ（作り直さない）。"""
    rid = race["レースID"]
    post = post_time(date, race["発走時刻"])
    final_at = post - timedelta(minutes=final_before)
    head = f"{race['競馬場名']}{int(rid[-2:])}R {race['競走名']}（{race['グレード']}）発走 {post:%H:%M}"
    cur = st.get("final") or st.get("latest")
    plan, box = None, None
    if st.get("final"):
        plan, kind, state = cur, "最終", f"最終 {cur['作成時刻'][11:16]} 作成。この通りに買う"
    elif cur is not None:
        plan = cur
        if now >= final_at:
            kind, state = "なし", f"最終を作れていない（{cur['作成時刻'][11:16]} の{cur['段階']}の買い目のまま）"
        elif cur.get("段階") == STAGE_LABELS["provisional"]:
            kind, state = "仮", f"仮。最終は {final_at:%H:%M}"
        else:
            kind, state = "途中", f"途中（{cur['作成時刻'][11:16]} 作成）。最終は {final_at:%H:%M}"
    elif backup and now >= final_at:
        kind, state = "予備", "予備。当日のオッズが取れていない"
        plan, box = backup.get("買い目"), backup.get("BOX")
    elif now >= post:
        kind, state = "なし", "買い目なし（一度も作れなかった）"
    elif now >= post - timedelta(minutes=PROVISIONAL_BEFORE):
        kind, state = "なし", "まだ買い目なし（オッズが取れていない）" + ("。予備あり" if backup else "")
    else:
        kind, state = "待ち", "まだ買い目なし（発売前・オッズ待ち）"
    warns = []
    if warnings:
        warns.append("時計・ネット: " + " / ".join(warnings))
    if plan:
        if not plan.get("本物のオッズで確かめた", True):
            warns.append("本物のオッズが取れず、5万円に届くか確かめていない")
        elif plan.get("届かない買い目"):
            warns.append(f"5万円に届かない買い目 {plan['届かない買い目']}点。全部届かせるには あと +{plan.get('足りない額の合計', 0):,}円"
                         "（予算を超えるので、買い足すかは自分で判断）")
    bets, total, prob = [], None, None
    if plan:
        bets = [(f"{b['券種']} {bet_text(b)}", int(b["金額"])) for b in plan["買い目"]]
        total = (f"合計 {plan['点数']}点", int(plan["合計"]))
        heat = (plan.get("熱さ") or {})
        now50 = heat.get(int(TARGET), heat.get(str(int(TARGET))))
        prob = f"予測の達成確率（5万円以上）{plan['予測の達成確率']:.1%}"
        if now50 is not None and abs(now50 - plan["予測の達成確率"]) >= 0.0005:
            prob += f"・付け替え後 {now50:.1%}"
    elif box:
        bets = [("3連単 BOX " + "・".join(str(x) for x in box), 12_000)]
        total = ("合計 120点（6頭BOX・1点100円）", 12_000)
    return {"レースID": rid, "題": head, "発走": post, "種類": kind, "状態": state, "警告": warns[:MOBILE_WARN_MAX],
            "買い目": bets[:MOBILE_BLOCK - MOBILE_WARN_MAX - 5], "合計": total, "確率": prob, "最終": bool(st.get("final")),
            "済": now >= post}


def mobile_views(prep: dict, replay: bool, now: datetime, warnings=()) -> list[dict]:
    date = prep["日付"]
    ddir = day_dir(date, replay)
    out = []
    for r in prep["レース"]:
        rid = r["レースID"]
        st = {s: read_json(ddir / rid / f"{s}.json") for s in STAGES}
        out.append(mobile_view(r, date, st, read_json(ddir / rid / "backup.json"), now, warnings,
                               final_minutes(prep.get("係数"))))
    return sorted(out, key=lambda v: (v["発走"], v["レースID"]))


def _block_lines(v: dict) -> list[tuple[str, list]]:
    """枠の中の行：(種類, [A, B, C])。merge する行は A に文字を置く。"""
    lines = [("title", [v["題"], "", ""]), ("state", [MOBILE_MARK.get(v["種類"], "") + v["状態"], "", ""])]
    lines += [("warn", ["!! " + w, "", ""]) for w in v["警告"]]
    lines += [("bet", [False, sheet_text(t), a]) for t, a in v["買い目"]]
    if v["合計"]:
        lines.append(("total", [v["合計"][0], "", v["合計"][1]]))
    if v["確率"]:
        lines.append(("prob", [v["確率"], "", ""]))
    return lines


def _collapsed_title(v: dict) -> str:
    tail = f"{v['種類'] if v['種類'] != '待ち' else '買い目なし'}"
    if v["合計"]:
        tail += f"・{v['合計'][0].replace('合計 ', '')} {v['合計'][1]:,}円"
    return f"済 {v['題']}（{tail}）"


def _text_height(text: str, font: int, width: int) -> int:
    """折り返したときの行の高さ（ピクセル）の目安。全角は1文字、半角は0.55文字として数える。"""
    px = font * 4 / 3
    units = sum(1.0 if ord(ch) > 0x2000 else 0.55 for ch in str(text))
    lines = max(1, -(-int(units * px) // max(width - 10, 1)))
    return int(lines * px * 1.3 + 10)


def mobile_layout(views: list[dict], ws_id: int, date: str, now: datetime, written: set[str], reset: bool,
                  collapse: bool = True, tag: str = "") -> tuple[list[dict], list[dict], set[str]]:
    """スマホ用タブに書く値（範囲ごと）と書式の要求。written は最終をもう書いたレース（その枠は触らない）。

    戻り値: (値, 書式, この回で最終を書いたレース)。
    """
    from . import sheets
    values: list[dict] = []
    req: list[dict] = []
    rows_total = MOBILE_TOP + MOBILE_BLOCK * max(len(views), 1)
    width = sum(MOBILE_WIDTHS)

    def fmt(r0, r1, c0, c1, f, fields):
        req.append({"repeatCell": {"range": sheets.grid(ws_id, r0, r1, c0, c1), "cell": {"userEnteredFormat": f},
                                   "fields": fields}})

    def merge(r, c0=0, c1=MOBILE_COLS):
        req.append({"mergeCells": {"range": sheets.grid(ws_id, r, r + 1, c0, c1), "mergeType": "MERGE_ALL"}})

    def height(r0, r1, px):
        req.append({"updateDimensionProperties": {"range": {"sheetId": ws_id, "dimension": "ROWS", "startIndex": r0, "endIndex": r1},
                                                  "properties": {"pixelSize": int(px)}, "fields": "pixelSize"}})

    def hide(r0, r1, hidden):
        if r1 > r0:
            req.append({"updateDimensionProperties": {"range": {"sheetId": ws_id, "dimension": "ROWS", "startIndex": r0, "endIndex": r1},
                                                      "properties": {"hiddenByUser": hidden}, "fields": "hiddenByUser"}})

    def text_fmt(size, bold=False, color=(0, 0, 0)):
        return {"textFormat": {"fontSize": size, "bold": bold, "foregroundColor": _rgb(color)},
                "wrapStrategy": "WRAP", "verticalAlignment": "MIDDLE"}

    base_fields = "userEnteredFormat"
    if reset:
        req += [{"updateSheetProperties": {"properties": {"sheetId": ws_id, "gridProperties": {
                    "rowCount": rows_total, "columnCount": MOBILE_COLS, "frozenRowCount": 2}},
                 "fields": "gridProperties.rowCount,gridProperties.columnCount,gridProperties.frozenRowCount"}},
                {"unmergeCells": {"range": sheets.grid(ws_id, 0, rows_total)}},
                {"updateCells": {"range": sheets.grid(ws_id, 0, rows_total), "fields": "userEnteredValue,userEnteredFormat,dataValidation"}}]
        hide(0, rows_total, False)
        for i, w in enumerate(MOBILE_WIDTHS):
            req.append({"updateDimensionProperties": {"range": {"sheetId": ws_id, "dimension": "COLUMNS", "startIndex": i, "endIndex": i + 1},
                                                      "properties": {"pixelSize": w}, "fields": "pixelSize"}})
        merge(0)
        merge(1, 0, 2)
        merge(2)
        fmt(0, 1, 0, 3, {**text_fmt(MOBILE_FONT["top"], True), "backgroundColor": _rgb((0.93, 0.93, 0.93))}, base_fields)
        fmt(1, 2, 0, 2, text_fmt(MOBILE_FONT["top"], True), base_fields)
        fmt(1, 2, 2, 3, {**text_fmt(MOBILE_FONT["help"], False, (0.4, 0.4, 0.4)),
                         "numberFormat": {"type": "NUMBER", "pattern": '0"分"'}}, base_fields)
        fmt(2, 3, 0, 3, text_fmt(MOBILE_FONT["help"], False, (0.4, 0.4, 0.4)), base_fields)
        height(0, 1, 32)
        height(1, 2, 32)
        height(2, 3, _text_height("x" * 60, MOBILE_FONT["help"], width))
    d = datetime.strptime(date, "%Y%m%d")
    values.append({"range": "A1:C3", "values": [
        [f"{d.month}/{d.day}（{_WEEKDAYS[d.weekday()]}）重賞の買い目{tag}", "", ""],
        [f'=IF(C2>{STALE_SHEET_MIN},"!!! 最終更新から "&C2&" 分（{STALE_SHEET_MIN}分を超えた：PC が止まっている？）",'
         f'"最終更新から "&C2&" 分（{now:%H:%M} 更新）")', "",
         f"=ROUND(TO_PURE_NUMBER(NOW()-DATE({now.year},{now.month},{now.day})-TIME({now.hour},{now.minute},{now.second}))*1440)"],
        ["✓ はスマッピーに入れたら付ける。最終を書いたあとは、プログラムはその枠を書き換えない（チェックは消えない）", "", ""]]})
    new_final: set[str] = set()
    for i, v in enumerate(views):
        r0 = MOBILE_TOP + MOBILE_BLOCK * i
        r_end = r0 + MOBILE_BLOCK
        done = collapse and v["済"]
        if v["レースID"] in written and not reset:
            if done:                                         # 発走後：行を隠すだけ（書式）。題の行の文字だけ変える
                hide(r0 + 1, r_end, True)
                values.append({"range": f"A{r0 + 1}", "values": [[_collapsed_title(v)]]})
            continue
        lines = _block_lines(v)
        grid_vals = [row for _, row in lines] + [["", "", ""]] * (MOBILE_BLOCK - len(lines))
        if done:
            grid_vals[0] = [_collapsed_title(v), "", ""]
        values.append({"range": f"A{r0 + 1}:C{r_end}", "values": grid_vals})
        req.append({"unmergeCells": {"range": sheets.grid(ws_id, r0, r_end)}})
        req.append({"setDataValidation": {"range": sheets.grid(ws_id, r0, r_end, 0, 1)}})     # チェックボックスを外す
        fmt(r0, r_end, 0, 3, text_fmt(MOBILE_FONT["bet"]), base_fields)
        hide(r0, r_end, False)
        bet_rows = []
        for j, (kind, row) in enumerate(lines):
            r = r0 + j
            if kind == "title":
                merge(r)
                fmt(r, r + 1, 0, 3, {**text_fmt(MOBILE_FONT["title"], True), "backgroundColor": _rgb((0.85, 0.90, 0.98))}, base_fields)
                height(r, r + 1, _text_height(grid_vals[0][0], MOBILE_FONT["title"], width))
            elif kind == "state":
                c = MOBILE_COLORS[v["種類"]]
                merge(r)
                fmt(r, r + 1, 0, 3, {**text_fmt(MOBILE_FONT["state"], True, c[1]), "backgroundColor": _rgb(c[0])}, base_fields)
                height(r, r + 1, _text_height(row[0], MOBILE_FONT["state"], width))
            elif kind == "warn":
                merge(r)
                fmt(r, r + 1, 0, 3, {**text_fmt(MOBILE_FONT["warn"], True, MOBILE_WARN_COLORS[1]),
                                     "backgroundColor": _rgb(MOBILE_WARN_COLORS[0])}, base_fields)
                height(r, r + 1, _text_height(row[0], MOBILE_FONT["warn"], width))
            elif kind == "bet":
                bet_rows.append(r)
                height(r, r + 1, max(_text_height(row[1], MOBILE_FONT["bet"], MOBILE_WIDTHS[1]), 34))
            elif kind == "total":
                merge(r, 0, 2)
                fmt(r, r + 1, 0, 3, text_fmt(MOBILE_FONT["total"], True), base_fields)
                height(r, r + 1, 32)
            elif kind == "prob":
                merge(r)
                fmt(r, r + 1, 0, 3, text_fmt(MOBILE_FONT["prob"], False, (0.4, 0.4, 0.4)), base_fields)
                height(r, r + 1, _text_height(row[0], MOBILE_FONT["prob"], width))
        if bet_rows:
            b0, b1 = bet_rows[0], bet_rows[-1] + 1
            req.append({"setDataValidation": {"range": sheets.grid(ws_id, b0, b1, 0, 1),
                                              "rule": {"condition": {"type": "BOOLEAN"}, "strict": True}}})
            fmt(b0, b1, 1, 2, text_fmt(MOBILE_FONT["bet"], True), base_fields)
            fmt(b0, b1, 2, 3, {**text_fmt(MOBILE_FONT["bet"], True), "horizontalAlignment": "RIGHT",
                               "numberFormat": {"type": "NUMBER", "pattern": "#,##0"}}, base_fields)
            fmt(b1, b1 + 1, 2, 3, {"numberFormat": {"type": "NUMBER", "pattern": "#,##0"}, "horizontalAlignment": "RIGHT"},
                "userEnteredFormat.numberFormat,userEnteredFormat.horizontalAlignment")
        used = len(lines)
        height(r0 + used, r0 + used + 1, 14)                 # 次のレースとの間の空き1行
        hide(r0 + used + 1, r_end, True)                     # 使わない行は隠す（行の位置は変えない）
        if done:
            hide(r0 + 1, r_end, True)
        if v["最終"]:
            new_final.add(v["レースID"])
    return values, req, new_final


def _mobile_state_path() -> Path:
    return raceday_dir() / "mobile_state.json"


def write_mobile(prep: dict | None, replay: bool = False, clock: Clock | None = None, ws=None, force: bool = False,
                 now: datetime | None = None, collapse: bool = True, title: str | None = None,
                 views: list[dict] | None = None, date: str | None = None) -> str:
    """スマホ用タブを書く。force=True（sheet コマンド・見本）は枠を全部書き直す（チェックも消える）。"""
    from . import sheets
    title = title or (MOBILE_REPLAY_SHEET_TITLE if replay else MOBILE_SHEET_TITLE)
    now = now or (clock.now if clock else datetime.now())
    date = date or prep["日付"]
    if views is None:
        views = mobile_views(prep, replay, now, list(clock.warnings) if clock else [])
    if ws is None:
        ws = sheets.open_or_add_worksheet(sheets.load_settings(), title,
                                          rows=MOBILE_TOP + MOBILE_BLOCK * max(len(views), 1), cols=MOBILE_COLS)
    state_all = read_json(_mobile_state_path()) or {}
    st = state_all.get(title) or {}
    order = [v["レースID"] for v in views]
    reset = force or st.get("日付") != date or st.get("sheetId") != ws.id or st.get("レース") != order
    written = set() if reset else set(st.get("最終を書いた", []))
    values, req, new_final = mobile_layout(views, ws.id, date, now, written, reset, collapse,
                                           "【ドライラン】" if replay else ("【見本】" if title == MOBILE_SAMPLE_SHEET_TITLE else ""))
    if reset:                                                # 日付が変わった最初の回だけ：赤の書式があるかを1回読む
        rule = f"=$C$2>{STALE_SHEET_MIN}"
        try:                                                 # v17：前の濃い赤の書式は消して、薄い赤＋濃い赤の文字に
            req += [{"deleteConditionalFormatRule": {"sheetId": ws.id, "index": 0}}] * sheets.rule_count(ws)
            req.append(sheets.red_rule_request(ws, "A2:C2", rule, MOBILE_WARN_COLORS[0], MOBILE_WARN_COLORS[1]))
        except Exception:
            pass                                             # 色付けに失敗しても、文字の警告は出ている
    sheets.apply_format(ws, req)
    sheets.write_ranges(ws, values)
    state_all[title] = {"日付": date, "sheetId": ws.id, "レース": order, "最終を書いた": sorted(written | new_final),
                        "更新": now.strftime("%Y-%m-%d %H:%M:%S")}
    write_json(_mobile_state_path(), state_all)
    return title


def _sample_plan(spec, created: str, stage: str, prob: float, short: int = 0, checked: bool = True) -> dict:
    bets_ = []
    for i, (k, c, a) in enumerate(spec):
        odds_ = round(TARGET / a * (0.8 if i < short else 1.15 + 0.07 * i), 1)
        moved = i in (2, 3) and not short
        bets_.append({"券種": k, "組番": c, "馬番": [int(x) for x in c.replace("→", "-").split("-")], "金額": a,
                      "元の金額": a + (400 if i == 2 else -400) if moved else a, "推定配当": round(odds_ * 100 * 0.95, -1),
                      "本物のオッズ": odds_, "当たったときの払戻": round(odds_ * a, -1), "届く": odds_ * a >= TARGET})
    return {"買い目": bets_, "点数": len(bets_), "合計": sum(b["金額"] for b in bets_), "予測の達成確率": prob,
            "熱さ": {str(int(TARGET)): prob + 0.004, "40000": prob + 0.03, "30000": prob + 0.07}, "作成時刻": created, "段階": stage,
            "本物のオッズで確かめた": checked, "届かない買い目": short, "足りない額の合計": 1_300 * short,
            "確率の出し方": "当日の傾向を使った", "使ったレース": ["3R", "5R", "7R"], "オッズの発表": created[5:7] + created[8:10] + created[11:13] + created[14:16],
            "オッズの取得時刻": created, "オッズの出どころ": "速報（JV-Link）", "付け替え": {"点数": 0 if short else 2, "回した金額": 400}}


def _sample_races(date: str, now: datetime) -> list[tuple]:
    """見本：最終・仮・途中・予備・最終を作れていない・まだ買い目なし・発走済み（たたむ）を1つずつ。(レース, 段階ごとの買い目, 予備, 警告)"""
    d = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    spec = [("馬連", "2-12", 1_500), ("馬単", "12→2", 900), ("3連複", "1-7-13", 3_500), ("3連複", "2-8-10", 2_600),
            ("3連単", "3→8→2", 300), ("3連単", "10→11→12", 200)]
    spec = spec + [("3連単", "12→3→8", 3_000)]
    races = []

    def race(i, name, hhmm):
        return {"レースID": f"{date}0511"[:10] + f"{i:02d}", "競馬場名": "東京", "競走名": f"（見本）{name}",
                "グレード": "G3", "発走時刻": hhmm}
    t = lambda m: (now + timedelta(minutes=m)).strftime("%H%M")      # noqa: E731
    c = lambda m: f"{d} {(now + timedelta(minutes=m)):%H:%M}:00"      # noqa: E731
    fin = _sample_plan(spec, c(-1), "最終", 0.231)
    races.append((race(1, "最終の例", t(19)), {"final": fin, "latest": fin}, None, []))
    races.append((race(2, "仮の例", t(45)), {"provisional": _sample_plan(spec[:5], c(-2), "仮", 0.204),
                                            "latest": _sample_plan(spec[:5], c(-2), "仮", 0.204)}, None, []))
    races.append((race(3, "途中の例", t(95)), {"latest": _sample_plan(spec[:4], c(-3), "途中", 0.188)}, None, []))
    races.append((race(4, "予備の例", t(10)), {}, {"作り方": "今のモデルの6頭BOX", "BOX": [1, 3, 5, 8, 11, 12], "作成": c(-900)}, []))
    races.append((race(5, "最終を作れていない例", t(12)),
                  {"latest": _sample_plan(spec[:6], c(-30), "仮", 0.192, short=2)}, None,
                  ["（見本）インターネットの時刻が取れません。PC の時計を信じて続けています"]))
    races.append((race(6, "まだ買い目なしの例", t(150)), {}, None, []))
    races.append((race(7, "発走済み（たたむ）の例", t(-30)), {"final": fin, "latest": fin}, None, []))
    return races


def sample_views(date: str, now: datetime) -> list[dict]:
    views = [mobile_view(r, date, {s: st.get(s) for s in STAGES}, bk, now, w) for r, st, bk, w in _sample_races(date, now)]
    return sorted(views, key=lambda v: (v["発走"], v["レースID"]))


def write_mobile_sample(ws=None) -> str:
    now = datetime.now().replace(second=0, microsecond=0)
    now = min(max(now, now.replace(hour=1, minute=0)), now.replace(hour=21, minute=0))   # 見本の発走が日をまたがないように
    date = now.strftime("%Y%m%d")
    return write_mobile(None, ws=ws, force=True, now=now, title=MOBILE_SAMPLE_SHEET_TITLE,
                        views=sample_views(date, now), date=date)


# ---------------------------------------------------------------------------
# v16 成績タブ「成績」：スマホの1画面に、F の本番・同じレースの6頭BOX・練習（平場・重賞）・最近の重賞
# ---------------------------------------------------------------------------
def _pct(x) -> str:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "—"
    return "—" if not np.isfinite(x) else f"{x:.1%}"


def render_results(score_summary_df: pd.DataFrame | None, score_races_df: pd.DataFrame | None,
                   practice_df: pd.DataFrame | None, now: datetime | None = None, recent: int = 6) -> list[list]:
    """3列：区分 / 熱い当たり÷レース / 達成率（予測の平均）。そのあとに最近の重賞（日付とレース名 / 熱いか / 払戻）。"""
    now = now or datetime.now()
    rows: list[list] = [[f"成績（{now:%m/%d %H:%M} 更新）", "", ""],
                        ["", "熱い当たり / レース", "達成率（予測）"]]

    def add(label, n, hot, rate, pred):
        rows.append([label, sheet_text(f"{int(hot)} / {int(n)}"), sheet_text(f"{_pct(rate)}（{_pct(pred)}）")])
    ss = score_summary_df if score_summary_df is not None else pd.DataFrame()
    for _, x in ss.iterrows():
        name = str(x.get("買い方", ""))
        if name.startswith("【") or name.startswith("（参考）"):
            continue
        label = "F 本番（重賞）" if name.startswith("F") else ("6頭BOX（同じレース）" if "6頭BOX" in name else name)
        add(label, x["レース数"], x["熱い当たり"], x["達成率"], x.get("予測の達成確率（平均）"))
    if ss.empty:
        rows.append(["F 本番（重賞）", "まだ照合なし", ""])
    pr = practice_df if practice_df is not None else pd.DataFrame()
    for _, x in pr.iterrows():
        label = "練習 平場" if x["区分"] == "平場" else "練習 重賞（参考）"
        add(label, x["レース数"], x["熱い当たり"], x["熱い当たりの割合"], x.get("予測の達成確率（平均）"))
    if pr.empty:
        rows.append(["練習", "まだ記録なし", ""])
    rows += [[], ["最近の重賞（本番）", "熱い？", "払戻"]]
    sr = score_races_df if score_races_df is not None else pd.DataFrame()
    if not sr.empty and "照合" in sr.columns:
        live = sr.loc[(sr["照合"] == "済") & (sr.get("区分", "本番（自動実行）") != REPLAY_LABEL)]
        live = live.sort_values(["日付", "レースID"], ascending=False).head(recent)
        for _, x in live.iterrows():
            hot = str(x.get("熱い")).lower() in ("true", "1", "1.0")
            hit = str(x.get("的中")).lower() in ("true", "1", "1.0")
            mark = "熱い" if hot else ("当たり（5万円に届かず）" if hit else "外れ")
            day = str(x["日付"])[5:].replace("-", "/")
            rows.append([sheet_text(f"{day} {x['レース']}"), mark, int(round(float(x.get("払戻") or 0)))])
    if len(rows) and rows[-1][0] == "最近の重賞（本番）":
        rows.append(["（まだ照合した重賞なし）", "", ""])
    return [r + [""] * (MOBILE_COLS - len(r)) for r in rows]


def write_results(ws=None, now: datetime | None = None) -> str:
    """保存した score_summary.csv・score_races.csv・practice/summary.csv から「成績」タブを書く（clear して書き直す）。"""
    from . import sheets

    def load(p):
        return pd.read_csv(p, encoding="utf-8-sig", dtype={"レースID": str}) if p.exists() else None
    values = render_results(load(raceday_dir() / "score_summary.csv"), load(raceday_dir() / "score_races.csv"),
                            load(practice_dir() / "summary.csv"), now)
    if ws is None:
        ws = sheets.open_or_add_worksheet(sheets.load_settings(), RESULTS_SHEET_TITLE, rows=40, cols=MOBILE_COLS)
    sheets.write_grid(ws, values)
    n = len(values)
    req = [{"updateDimensionProperties": {"range": {"sheetId": ws.id, "dimension": "COLUMNS", "startIndex": i, "endIndex": i + 1},
                                          "properties": {"pixelSize": w}, "fields": "pixelSize"}}
           for i, w in enumerate((150, 104, 96))]
    req.append({"repeatCell": {"range": sheets.grid(ws.id, 0, n), "cell": {"userEnteredFormat": {
        "textFormat": {"fontSize": 12}, "wrapStrategy": "WRAP", "verticalAlignment": "MIDDLE"}}, "fields": "userEnteredFormat"}})
    req.append({"repeatCell": {"range": sheets.grid(ws.id, 0, 1), "cell": {"userEnteredFormat": {
        "textFormat": {"fontSize": 14, "bold": True}}}, "fields": "userEnteredFormat.textFormat"}})
    heads = [i for i, r in enumerate(values) if r[1] in ("熱い当たり / レース", "熱い？")]
    for i in heads:
        req.append({"repeatCell": {"range": sheets.grid(ws.id, i, i + 1), "cell": {"userEnteredFormat": {
            "textFormat": {"fontSize": 11, "bold": True}, "backgroundColor": _rgb((0.85, 0.90, 0.98))}},
            "fields": "userEnteredFormat.textFormat,userEnteredFormat.backgroundColor"}})
    req.append({"repeatCell": {"range": sheets.grid(ws.id, heads[-1] + 1 if heads else 0, n, 2, 3), "cell": {"userEnteredFormat": {
        "numberFormat": {"type": "NUMBER", "pattern": "#,##0"}}}, "fields": "userEnteredFormat.numberFormat"}})
    try:
        sheets.apply_format(ws, req)
    except Exception:
        pass                                                 # 書式に失敗しても中身は書けている
    return RESULTS_SHEET_TITLE


# ---------------------------------------------------------------------------
# v17 スマホ用のウェブアプリ（Google Apps Script）の画面用データ：タブ「app_data」に JSON で書く
#
# - PC はシートに書くだけ。Apps Script（apps_script/Code.gs）がこのタブを読み、apps_script/index.html が表示する
# - 当日の計算・保存する JSON には触らない（保存した JSON を読むだけ）。書けなくても、買い目の保存・他のタブには影響しない
# - シートへの書き込みは1回（A1:A20 に、4万字ずつに分けた JSON。RAW で文字のまま）
# ---------------------------------------------------------------------------
APP_SHEET_TITLE = "app_data"
APP_CHUNK = 40_000                  # 1つのセルの上限（5万字）より小さく分ける
APP_ROWS = 20
APP_VERSION = 1
APP_HTML = Path(__file__).resolve().parents[1] / "apps_script" / "index.html"
APP_PREVIEW_MARK = "<!--PREVIEW_DATA-->"


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + "+09:00"


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def app_race(race: dict, date: str, st: dict, backup: dict | None, now: datetime,
             final_before: int = FINAL_BEFORE) -> dict:
    """1レース分の画面用データ。状態の決め方はスマホ用タブ（mobile_view）と同じ。"""
    v = mobile_view(race, date, st, backup, now, [], final_before)
    rid = race["レースID"]
    post = v["発走"]
    cur = st.get("final") or st.get("latest")
    plan = cur or ((backup or {}).get("買い目") if v["種類"] == "予備" else None)
    state = {"最終": "最終", "仮": "仮", "途中": "途中", "予備": "予備", "待ち": "オッズ待ち",
             "なし": "最終を作れていない" if cur else "買い目なし"}[v["種類"]]
    out = {"レースID": rid, "場": race.get("競馬場名", ""), "R": int(rid[-2:]), "レース名": race.get("競走名", ""),
           "グレード": race.get("グレード", ""), "発走": _iso(post), "発走時刻": f"{post:%H:%M}",
           "最終の予定": f"{post - timedelta(minutes=final_before):%H:%M}", "状態": state, "説明": v["状態"],
           "発走済み": bool(v["済"]), "警告": list(v["警告"]), "買い目": [], "点数": None, "合計": None,
           "作成時刻": None, "予測の達成確率": None}
    if plan:
        heat = plan.get("熱さ") or {}
        out.update({
            "買い目": [{"券種": b["券種"], "組番": bet_text(b), "金額": int(b["金額"]),
                       "元の金額": int(b.get("元の金額", b["金額"])),
                       "付け替え": int(b.get("元の金額", b["金額"])) != int(b["金額"]),
                       "推定配当": _num(b.get("推定配当")), "本物のオッズ": _num(b.get("本物のオッズ")),
                       "当たったときの払戻": _num(b.get("当たったときの払戻")), "届く": b.get("届く")} for b in plan["買い目"]],
            "点数": int(plan["点数"]), "合計": int(plan["合計"]), "作成時刻": (plan.get("作成時刻") or "")[11:16] or None,
            "予測の達成確率": _num(plan.get("予測の達成確率")),
            "付け替え後の達成確率": _num(heat.get(int(TARGET), heat.get(str(int(TARGET))))),
            "当日の傾向を使えた": plan.get("確率の出し方") == "当日の傾向を使った", "確率の出し方": plan.get("確率の出し方", ""),
            "使ったレース": list(plan.get("使ったレース") or []), "オッズの発表": plan.get("オッズの発表") or "",
            "オッズの取得時刻": (plan.get("オッズの取得時刻") or "")[11:19], "オッズの出どころ": plan.get("オッズの出どころ", ""),
            "熱さ": {str(k): _num(x) for k, x in heat.items()}, "付け替えた点数": int((plan.get("付け替え") or {}).get("点数") or 0)})
    elif v["種類"] == "予備" and backup and backup.get("BOX"):
        out.update({"買い目": [{"券種": "3連単", "組番": v["買い目"][0][0].replace("3連単 ", ""), "金額": 12_000,
                              "元の金額": 12_000, "付け替え": False}], "点数": 120, "合計": 12_000})
    if v["種類"] == "予備" and backup:
        out["予備の作り方"] = backup.get("作り方", "")
        out["作成時刻"] = (backup.get("作成") or "")[5:16] or out["作成時刻"]
    pv = st.get("provisional")
    if pv and cur and pv.get("作成時刻") != cur.get("作成時刻"):
        out["仮の買い目"] = {"作成時刻": pv["作成時刻"][11:16], "点数": pv["点数"], "合計": pv["合計"],
                           "買い目": [{"券種": b["券種"], "組番": bet_text(b), "金額": int(b["金額"])} for b in pv["買い目"]]}
    return out


def results_data(now: datetime | None = None, recent: int = 6) -> dict:
    """成績（保存した score_summary.csv・score_races.csv・practice/summary.csv から。ドライランの分は入れない）。"""
    def load(p):
        try:
            return pd.read_csv(p, encoding="utf-8-sig", dtype={"レースID": str}) if p.exists() else pd.DataFrame()
        except Exception:
            return pd.DataFrame()
    ss, sr, pr = load(raceday_dir() / "score_summary.csv"), load(raceday_dir() / "score_races.csv"), load(practice_dir() / "summary.csv")
    total = []

    def add(name, x, rate, pred):
        total.append({"名前": name, "レース数": int(x["レース数"]), "熱い当たり": int(x["熱い当たり"]), "達成率": _num(x.get(rate)),
                      "下限": _num(x.get("下限")), "上限": _num(x.get("上限")), "予測の平均": _num(x.get(pred))})
    for _, x in ss.iterrows():
        name = str(x.get("買い方", ""))
        if name.startswith("【") or name.startswith("（参考）"):
            continue
        add("F 本番（重賞）" if name.startswith("F") else ("6頭BOX（同じレース）" if "6頭BOX" in name else name), x,
            "達成率", "予測の達成確率（平均）")
    for _, x in pr.iterrows():
        add("練習 平場" if x["区分"] == "平場" else "練習 重賞（参考）", x, "熱い当たりの割合", "予測の達成確率（平均）")
    races = []
    if not sr.empty and "照合" in sr.columns:
        live = sr.loc[(sr["照合"] == "済") & (sr.get("区分", "本番（自動実行）") != REPLAY_LABEL)]
        for _, x in live.sort_values(["日付", "レースID"], ascending=False).head(recent).iterrows():
            hot = str(x.get("熱い")).lower() in ("true", "1", "1.0")
            hit = str(x.get("的中")).lower() in ("true", "1", "1.0")
            races.append({"日付": str(x["日付"]), "レース": str(x["レース"]), "グレード": str(x.get("グレード", "") or ""),
                          "結果": "熱い" if hot else ("当たり（5万円に届かず）" if hit else "外れ"),
                          "払戻": int(round(_num(x.get("払戻")) or 0)), "投資": int(round(_num(x.get("投資")) or 0))})
    return {"更新": _iso(now or datetime.now()), "通算": total, "最近の重賞": races}


def build_app_data(prep: dict, replay: bool = False, clock: Clock | None = None, now: datetime | None = None) -> dict:
    date = prep["日付"]
    ddir = day_dir(date, replay)
    now = now or (clock.now if clock else datetime.now())
    k, m = plan_settings(prep.get("係数", {}))
    races = []
    for r in prep["レース"]:
        rid = r["レースID"]
        st = {s: read_json(ddir / rid / f"{s}.json") for s in STAGES}
        races.append(app_race(r, date, st, read_json(ddir / rid / "backup.json"), now, final_minutes(prep.get("係数"))))
    races.sort(key=lambda x: (x["発走"], x["レースID"]))
    gaps = read_json(ddir / "gaps.json") or []
    return {"版": APP_VERSION, "日付": f"{date[:4]}-{date[4:6]}-{date[6:]}", "更新": _iso(now), "k": k, "m": m,
            "最終の分前": final_minutes(prep.get("係数")),
            "ドライラン": bool(replay), "警告": list(clock.warnings) if clock else [],
            "止まっていた可能性": [f"{g['から']}〜{g['まで']}" for g in gaps],
            "時計のずれ（分）": None if not clock or clock.offset_min is None else round(clock.offset_min, 2),
            "レース": races, "成績": results_data(now)}


def _app_data_path() -> Path:
    return raceday_dir() / "app_data.json"


def write_app_data(data: dict, ws=None, save: bool = True) -> str:
    """画面用データをタブ「app_data」に書く（シートへの書き込みは1回）。手元にも app_data.json として残す。"""
    from . import sheets
    text = json.dumps(_jsonable(data), ensure_ascii=False, separators=(",", ":"))
    chunks = [text[i:i + APP_CHUNK] for i in range(0, len(text), APP_CHUNK)]
    rows = max(APP_ROWS, len(chunks))
    if save:
        write_json(_app_data_path(), data)
    if ws is None:
        ws = sheets.open_or_add_worksheet(sheets.load_settings(), APP_SHEET_TITLE, rows=rows, cols=1)
    ws.update(values=[[c] for c in chunks] + [[""]] * (rows - len(chunks)), range_name=f"A1:A{rows}", value_input_option="RAW")
    return APP_SHEET_TITLE


def write_app(prep: dict, replay: bool = False, clock: Clock | None = None, now: datetime | None = None, ws=None) -> str:
    return write_app_data(build_app_data(prep, replay, clock, now), ws=ws)


def refresh_app_results(ws=None, now: datetime | None = None) -> str:
    """score --sheet・practice --sheet のあと：手元の画面用データの成績だけを新しくして書き直す（レースの分はそのまま）。"""
    now = now or datetime.now()
    data = read_json(_app_data_path()) or {"版": APP_VERSION, "日付": f"{now:%Y-%m-%d}", "更新": _iso(now), "k": MARGIN, "m": 1.0,
                                           "ドライラン": False, "警告": [], "止まっていた可能性": [], "レース": []}
    data["成績"] = results_data(now)
    return write_app_data(data, ws=ws)


def _sample_results(now: datetime) -> dict:
    d = lambda n: f"{now - timedelta(days=n):%Y-%m-%d}"       # noqa: E731
    return {"更新": _iso(now), "通算": [
        {"名前": "F 本番（重賞）", "レース数": 14, "熱い当たり": 2, "達成率": 2 / 14, "下限": 0.040, "上限": 0.399, "予測の平均": 0.183},
        {"名前": "6頭BOX（同じレース）", "レース数": 14, "熱い当たり": 1, "達成率": 1 / 14, "下限": 0.013, "上限": 0.315, "予測の平均": None},
        {"名前": "練習 平場", "レース数": 212, "熱い当たり": 27, "達成率": 27 / 212, "下限": 0.089, "上限": 0.179, "予測の平均": 0.171},
        {"名前": "練習 重賞（参考）", "レース数": 9, "熱い当たり": 1, "達成率": 1 / 9, "下限": 0.020, "上限": 0.435, "予測の平均": 0.190}],
        "最近の重賞": [
        {"日付": d(1), "レース": "東京11R （見本）A記念", "グレード": "G1", "結果": "外れ", "払戻": 0, "投資": 12_000},
        {"日付": d(2), "レース": "京都11R （見本）Bステークス", "グレード": "G2", "結果": "熱い", "払戻": 64_300, "投資": 12_000},
        {"日付": d(8), "レース": "福島11R （見本）C賞", "グレード": "G3", "結果": "当たり（5万円に届かず）", "払戻": 21_800, "投資": 11_900}]}


def sample_app_data(now: datetime | None = None) -> dict:
    """見本の画面用データ（各状態を1つずつ）。"""
    now = now or datetime.now().replace(second=0, microsecond=0)
    now = min(max(now, now.replace(hour=1, minute=0)), now.replace(hour=21, minute=0))
    date = now.strftime("%Y%m%d")
    races, warns = [], []
    for r, st, bk, w in _sample_races(date, now):
        races.append(app_race(r, date, {s: st.get(s) for s in STAGES}, bk, now))
        warns += w
    races.sort(key=lambda x: (x["発走"], x["レースID"]))
    return {"版": APP_VERSION, "日付": f"{now:%Y-%m-%d}", "更新": _iso(now), "k": MARGIN, "m": 1.0, "ドライラン": False, "見本": True,
            "警告": warns, "止まっていた可能性": ["13:20〜14:28"], "時計のずれ（分）": 0.1, "レース": races,
            "成績": _sample_results(now)}


def app_preview_html(data: dict) -> str:
    """apps_script/index.html に画面用データを埋め込んだ HTML（Apps Script を通さずに、PC のブラウザで同じ画面を見る）。"""
    html = APP_HTML.read_text(encoding="utf-8")
    if APP_PREVIEW_MARK not in html:
        raise SystemExit(f"{APP_HTML} に {APP_PREVIEW_MARK} がありません")
    blob = json.dumps(_jsonable(data), ensure_ascii=False).replace("</", "<\\/")
    return html.replace(APP_PREVIEW_MARK, f"<script>window.PREVIEW_DATA = {blob};</script>")


def _cmd_app_preview(args) -> int:
    if args.date:
        prep = read_json(day_dir(args.date, args.replay) / "prep.json")
        if prep is None:
            print(f"{args.date} の prep.json がありません（{day_dir(args.date, args.replay)}）")
            return 1
        now = _parse_now(args.date, args.now) if args.now else post_time(args.date, "2359")
        data = build_app_data(prep, args.replay, None, now)
        data["プレビューの今"] = _iso(now + timedelta(minutes=1))       # 画面の中の「今」をこの時刻に止める
        what = f"{args.date} の保存した買い目（{now:%H:%M} の時点の状態）"
    else:
        data = sample_app_data()
        what = "見本（最終・仮・途中・予備・最終を作れていない・まだ買い目なし・発走済み）"
    out = Path(args.out) if args.out else raceday_dir() / "app_preview.html"
    out.write_text(app_preview_html(data), encoding="utf-8")
    print(f"書き出しました: {out.resolve()}\n  中身: {what}\n  ブラウザで開いてください（買い目は作り直していません。シートにも書いていません）")
    if args.open:
        import webbrowser
        webbrowser.open(out.resolve().as_uri())
    return 0


# ---------------------------------------------------------------------------
# タスクスケジューラ
# ---------------------------------------------------------------------------
TASK_PREFIX = "keiba_raceday_"


def task_xml(date: str, prep: dict, python: str, workdir: str, start_hhmm: str = "0900") -> str:
    """タスクの定義（XML）。10分おき＋各レースの発走60分前・最終の時刻（既定 20分前。v19 で設定）ちょうど。ログオン中だけ動く。"""
    posts = [post_time(date, r["発走時刻"]) for r in prep["レース"]]
    start = post_time(date, start_hhmm)
    end = max(posts) if posts else start + timedelta(hours=8)
    trig = [f"""    <TimeTrigger>
      <StartBoundary>{start:%Y-%m-%dT%H:%M:%S}</StartBoundary>
      <EndBoundary>{end:%Y-%m-%dT%H:%M:%S}</EndBoundary>
      <Enabled>true</Enabled>
      <Repetition><Interval>PT{INTERVAL}M</Interval><Duration>PT{max(int((end - start).total_seconds() // 60), 10)}M</Duration><StopAtDurationEnd>true</StopAtDurationEnd></Repetition>
    </TimeTrigger>"""]
    for p in posts:
        for before in (PROVISIONAL_BEFORE, final_minutes(prep.get("係数"))):
            t = p - timedelta(minutes=before)
            trig.append(f"""    <TimeTrigger><StartBoundary>{t:%Y-%m-%dT%H:%M:%S}</StartBoundary><Enabled>true</Enabled></TimeTrigger>""")
    log = Path(workdir) / "data" / "raceday" / date / "run.log"
    args = f"-m src.raceday update --date {date} --log-file &quot;{log}&quot;"
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>競馬 当日の買い目（F）{date}。py -m src.raceday schedule --date {date} --remove で削除</Description></RegistrationInfo>
  <Triggers>
{chr(10).join(trig)}
  </Triggers>
  <Principals><Principal id="Author"><LogonType>InteractiveToken</LogonType><RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings>
    <MultipleInstancesPolicy>Queue</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <WakeToRun>true</WakeToRun>
    <ExecutionTimeLimit>PT6M</ExecutionTimeLimit>
    <Enabled>true</Enabled>
  </Settings>
  <Actions Context="Author">
    <Exec><Command>{python}</Command><Arguments>{args}</Arguments><WorkingDirectory>{workdir}</WorkingDirectory></Exec>
  </Actions>
</Task>
"""


def _pythonw() -> str:
    """コンソールの窓を出さない pythonw.exe（あれば）。"""
    exe = Path(sys.executable)
    w = exe.with_name("pythonw.exe")
    return str(w if w.exists() else exe)


REPO = Path(__file__).resolve().parents[1]


def install_task(date: str, prep: dict, run=None, start_hhmm: str = "0900"):
    """タスクを登録する。戻り値: (タスク名, XML のパス, schtasks の結果)。"""
    import subprocess
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True))
    xml = task_xml(date, prep, _pythonw(), str(REPO), start_hhmm)
    path = day_dir(date) / "task.xml"
    path.write_text(xml, encoding="utf-16")
    name = TASK_PREFIX + date
    return name, path, run(["schtasks", "/create", "/tn", name, "/xml", str(path), "/f"])


def remove_task(date: str, run=None):
    import subprocess
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True))
    return run(["schtasks", "/delete", "/tn", TASK_PREFIX + date, "/f"])


# ---------------------------------------------------------------------------
# 答え合わせ
# ---------------------------------------------------------------------------
def score_plan(plan: dict, wins: dict, scratched: set[int], stake: str = "金額") -> dict:
    """最終の買い目を実際の払戻で。取消・除外の馬を含む買い目は返還（払戻ではなく、戻ってくるお金として別に数える）。

    stake="金額" は付け替えたあと（実際に買う方）、"元の金額" は付け替える前（参考）。
    """
    pay, refund = 0.0, 0
    for b in plan["買い目"]:
        amount = int(b.get(stake, b["金額"]))
        combo = tuple(int(x) for x in b["馬番"])
        if set(combo) & scratched:
            refund += amount
            continue
        key = tuple(sorted(combo)) if b["券種"] in ("3連複", "馬連") else combo
        v = wins.get(b["券種"], {}).get(key)
        if v:
            pay += v * amount / 100
    invest = int(sum(int(b.get(stake, b["金額"])) for b in plan["買い目"]))
    return {"投資": invest, "払戻": pay, "返還": refund, "的中": pay > 0, "熱い": pay >= TARGET,
            "収支": pay + refund - invest}


def odds_drift_rows(plan: dict, final_snap: dict | None) -> list[dict]:
    """最終の買い目（20分前ごろのオッズで確かめたもの）を、確定オッズでも 5万円に届いていたか（付け替えたあとの金額で）。"""
    out = []
    if not final_snap:
        return out
    posts = sorted({int(x) for b in plan["買い目"] for x in b["馬番"]} | set(final_snap.get("単勝", {})))
    T = realodds.payout_tables({k: final_snap[k] for k in realodds.KIND_TYPES if k in final_snap}, np.array(posts))
    if T is None:
        return out
    index = {p: i for i, p in enumerate(posts)}
    for b in plan["買い目"]:
        ix = [index[int(x)] for x in b["馬番"]]
        v = T[b["券種"]][tuple(ix)] if b["券種"] in ("3連単", "3連複") else T[b["券種"]][ix[0], ix[1]]
        if not np.isfinite(v):
            continue
        conf = float(v) / 100
        out.append({"レースID": plan["レースID"], "券種": b["券種"], "組番": bet_text(b), "金額": b["金額"],
                    "元の金額": b.get("元の金額", b["金額"]), "付け替えた": bool(b.get("付け替え")),
                    "20分前のオッズ": b.get("本物のオッズ"), "確定オッズ": conf,
                    "確定÷20分前": conf / b["本物のオッズ"] if b.get("本物のオッズ") else None,
                    "20分前で届く": b.get("届く"), "確定で届く": bool(conf * b["金額"] >= TARGET - 1e-6)})
    return out


def score_finals(raw: dict, finals: list[dict], data_dir=None, drift: list | None = None) -> pd.DataFrame:
    """drift にリストを渡すと、確定オッズ（fetch-odds で保存したもの）とのずれの行を足していく。"""
    from . import results
    ids = [f["レースID"] for f in finals]
    res = results.race_results(raw, ids)
    payout = jvmap.prepare_payout(raw["HR"]).set_index("レースID")
    rows = []
    for f in finals:
        rid = f["レースID"]
        r = f.get("レース", {})
        base = {"レースID": rid, "日付": f["作成時刻"][:10], "レース": f"{r.get('競馬場名', '')}{int(rid[-2:])}R {r.get('競走名', '')}",
                "グレード": r.get("グレード", ""), "最終の作成時刻": f["作成時刻"][11:16], "確率の出し方": f["確率の出し方"],
                "点数": f["点数"], "予測の達成確率": f["予測の達成確率"]}
        h = res.loc[res["レースID"] == rid]
        if h.empty or rid not in payout.index:
            rows.append({**base, "照合": "結果待ち"})
            continue
        scratched = {int(x) for x in h.loc[h["異常区分"].isin(results.REFUND_IJYO), "馬番"].dropna()}
        wins = bets.winning_combos(payout.loc[rid])
        s = score_plan(f, wins, scratched)
        orig = score_plan(f, wins, scratched, stake="元の金額")
        moved = f.get("付け替え") or {}
        top = h.loc[h["着順"].isin([1, 2, 3])].sort_values("着順")
        rows.append({**base, **s, "着順": "-".join(str(int(x)) for x in top["馬番"]),
                     "付け替えた点数": moved.get("点数", 0), "元の金額での払戻": orig["払戻"], "元の金額での熱い": orig["熱い"],
                     "照合": "済"})
        if drift is not None:
            drift += odds_drift_rows(f, realodds.load_race_odds(realodds.odds.odds_dir(data_dir), rid, final_only=True,
                                                                 require_win=False))
    return pd.DataFrame(rows)


def score_summary(races: pd.DataFrame, box: pd.DataFrame | None = None) -> pd.DataFrame:
    from . import trifecta
    out = []
    done = races.loc[races["照合"] == "済"] if not races.empty else races
    if not done.empty:
        n, hot = len(done), int(done["熱い"].sum())
        lo, hi = trifecta.wilson_interval(hot, n)
        out.append({"買い方": "F（券種混合・市場＋3b・余裕×1.4・15点まで）", "レース数": n, "熱い当たり": hot,
                    "達成率": hot / n, "下限": lo, "上限": hi, "的中": int(done["的中"].sum()),
                    "投資": int(done["投資"].sum()), "払戻": float(done["払戻"].sum()), "返還": int(done["返還"].sum()),
                    "回収率": float((done["払戻"].sum() + done["返還"].sum()) / done["投資"].sum()),
                    "予測の達成確率（平均）": float(done["予測の達成確率"].mean())})
        if "元の金額での熱い" in done.columns:
            hot0 = int(done["元の金額での熱い"].fillna(False).astype(bool).sum())
            lo0, hi0 = trifecta.wilson_interval(hot0, n)
            out.append({"買い方": "（参考）F の付け替える前の金額", "レース数": n, "熱い当たり": hot0, "達成率": hot0 / n,
                        "下限": lo0, "上限": hi0, "払戻": float(done["元の金額での払戻"].sum())})
    if box is not None and not box.empty:
        b = box.loc[box["照合"] == "済"]
        if not b.empty:
            n, hot = len(b), int(b["熱い"].sum())
            lo, hi = trifecta.wilson_interval(hot, n)
            out.append({"買い方": "今の6頭BOX（predict --sheet の最終の予測。同じレース）", "レース数": n, "熱い当たり": hot,
                        "達成率": hot / n, "下限": lo, "上限": hi, "的中": int(b["的中"].sum()),
                        "投資": int(b["投資"].sum()), "払戻": float(b["払戻"].sum()),
                        "回収率": float(b["払戻"].sum() / b["投資"].sum()) if b["投資"].sum() else np.nan})
    return pd.DataFrame(out)


REPLAY_LABEL = "ドライラン（本番の自動実行ではない）"


def collect_finals(replay: bool = False, dates=None) -> list[dict]:
    """保存した最終の買い目。replay=True ならドライランの分（dates で日付を絞る）。"""
    base = raceday_dir() / "replay" if replay else raceday_dir()
    out = []
    for p in sorted(base.glob("2*/*/final.json")):
        if dates is not None and p.parent.parent.name not in set(dates):
            continue
        f = read_json(p)
        if f:
            out.append(f)
    return out


# ---------------------------------------------------------------------------
# コマンド
# ---------------------------------------------------------------------------
def _tomorrow() -> str:
    return (datetime.now() + timedelta(days=1)).strftime("%Y%m%d")


def record_box_prediction(date: str, data_dir=None, run=None) -> int:
    """今の6頭BOX の予想を、ふだんの `py -m src.v6 predict --date … --sheet` と同じ形で記録する（predict の動きは変えずに呼ぶだけ）。"""
    from . import v6
    run = run or v6.main
    argv = (["--data", str(data_dir)] if data_dir else []) + \
        ["predict", "--date", f"{date[:4]}-{date[4:6]}-{date[6:]}", "--sheet"]
    try:
        return int(run(argv) or 0)
    except SystemExit as e:                                # シートの設定が無いなど。CSV は保存済み
        print(f"  predict --sheet の途中で止まりました（予想の CSV は保存されています）: {e}")
        return 1
    except Exception as e:
        print(f"  predict に失敗しました: {type(e).__name__}: {e}")
        return 1


def latest_box(date: str) -> dict[str, list[int]]:
    """その日の重賞の、いちばん新しい predict の予想（CSV）の上位6頭（レースID → 馬番）。"""
    files = sorted(predict.prediction_dir().glob(f"predict_{date}_*.csv"))
    if not files:
        return {}
    t = pd.read_csv(files[-1], dtype={"レースID": str}, encoding="utf-8-sig")
    t = t.loc[pd.to_numeric(t["予測順位"], errors="coerce") <= predict.BOX_SIZE]
    out = {}
    for rid, g in t.groupby("レースID"):
        posts = pd.to_numeric(g.sort_values("予測順位")["馬番"], errors="coerce").dropna().astype(int).tolist()
        if len(posts) >= 3:
            out[str(rid)] = posts
    return out


def make_backups(prep: dict, data_dir=None, source=None, now: datetime | None = None) -> dict[str, str]:
    """前の晩に、予備の買い目を作って <レースID>/backup.json に保存する（当日の買い目を一度も作れなかったときに表示）。

    前の晩に単勝の速報オッズ（前日発売）が取れれば、そのオッズで F（当日の傾向なし）。
    取れなければ、今の6頭BOX の予想（predict の CSV）。どちらも無ければ予備なし。
    """
    date = prep["日付"]
    now = now or datetime.now()
    targets = pd.DataFrame(prep["対象"])
    targets["レースID"] = targets["レースID"].astype(str)
    src = source or LiveSource(date, data_dir, log=lambda *a, **k: None)
    try:
        src.fetch_odds([rt_key(date, r["レースID"]) for r in prep["レース"]], now)
    except Exception:
        pass
    box = latest_box(date)
    out = {}
    for r in prep["レース"]:
        rid = r["レースID"]
        bk = None
        try:
            snap = src.odds(rid, now)
        except Exception:
            snap = None
        if snap and snap.get("単勝"):
            try:
                plan = compute_plan(targets.loc[targets["レースID"] == rid], snap, prep["係数"], None, results_ok=False)
                plan["確率の出し方"] = "前の晩のオッズ（当日の傾向なし・市場だけ）"
                plan.update({"作成時刻": now.strftime("%Y-%m-%d %H:%M:%S"), "発走": post_time(date, r["発走時刻"]).strftime("%H:%M"),
                             "段階": "予備", "レース": r})
                when = snap.get("発表") or ""
                when = f"{when[4:6]}:{when[6:]} 発表" if len(when) == 8 else (snap.get("取得時刻") or "")[5:16]
                bk = {"作り方": f"前の晩のオッズ（{when}）で F", "買い目": plan}
            except Exception:
                bk = None
        if bk is None and rid in box:
            bk = {"作り方": "今のモデルの6頭BOX（前の晩にオッズが無かったため）", "BOX": box[rid]}
        if bk:
            bk["作成"] = now.strftime("%Y-%m-%d %H:%M:%S")
            write_json(day_dir(date) / rid / "backup.json", bk)
            out[rid] = bk["作り方"]
    return out


def cleanup_old_tasks(today: str, run=None) -> list[str]:
    """過去の日付のタスク（keiba_raceday_YYYYMMDD で、その日が過ぎたもの）を削除する。"""
    import re
    import subprocess
    run = run or (lambda cmd: subprocess.run(cmd, capture_output=True, text=True))
    r = run(["schtasks", "/query", "/fo", "csv", "/nh"])
    names = sorted(set(re.findall(r"(" + TASK_PREFIX + r"(\d{8}))", getattr(r, "stdout", "") or "")))
    removed = []
    for name, d in names:
        if d < today and getattr(run(["schtasks", "/delete", "/tn", name, "/f"]), "returncode", 1) == 0:
            removed.append(name)
    return removed


def _cmd_prep(args) -> int:
    date = args.date or _tomorrow()
    p = prep_live(date, args.data, refit=args.refit)
    if p is None:
        return 1
    if args.k is not None or args.m is not None:          # 練習用に、固定せずに k・m を変える
        if args.k is not None:
            p["係数"]["k"] = args.k
        if args.m is not None:
            p["係数"]["m"] = args.m
        write_json(day_dir(date) / "prep.json", p)
    if args.fill is not None:                               # v24：練習の日だけ F'（入れ替え）を切り替える
        p["係数"]["入れ替え"] = args.fill == "on"
        write_json(day_dir(date) / "prep.json", p)
    if args.final_minutes is not None:                      # v19：練習の日だけ最終の時刻を変える
        p["係数"]["最終の分前"] = check_final_minutes(args.final_minutes)
        write_json(day_dir(date) / "prep.json", p)
    k, m = plan_settings(p["係数"])
    fb = final_minutes(p["係数"])
    print(f"最初の金額の余裕 k = {k:.2f}・付け替えの目標 m = {m:.2f}{'（今の既定）' if (k, m) == (MARGIN, 1.0) else ''}"
          f"・最終は発走 {fb} 分前{'（今の既定）' if fb == FINAL_BEFORE else ''}"
          f"・買い方 {'F（今の既定）' if not fill_on(p['係数']) else 'F（15点で予算が余ったら入れ替え）'}")
    try:
        day_schedule(date, args.data)                     # v12：当日、全レースの20分前ごろのオッズを集めるための一覧
    except Exception as e:
        print(f"  （全レースの一覧を作れませんでした。当日に作り直します: {type(e).__name__}）")
    if args.schedule and not args.no_predict:
        print(f"\n[raceday] 今の6頭BOX の予想を記録します（py -m src.v6 predict --date … --sheet と同じ）...")
        record_box_prediction(date, args.data)
    if not args.no_backup:
        made = make_backups(p, args.data)
        print(f"\n[raceday] 予備の買い目: " + (" / ".join(f"{rid[-2:]}R {how}" for rid, how in made.items()) if made
                                         else "作れませんでした（前の晩のオッズも 6頭BOX の予想も無い）"))
    c = p["係数"]
    print(f"{date} の重賞 {len(p['レース'])} レースの準備を保存しました: {day_dir(date) / 'prep.json'}")
    for r in p["レース"]:
        print(f"  {r['競馬場名']}{int(r['レースID'][-2:])}R {r['競走名']}（{r['グレード']}）発走 {r['発走時刻'][:2]}:{r['発走時刻'][2:]}"
              f"  {r['頭数']}頭")
    print(f"係数: β {', '.join(f'{b:.4f}' for b in c['β'])}  γ {c['γ']:.2f}  δ {c['δ']:.2f}"
          f"（{c['期間'][0]}〜{c['期間'][1]} の平場 {c['推定レース数']:,} レース{'・固定' if c.get('固定') else ''}）")
    if args.schedule:
        return _schedule(date, p, args)
    print(f"タスクの登録: py -m src.raceday schedule --date {date}")
    return 0


def _schedule(date: str, prep: dict, args) -> int:
    if sys.platform != "win32":
        xml = task_xml(date, prep, _pythonw(), str(REPO), args.start)
        path = day_dir(date) / "task.xml"
        path.write_text(xml, encoding="utf-16")
        print(f"Windows ではないので登録はしません（定義だけ保存: {path}）")
        return 0
    removed = cleanup_old_tasks(datetime.now().strftime("%Y%m%d"))
    if removed:
        print(f"過去の日付のタスクを削除しました: {', '.join(removed)}")
    r = install_task(date, prep, start_hhmm=args.start)
    if r[2].returncode != 0:
        print(f"タスクの登録に失敗しました: {r[2].stderr or r[2].stdout}")
        print("「アクセスが拒否されました」なら、PowerShell を「管理者として実行」して同じコマンドを")
        return 1
    print(f"タスク「{r[0]}」を登録しました（{args.start[:2]}:{args.start[2:]} から10分おき＋各重賞の発走60分前・"
          f"{final_minutes(prep.get('係数'))}分前）。"
          f"確認: schtasks /query /tn {r[0]}  削除: py -m src.raceday schedule --date {date} --remove")
    return 0


def _cmd_schedule(args) -> int:
    date = args.date or _tomorrow()
    if args.remove:
        if sys.platform != "win32":
            print("Windows ではないので何もしません")
            return 0
        r = remove_task(date)
        print("削除しました" if r.returncode == 0 else f"削除に失敗: {r.stderr or r.stdout}")
        return r.returncode
    prep = read_json(day_dir(date) / "prep.json")
    if prep is None:
        print(f"先に py -m src.raceday prep --date {date} を")
        return 1
    return _schedule(date, prep, args)


class _Tee:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def write(self, s):
        self.f.write(s)
        self.f.flush()

    def flush(self):
        self.f.flush()


# ---------------------------------------------------------------------------
# v14：止まらない・眠らない・止まったら分かる
# ---------------------------------------------------------------------------
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
KEEPAWAKE_AFTER_MIN = 10          # 最後の発走のこの分あとまで、待機中のスリープを防ぐ


def start_watchdog(limit: float = RUN_LIMIT_SEC, clock=time.time, exit_fn=None, interval: float = 2.0, log=print):
    """壁の時計（スリープ中も進む）で、実行が limit 秒を超えたらプロセスを終える。スリープ明けに止まっていた回もすぐ終わるので、
    待たされていた次の回（発走60分前・20分前など）がすぐ動く。"""
    import os
    import threading
    exit_fn = exit_fn or (lambda code: os._exit(code))
    t0 = clock()
    stop = threading.Event()

    def watch():
        while not stop.wait(interval):
            if clock() - t0 > limit:
                try:
                    log(f"!!!!! 1回の実行の上限（{limit:.0f} 秒）を超えたので打ち切ります"
                        f"（スリープ明けか、取り込みが止まった。保存した買い目はそのまま）")
                    sys.stdout.flush()
                except Exception:
                    pass
                exit_fn(3)
                return
    th = threading.Thread(target=watch, daemon=True)
    th.start()
    return stop


def keep_system_awake(on: bool = True) -> bool:
    """Windows に「システムを起こしておく」を求める（このプロセスが終わるか、on=False で戻す）。画面は消えてよい。"""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
        return True
    except Exception:
        return False


def keepawake_path(date: str) -> Path:
    return day_dir(date) / "keepawake.json"


def ensure_keepawake(date: str, prep: dict, now: datetime, spawn=None) -> bool:
    """重賞のある日、最後の発走の 10 分あとまで待機中のスリープを防ぐ小さなプロセスを、動いていなければ起こす。"""
    posts = [post_time(date, r["発走時刻"]) for r in prep.get("レース", [])]
    if not posts:
        return False
    until = max(posts) + timedelta(minutes=KEEPAWAKE_AFTER_MIN)
    if now >= until:
        return False
    hb = read_json(keepawake_path(date))
    if hb:
        try:
            if (datetime.now() - datetime.strptime(hb["heartbeat"], "%Y-%m-%d %H:%M:%S")).total_seconds() < 120:
                return False                                    # もう動いている
        except (KeyError, ValueError):
            pass
    if spawn is None:
        if sys.platform != "win32":
            return False
        import subprocess
        DETACHED, NEW_GROUP = 0x00000008, 0x00000200

        def spawn(argv):
            subprocess.Popen([_pythonw()] + argv, cwd=str(REPO), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=DETACHED | NEW_GROUP, close_fds=True)
    spawn(["-m", "src.raceday", "keepawake", "--date", date, "--until", until.strftime("%H%M")])
    write_json(keepawake_path(date), {"heartbeat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "起こした": "update",
                                      "まで": until.strftime("%H:%M")})
    return True


def _cmd_keepawake(args) -> int:
    """待機中のスリープを防ぐ（最後の発走の 10 分あとまで）。update が起こす。ふたを閉じたときのスリープは防げない。"""
    until = post_time(args.date, args.until)
    keep_system_awake(True)
    while datetime.now() < until:
        write_json(keepawake_path(args.date), {"heartbeat": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                               "まで": until.strftime("%H:%M")})
        time.sleep(30)
    keep_system_awake(False)
    return 0


def wait_for_network(probe=None, max_wait: float = NET_WAIT_SEC, step: float = 10, sleep=time.sleep) -> bool:
    """インターネットにつながるまで、最大 max_wait 秒待つ（スリープ明けの Wi-Fi がまだつながっていないとき）。"""
    probe = probe or (lambda: net_time_utc() is not None or net_time_utc("https://www.jra.go.jp") is not None)
    waited = 0.0
    while True:
        if probe():
            return True
        if waited >= max_wait:
            return False
        sleep(step)
        waited += step


def note_gap(date: str, now: datetime) -> str | None:
    """前回の実行から GAP_WARN_MIN 分以上空いていたら、止まっていた可能性として記録して返す。"""
    path = day_dir(date) / "last_run.json"
    last = read_json(path)
    write_json(path, {"実行時刻": now.strftime("%Y-%m-%d %H:%M:%S")})
    if not last:
        return None
    try:
        t = datetime.strptime(last["実行時刻"], "%Y-%m-%d %H:%M:%S")
    except (KeyError, ValueError):
        return None
    # v15：レースの日の 9:00 以降の間隔だけを見る（前の晩に試しで動かした回からの間隔は数えない）
    day_start = post_time(date, SCHEDULE_START)
    if t < day_start or now < day_start:
        return None
    if (now - t).total_seconds() < GAP_WARN_MIN * 60:
        return None
    msg = f"PC が眠っていた／止まっていた可能性（{t:%H:%M}〜{now:%H:%M}。{(now - t).total_seconds() / 60:.0f} 分あいた）"
    gaps = read_json(day_dir(date) / "gaps.json") or []
    write_json(day_dir(date) / "gaps.json", gaps + [{"から": t.strftime("%H:%M"), "まで": now.strftime("%H:%M")}])
    return msg


def _cmd_update(args) -> int:
    if args.log_file:
        sys.stdout = sys.stderr = _Tee(Path(args.log_file))
    date = args.date or datetime.now().strftime("%Y%m%d")
    print(f"\n===== {datetime.now():%Y-%m-%d %H:%M:%S} update {date} =====")
    prep = read_json(day_dir(date) / "prep.json")
    if prep is None:
        print(f"前の晩の準備がありません（py -m src.raceday prep --date {date}）")
        return 1
    watchdog = start_watchdog()                           # v14：1回の実行は RUN_LIMIT_SEC 秒まで（スリープ明けで止まった回もすぐ終わる）
    keep_system_awake(True)                               # v14：この回の実行中は PC を眠らせない
    try:
        return _update_body(args, date, prep)
    finally:
        watchdog.set()
        keep_system_awake(False)


def _update_body(args, date: str, prep: dict) -> int:
    clock = check_clock() if not args.now else Clock(datetime.now(), _parse_now(date, args.now), None)
    network_ok = True
    if not args.now and clock.offset_min is None:
        print("  インターネットの時刻が取れません。ネットにつながるのを待ちます（最大 60 秒）...")
        network_ok = wait_for_network()
        if network_ok:
            clock = check_clock()
        else:
            clock.warnings.append("ネットにつながっていない（60 秒待ってもつながらなかった）。この回は速報を取らずに、前の買い目のままにしています")
    gap = note_gap(date, clock.now)
    if gap:
        clock.warnings.append(gap)
    for w in clock.warnings:
        print(f"!!!!! 警告: {w}")
    now = clock.now
    if not args.now:
        try:
            ensure_keepawake(date, prep, now)
        except Exception as e:
            print(f"  （待機中のスリープを防ぐ仕組みを動かせませんでした: {type(e).__name__}: {e}）")
    source = LiveSource(date, args.data)
    source.network_ok = network_ok
    logs = run_once(prep, source, now, clock)
    if logs and logs[0].get("結果"):
        print(f"  当日の結果: {logs[0]['結果']}（取得 {source.timing.get('結果の取得（秒）', '')}秒）")
    if logs and logs[0].get("オッズ"):
        print(f"  オッズ: {logs[0]['オッズ']}（取得 {source.timing.get('オッズの取得（秒）', '')}秒）")
    for row in logs:
        print(f"  {row['レースID']} 発走 {row['発走']}（{row['分前']:.0f}分前・{row['段階']}）: {row.get('結果の要約', '')}"
              f"  [{row.get('確率の出し方', '')}]  当日の傾向に使ったレース: {row.get('使ったレース') or 'なし'}")
    if not args.no_sheet:
        try:
            print(f"  シート「{write_sheet(prep, clock=clock)}」に書きました")
        except SystemExit as e:
            print(f"  シートに書けませんでした: {e}")
        except Exception as e:
            print(f"  シートに書けませんでした（保存した買い目は残っています）: {type(e).__name__}: {e}")
        try:                                                # v16：スマホ用タブ（失敗しても買い目の保存・詳しいタブには影響しない）
            print(f"  シート「{write_mobile(prep, clock=clock)}」に書きました")
        except SystemExit as e:
            print(f"  スマホ用タブに書けませんでした: {e}")
        except Exception as e:
            print(f"  スマホ用タブに書けませんでした（保存した買い目は残っています）: {type(e).__name__}: {e}")
        try:                                                # v17：ウェブアプリの画面用データ（失敗しても買い目の保存・他のタブには影響しない）
            print(f"  シート「{write_app(prep, clock=clock)}」に画面用のデータを書きました")
        except SystemExit as e:
            print(f"  画面用のデータを書けませんでした: {e}")
        except Exception as e:
            print(f"  画面用のデータを書けませんでした（保存した買い目・他のタブは残っています）: {type(e).__name__}: {e}")
    drift_hung = False
    if not args.no_drift and network_ok:
        # v12：重賞の処理とシートが終わったあとに、20分前ごろのオッズを集める（失敗しても止めない。v14：30 秒まで）
        try:
            done, c = call_with_timeout(lambda: collect_drift_odds(date, now, args.data), 30)
            if not done:
                drift_hung = True
                raise TimeoutError("30 秒で終わらなかった")
            if c["レース"]:
                print(f"  20分前ごろのオッズを集めました: {c['レース']} レース・{c.get('レコード', 0)} レコード（{c.get('秒', '')}秒）")
        except Exception as e:
            print(f"  20分前ごろのオッズを集められませんでした（買い目には影響なし）: {type(e).__name__}: {e}")
            try:
                append_csv(day_dir(date) / "drift_errors.csv", [{"実行時刻": now.strftime("%Y-%m-%d %H:%M:%S"),
                                                                 "エラー": f"{type(e).__name__}: {e}"}])
            except Exception:
                pass
    if not args.no_drift and network_ok and not drift_hung:
        # v19：続けて10分前ごろのオッズも集める（20分前の分が時間内に終わったときだけ。JV-Link を同時に2つ使わないため）
        try:
            done, c = call_with_timeout(lambda: collect_drift_odds(date, now, args.data, at="10"), DRIFT10_TIMEOUT)
            if not done:
                raise TimeoutError(f"{DRIFT10_TIMEOUT} 秒で終わらなかった")
            if c["レース"]:
                print(f"  10分前ごろのオッズを集めました: {c['レース']} レース・{c.get('レコード', 0)} レコード（{c.get('秒', '')}秒）")
        except Exception as e:
            print(f"  10分前ごろのオッズを集められませんでした（買い目には影響なし）: {type(e).__name__}: {e}")
            try:
                append_csv(day_dir(date) / "drift_errors.csv", [{"実行時刻": now.strftime("%Y-%m-%d %H:%M:%S"),
                                                                 "エラー": f"10分前: {type(e).__name__}: {e}"}])
            except Exception:
                pass
    return 0


# ---------------------------------------------------------------------------
# v12 2：20分前ごろのオッズのデータ集め（全レース。本来の処理のあとに、失敗しても止めない）
# ---------------------------------------------------------------------------
DRIFT_WINDOW = (15, 25)          # 発走まで 15〜25 分のレース
DRIFT10_WINDOW = (5, 15)         # v19：発走まで 5〜15 分のレース（15 ちょうどは 20分前の方に入れる）
DRIFT10_TIMEOUT = 25             # v19：10分前ごろのオッズ集めの時間の上限（秒）
DRIFT_KINDS = {"20": {"dir": "rt_drift", "done": "drift_collected.csv", "tag": "_drift_", "名前": "20分前"},
               "10": {"dir": "rt_drift10", "done": "drift10_collected.csv", "tag": "_drift10_", "名前": "10分前"}}


def drift_dir(data_dir, date: str, at: str = "20") -> Path:
    """集めた20分前ごろ（at="10" なら10分前ごろ）のオッズの保存先（重賞の買い目に使う rt とは別にする）。"""
    return realodds.odds.odds_dir(data_dir) / DRIFT_KINDS[at]["dir"] / date


def _in_drift_window(m: float, at: str) -> bool:
    if at == "10":
        return DRIFT10_WINDOW[0] <= m < DRIFT10_WINDOW[1]
    return DRIFT_WINDOW[0] <= m <= DRIFT_WINDOW[1]


def day_schedule(date: str, data_dir=None) -> pd.DataFrame:
    """その日の全レース（レースID・JVRTOpen のキー・発走）。初回だけ RA.csv から作って data/raceday/<日付>/all_races.csv に保存。"""
    path = day_dir(date) / "all_races.csv"
    if path.exists():
        return pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    from . import results
    sch = results.race_schedule(jvmap.load_raw(data_dir, record_types=("RA",)))
    sch = sch.loc[pd.to_datetime(sch["レース日付"]) == pd.Timestamp(date)]
    t = pd.DataFrame({"レースID": sch["レースID"].astype(str), "キー": [rt_key(date, r) for r in sch["レースID"].astype(str)],
                      "発走": pd.to_datetime(sch["発走日時"]).dt.strftime("%H%M")}).drop_duplicates("レースID")
    t.to_csv(path, index=False, encoding="utf-8-sig")
    return t


def collect_drift_odds(date: str, now: datetime, data_dir=None, fetch=None, schedule: pd.DataFrame | None = None,
                       at: str = "20") -> dict:
    """発走まで 15〜25 分（at="10" なら 5〜15 分。v19）のレース（まだ取っていないもの）の 0B30 を取って保存する。各レース1回。"""
    from . import jvlink
    limit = 20 if at == "20" else DRIFT10_TIMEOUT - 7
    fetch = fetch or (lambda keys: jvlink.fetch_rt_odds(keys, dataspec="0B30", out_dir=data_dir, date=date,
                                                        log=lambda *a, **k: None, deadline=time.time() + limit,
                                                        max_same_errors=MAX_SAME_ERRORS))
    sch = schedule if schedule is not None else day_schedule(date, data_dir)
    done_path = day_dir(date) / DRIFT_KINDS[at]["done"]
    done = set(pd.read_csv(done_path, dtype=str, encoding="utf-8-sig")["レースID"]) if done_path.exists() else set()
    rows = []
    for _, r in sch.iterrows():
        m = (post_time(date, r["発走"]) - now).total_seconds() / 60
        if _in_drift_window(m, at) and r["レースID"] not in done:
            rows.append({"レースID": r["レースID"], "キー": r["キー"], "分前": round(m, 1)})
    if not rows:
        return {"レース": 0}
    t0 = time.perf_counter()
    c = fetch([x["キー"] for x in rows])
    # fetch_rt_odds は rt/<日付> に書くので、集めた分は rt_drift/<日付> に移す（重賞の買い目の読み込みと混ぜない）
    moved = []
    dst = drift_dir(data_dir, date, at)
    dst.mkdir(parents=True, exist_ok=True)
    for f in c.get("保存ファイル", []):
        f = Path(f)
        if f.exists():
            target = dst / f.name.replace("_0B30_", DRIFT_KINDS[at]["tag"])
            f.replace(target)
            moved.append(str(target))
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    append_csv(done_path, [{**x, "取得時刻": stamp, "レコード": c.get("レコード", "")} for x in rows])
    return {"レース": len(rows), "レコード": c.get("レコード", 0), "秒": round(time.perf_counter() - t0, 1), "保存": moved}


def drift_pairs(data_dir=None, since: str | None = None, at: str = "20") -> pd.DataFrame:
    """集めた20分前ごろ（at="10" なら10分前ごろ）のオッズと確定オッズ（fetch-odds で保存）を、全部の組で比べる（1組1行）。

    列の名前は at によらず「20分前のオッズ」（at="10" のときは10分前のオッズが入る）。"""
    base = realodds.odds.odds_dir(data_dir) / DRIFT_KINDS[at]["dir"]
    parts = []
    for d in sorted(base.glob("2*")) if base.exists() else []:
        if since and d.name < since:
            continue
        ids = set()
        for f in d.glob("O*_*.npz"):
            with np.load(f, allow_pickle=False) as z:
                ids |= set(map(str, z["race_id"]))
        for rid in sorted(ids):
            pre = realodds.load_race_odds(d, rid, require_win=False)
            fin = realodds.load_race_odds(realodds.odds.odds_dir(data_dir), rid, final_only=True, require_win=False)
            if not pre or not fin:
                continue
            for kind in realodds.KIND_TYPES:
                if kind not in pre or kind not in fin:
                    continue
                a = pd.DataFrame({"k": [tuple(x) for x in pre[kind][0]], "pre": pre[kind][1] / 100})
                b = pd.DataFrame({"k": [tuple(x) for x in fin[kind][0]], "fin": fin[kind][1] / 100})
                m = a.merge(b, on="k")
                m = m.loc[(m["pre"] > 0) & (m["fin"] > 0)]
                if m.empty:
                    continue
                parts.append(pd.DataFrame({"日付": d.name, "レースID": rid, "券種": kind,
                                           "組": ["-".join(map(str, x)) for x in m["k"]], "20分前のオッズ": m["pre"].to_numpy(),
                                           "確定オッズ": m["fin"].to_numpy()}))
    if not parts:
        return pd.DataFrame(columns=["日付", "レースID", "券種", "組", "20分前のオッズ", "確定オッズ"])
    t = pd.concat(parts, ignore_index=True)
    grades = race_grades(data_dir, set(t["レースID"]))
    t["グレード"] = t["レースID"].map(grades).fillna("")
    t["区分"] = np.where(t["グレード"].isin(config.GRADED_VALUES), "重賞",
                       np.where(t["グレード"] == "不明", "不明", "平場"))
    t["r"] = t["確定オッズ"] / t["20分前のオッズ"]           # 20分前のオッズ = 確定オッズ ÷ r
    t["帯"] = pd.cut(t["20分前のオッズ"], realodds.ODDS_BINS, labels=realodds.ODDS_BIN_LABELS, right=False).astype(str)
    stake = np.ceil(np.round(TARGET / t["20分前のオッズ"] / 100, 6)) * 100
    t["確定でも届く"] = t["確定オッズ"] * stake >= TARGET - 1e-6
    return t


def race_grades(data_dir, race_ids) -> dict[str, str]:
    """レースID → 格付け（G1/G2/G3/G、それ以外は ""）。RA.csv が無ければ "不明"。"""
    try:
        ra = jvmap.central_only(jvmap.dedupe_records(jvmap.load_raw(data_dir, record_types=("RA",))["RA"]))
    except FileNotFoundError:
        return {r: "不明" for r in race_ids}
    races = jvmap.map_races(ra)
    races = races.loc[races["レースID"].astype(str).isin(set(map(str, race_ids)))]
    return dict(zip(races["レースID"].astype(str), races["リステッド・重賞競走"].fillna("").astype(str)))


DRIFT_GROUPS = (("全部", None), ("重賞", "重賞"), ("平場", "平場"), ("G1", "G1"))


def drift_table(pairs: pd.DataFrame) -> pd.DataFrame:
    """券種 × 20分前のオッズの帯ごとのずれ。区分（全部・重賞・平場・G1）ごとに（v15）。"""
    rows = []
    for label, sel in DRIFT_GROUPS:
        if sel is None:
            g0 = pairs
        elif sel == "G1":
            g0 = pairs.loc[pairs.get("グレード", pd.Series("", index=pairs.index)) == "G1"]
        else:
            g0 = pairs.loc[pairs.get("区分", pd.Series("", index=pairs.index)) == sel]
        if g0.empty:
            continue
        rows += _drift_rows(g0, label)
    order = {k: i for i, k in enumerate(realodds.KIND_TYPES)}
    band = {b: i for i, b in enumerate(realodds.ODDS_BIN_LABELS)}
    grp = {g: i for i, (g, _) in enumerate(DRIFT_GROUPS)}
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["区分", "券種", "20分前のオッズの帯"],
                           key=lambda s: s.map(grp) if s.name == "区分" else s.map(order) if s.name == "券種" else s.map(band)) \
        .reset_index(drop=True)


def _drift_rows(pairs: pd.DataFrame, label: str) -> list[dict]:
    rows = []
    for (kind, band), g in pairs.groupby(["券種", "帯"], sort=False):
        lr = np.log(g["r"])
        rows.append({"区分": label, "券種": kind, "20分前のオッズの帯": band, "組の数": len(g), "レース数": g["レースID"].nunique(),
                     "r の中央値（確定÷20分前）": float(g["r"].median()), "r の第1四分位": float(g["r"].quantile(0.25)),
                     "r の第3四分位": float(g["r"].quantile(0.75)), "log r の平均": float(lr.mean()),
                     "log r の標準偏差": float(lr.std()), "確定でも届く割合": float(g["確定でも届く"].mean())})
    return rows


F_BANDS = ("10〜50倍", "50〜100倍", "100〜300倍")      # v19：F がよく買う帯（最終の時刻の決め方で使う）


def drift_compare(p20: pd.DataFrame, p10: pd.DataFrame) -> pd.DataFrame:
    """v19：同じ組で、確定 ÷ 20分前 と 確定 ÷ 10分前 を並べる（区分 × 券種 × 20分前のオッズの帯。両方ある組だけ）。

    「券種 = 4券種（F の帯）」の行は、F がよく買う 10〜300倍 の帯の4券種まとめ（最終の時刻の決め方に使う）。
    """
    if p20.empty or p10.empty:
        return pd.DataFrame()
    b = p10[["レースID", "券種", "組", "20分前のオッズ", "r", "確定でも届く"]].rename(
        columns={"20分前のオッズ": "10分前のオッズ", "r": "r10", "確定でも届く": "届く10"})
    m = p20.merge(b, on=["レースID", "券種", "組"])
    if m.empty:
        return pd.DataFrame()

    def row(label, kind, band, g):
        return {"区分": label, "券種": kind, "20分前のオッズの帯": band, "組の数": len(g), "レース数": g["レースID"].nunique(),
                "r の中央値（確定÷20分前）": float(g["r"].median()), "log r の標準偏差（20分前）": float(np.log(g["r"]).std()),
                "確定でも届く割合（20分前）": float(g["確定でも届く"].mean()),
                "r の中央値（確定÷10分前）": float(g["r10"].median()), "log r の標準偏差（10分前）": float(np.log(g["r10"]).std()),
                "確定でも届く割合（10分前）": float(g["届く10"].mean())}
    rows = []
    for label, sel in DRIFT_GROUPS:
        if sel is None:
            g0 = m
        elif sel == "G1":
            g0 = m.loc[m["グレード"] == "G1"]
        else:
            g0 = m.loc[m["区分"] == sel]
        if g0.empty:
            continue
        for (kind, band), g in g0.groupby(["券種", "帯"], sort=False):
            rows.append(row(label, kind, band, g))
        f = g0.loc[g0["帯"].isin(F_BANDS)]
        if not f.empty:
            rows.append(row(label, "4券種（F の帯）", "10〜300倍", f))
    order = {k: i for i, k in enumerate([*realodds.KIND_TYPES, "4券種（F の帯）"])}
    band = {x: i for i, x in enumerate([*realodds.ODDS_BIN_LABELS, "10〜300倍"])}
    grp = {g: i for i, (g, _) in enumerate(DRIFT_GROUPS)}
    return pd.DataFrame(rows).sort_values(
        ["区分", "券種", "20分前のオッズの帯"],
        key=lambda s_: s_.map(grp) if s_.name == "区分" else s_.map(order) if s_.name == "券種" else s_.map(band)).reset_index(drop=True)


def final10_drift_check(cmp: pd.DataFrame) -> dict | None:
    """決め方の 1：重賞・F の帯（10〜300倍）・4券種まとめ・同じ組で、確定でも届く割合が10分前のほうが高いか。"""
    if cmp is None or cmp.empty:
        return None
    x = cmp.loc[(cmp["区分"] == "重賞") & (cmp["券種"] == "4券種（F の帯）")]
    if x.empty:
        return None
    x = x.iloc[0]
    a, b = float(x["確定でも届く割合（20分前）"]), float(x["確定でも届く割合（10分前）"])
    return {"組の数": int(x["組の数"]), "レース数": int(x["レース数"]), "20分前": a, "10分前": b, "満たす": b > a}


def drift_samples_path() -> Path:
    return raceday_dir() / "drift_samples.csv.gz"


def drift10_samples_path() -> Path:
    """v19：10分前ごろ → 確定 のずれのサンプル（最終を10分前にしたとき、rebalance-decide がこちらを使う）。"""
    return raceday_dir() / "drift10_samples.csv.gz"


SAMPLE_COLUMNS = ["日付", "レースID", "区分", "グレード", "券種", "帯", "組", "r", "当たり", "払戻あり"]


def mark_hits(pairs: pd.DataFrame, payout: pd.DataFrame | None) -> pd.DataFrame:
    """v26：組ごとに「実際に当たった組か」（払戻 HR の当たり組。同着なら複数）と「そのレースの払戻があったか」。"""
    t = pairs.copy()
    if t.empty:
        t["当たり"], t["払戻あり"] = pd.Series(dtype=bool), pd.Series(dtype=bool)
        return t
    hits, have = set(), set()
    if payout is not None and not payout.empty:
        pay = payout.set_index("レースID")
        for rid in t["レースID"].astype(str).unique():
            if rid not in pay.index:
                continue
            have.add(rid)
            row = pay.loc[rid]
            row = row.iloc[0] if isinstance(row, pd.DataFrame) else row
            for kind, d in bets.winning_combos(row).items():
                for c in d:
                    hits.add((rid, kind, "-".join(str(int(x)) for x in c)))

    def key(r):
        h = [int(x) for x in str(r["組"]).split("-")]
        if r["券種"] in ("馬連", "3連複"):
            h = sorted(h)
        return (str(r["レースID"]), r["券種"], "-".join(map(str, h)))
    t["当たり"] = [key(r) in hits for _, r in t.iterrows()] if hits else False
    t["払戻あり"] = t["レースID"].astype(str).isin(have)
    return t


def hit_table(pairs: pd.DataFrame, label: str = "20分前") -> pd.DataFrame:
    """v26 A：区分 × 券種 × 帯ごとに、実際に当たった組と全部の組の log r（中央値・平均）と差。払戻のあるレースだけ。"""
    t = pairs.loc[pairs["払戻あり"].astype(bool)] if "払戻あり" in pairs.columns else pairs.iloc[0:0]
    rows = []
    if t.empty:
        return pd.DataFrame()
    t = t.assign(lr=np.log(t["r"].astype("float64")))
    for (grp, kind, band), g in t.groupby(["区分", "券種", "帯"], sort=False):
        h = g.loc[g["当たり"].astype(bool)]
        rows.append({"時刻": label, "区分": grp, "券種": kind, f"{label}のオッズの帯": band, "全部の組": len(g), "当たった組": len(h),
                     "log r の中央値（全部）": float(g["lr"].median()), "log r の中央値（当たり）": float(h["lr"].median()) if len(h) else np.nan,
                     "中央値の差（当たり − 全部）": float(h["lr"].median() - g["lr"].median()) if len(h) else np.nan,
                     "log r の平均（全部）": float(g["lr"].mean()), "log r の平均（当たり）": float(h["lr"].mean()) if len(h) else np.nan,
                     "平均の差（当たり − 全部）": float(h["lr"].mean() - g["lr"].mean()) if len(h) else np.nan,
                     "確定でも届く割合（当たり）": float(h["確定でも届く"].mean()) if len(h) else np.nan,
                     "確定でも届く割合（全部）": float(g["確定でも届く"].mean())})
    for (grp, kind), g in t.groupby(["区分", "券種"], sort=False):            # 券種ごとまとめ
        h = g.loc[g["当たり"].astype(bool)]
        rows.append({"時刻": label, "区分": grp, "券種": kind, f"{label}のオッズの帯": "（全部の帯）", "全部の組": len(g), "当たった組": len(h),
                     "log r の中央値（全部）": float(g["lr"].median()), "log r の中央値（当たり）": float(h["lr"].median()) if len(h) else np.nan,
                     "中央値の差（当たり − 全部）": float(h["lr"].median() - g["lr"].median()) if len(h) else np.nan,
                     "log r の平均（全部）": float(g["lr"].mean()), "log r の平均（当たり）": float(h["lr"].mean()) if len(h) else np.nan,
                     "平均の差（当たり − 全部）": float(h["lr"].mean() - g["lr"].mean()) if len(h) else np.nan,
                     "確定でも届く割合（当たり）": float(h["確定でも届く"].mean()) if len(h) else np.nan,
                     "確定でも届く割合（全部）": float(g["確定でも届く"].mean())})
    order = {k: i for i, k in enumerate(realodds.KIND_TYPES)}
    band = {b: i for i, b in enumerate([*realodds.ODDS_BIN_LABELS, "（全部の帯）"])}
    out = pd.DataFrame(rows)
    bc = f"{label}のオッズの帯"
    return out.sort_values(["区分", "券種", bc], key=lambda c: c.map(order) if c.name == "券種" else c.map(band) if c.name == bc
                           else c).reset_index(drop=True)


def _load_payout(data_dir) -> pd.DataFrame | None:
    try:
        raw = jvmap.load_raw(data_dir, record_types=("HR",))
        return jvmap.prepare_payout(raw["HR"])
    except Exception as e:
        print(f"  （払戻 HR を読めませんでした。当たった組の印は付けません: {type(e).__name__}: {e}）")
        return None


def _show_hits(ht: pd.DataFrame, label: str) -> None:
    print(f"\n=== v26 A：実際に当たった組と全部の組の r（確定 ÷ {label}）。払戻のあるレースだけ ===")
    if ht.empty:
        print("（当たった組の印がありません）")
        return
    s = ht.copy()
    for c in s.columns:
        if "log r" in c or "差" in c:
            s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}")
        elif "割合" in c:
            s[c] = s[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
    with pd.option_context("display.width", 320, "display.max_columns", 30, "display.max_rows", 300):
        print(s.to_string(index=False))


def _cmd_drift(args) -> int:
    pairs = drift_pairs(args.data, args.since)
    if pairs.empty:
        print("集めた20分前ごろのオッズと確定オッズの組がありません"
              "（当日の自動実行で data\\jvlink\\odds\\rt_drift に集め、月曜の fetch-odds で確定オッズを保存してから）")
        return 1
    t = drift_table(pairs)
    print(f"=== 20分前ごろのオッズ → 確定オッズ（{pairs['日付'].nunique()} 日・{pairs['レースID'].nunique()} レース・"
          f"{len(pairs):,} 組。r = 確定 ÷ 20分前） ===")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
        print(t.to_string(index=False))
    print("    確定でも届く割合 = 20分前のオッズで5万円に届く金額（100円単位で切り上げ）を買ったとき、確定オッズでも5万円以上になる割合")
    print("    区分：全部・重賞（G1/G2/G3/G）・平場・G1 だけ。rebalance-decide の決め方（平場で選ぶ）は変えていない")
    n = pairs.drop_duplicates("レースID")["区分"].value_counts().to_dict()
    print("    レース数: " + " / ".join(f"{k} {v}" for k, v in n.items()))
    t.to_csv(raceday_dir() / "drift_table.csv", index=False, encoding="utf-8-sig")
    payout = _load_payout(args.data)
    pairs = mark_hits(pairs, payout)                     # v26：当たった組の印（rebalance-decide・fill-decide の jusho-hit が使う）
    ht = hit_table(pairs, "20分前")
    _show_hits(ht, "20分前")
    ht.to_csv(raceday_dir() / "drift_hit_table.csv", index=False, encoding="utf-8-sig")
    pairs[SAMPLE_COLUMNS].to_csv(drift_samples_path(), index=False, encoding="utf-8-sig", compression="gzip")
    print(f"\n保存: {raceday_dir() / 'drift_table.csv'}・{drift_samples_path()}（py -m src.v9 rebalance --drift data で使う）")
    p10 = drift_pairs(args.data, args.since, at="10")
    if p10.empty:
        print("\n（10分前ごろのオッズはまだありません。v19 から当日の自動実行で data\\jvlink\\odds\\rt_drift10 に集めます）")
        return 0
    p10 = mark_hits(p10, payout)
    ht10 = hit_table(p10, "10分前")
    _show_hits(ht10, "10分前")
    ht10.to_csv(raceday_dir() / "drift10_hit_table.csv", index=False, encoding="utf-8-sig")
    p10[SAMPLE_COLUMNS].to_csv(drift10_samples_path(), index=False, encoding="utf-8-sig", compression="gzip")
    cmp = drift_compare(pairs, p10)
    print(f"\n=== v19：同じ組で 20分前 と 10分前 を並べる（{p10['レースID'].nunique()} レースに10分前のオッズ。両方ある組だけ。"
          "帯は20分前のオッズで） ===")
    if cmp.empty:
        print("（20分前と10分前の両方がある組がありません）")
        return 0
    with pd.option_context("display.width", 300, "display.max_columns", 30, "display.max_rows", 200):
        print(cmp.to_string(index=False))
    cmp.to_csv(raceday_dir() / "drift_compare_10.csv", index=False, encoding="utf-8-sig")
    chk = final10_drift_check(cmp)
    if chk:
        print(f"\n■ 最終の時刻の決め方の 1（重賞・10〜300倍・4券種まとめ・{chk['組の数']:,} 組・{chk['レース数']} レース）："
              f"確定でも届く割合 20分前 {chk['20分前']:.1%} → 10分前 {chk['10分前']:.1%} → "
              + ("満たす（10分前のほうが高い）" if chk["満たす"] else "満たさない"))
    if "当たり" in p10.columns and p10["当たり"].any():         # 参考：当たった組の「確定でも届く割合」を 20分前・10分前で
        m = pairs.loc[pairs["当たり"].astype(bool), ["レースID", "券種", "組", "確定でも届く", "区分"]].merge(
            p10.loc[p10["当たり"].astype(bool), ["レースID", "券種", "組", "確定でも届く"]], on=["レースID", "券種", "組"],
            suffixes=("（20分前）", "（10分前）"))
        if not m.empty:
            print("\n（参考・決め方には使わない）当たった組の「確定でも届く割合」：同じ組で 20分前 → 10分前")
            for grp, g in m.groupby("区分"):
                print(f"  {grp}：{len(g)} 組　{g['確定でも届く（20分前）'].mean():.1%} → {g['確定でも届く（10分前）'].mean():.1%}")
    print(f"保存: {raceday_dir() / 'drift_compare_10.csv'}・{drift10_samples_path()}・drift_hit_table.csv・drift10_hit_table.csv")
    return 0


# ---------------------------------------------------------------------------
# v15：全レースの練習の記録（月曜に。集めた20分前ごろのオッズで、本番と同じ F を作り、実際の払戻で答え合わせ）
# ---------------------------------------------------------------------------
PRACTICE_REFERENCE = {"平場": {"F": 0.1191, "付け替え・ずれあり": 0.1257},
                      "重賞（参考）": {"F": 0.1114, "付け替え・ずれあり": 0.1164}}
PRACTICE_ALARM_UPPER = 0.09      # 平場の通算の Wilson 区間の上限がこれを下回ったら、仕組みのバグや前提の違いを探す
PRACTICE_SHEET_TITLE = "練習（全レース）"


def practice_dir() -> Path:
    d = raceday_dir() / "practice"
    d.mkdir(parents=True, exist_ok=True)
    return d


def parse_dates(spec: str) -> list[str]:
    """"20261115" / "20261107,20261108" / "20261107-20261115"（範囲）→ 日付の一覧。"""
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            d = pd.Timestamp(a)
            while d <= pd.Timestamp(b):
                out.append(f"{d:%Y%m%d}")
                d += pd.Timedelta(days=1)
        else:
            out.append(part)
    return sorted(set(out))


def drift_race_ids(data_dir, date: str, at: str = "20") -> set[str]:
    ids: set[str] = set()
    d = drift_dir(data_dir, date, at)
    for f in d.glob("O1_*.npz") if d.exists() else []:
        with np.load(f, allow_pickle=False) as z:
            ids |= set(map(str, z["race_id"]))
    return ids


def practice_day(ds, raw: dict, date: str, data_dir=None, refit: bool = False, verbose: bool = True,
                 at: str = "20", only: set | None = None, plans_name: str = "plans.json") -> tuple[pd.DataFrame, dict]:
    """1日分：平地の全レースのうち、集めた20分前ごろのオッズがあるレースで F を作り、実際の払戻で答え合わせ。

    係数はその日の prep.json（あれば）、無ければ前日までの平場で推定。当日の傾向は確定データに本番と同じ決まり（40分以上前）を当てはめる。
    """
    from . import results
    rr = ds.race_result
    day = rr.loc[pd.to_datetime(rr["レース日付"]) == pd.Timestamp(date)]
    day = day.loc[day["芝・ダート区分"].isin(["芝", "ダート"])]               # 障害は除く
    have = drift_race_ids(data_dir, date, at)
    if only is not None:
        have &= set(only)
    ids = [r for r in day["レースID"].astype(str).unique() if r in have]
    info = {"日付": date, "平地のレース": int(day["レースID"].nunique()), "20分前のオッズあり": len(ids)}
    if not ids:
        return pd.DataFrame(), info
    prep = read_json(day_dir(date) / "prep.json")
    coefs = prep["係数"] if prep and prep.get("係数") else load_or_fit_coefs(ds, date, refit, verbose)
    info["係数"] = "その日の prep.json" if prep and prep.get("係数") else f"{coefs['期間'][0]}〜{coefs['期間'][1]} の平場で推定"
    k, m = plan_settings(coefs)
    info["k・m"] = f"k = {k:.1f}・m = {m:.2f}"
    tg = predict.blank_results(day.loc[day["レースID"].astype(str).isin(set(ids))])
    tg = tg.assign(脚質スコア=style_scores(rr, tg), 着順=np.nan)
    tg["レースID"] = tg["レースID"].astype(str)
    res = results.race_results(raw, ids)
    payout = jvmap.prepare_payout(raw["HR"]).set_index("レースID")
    rows, plans, skipped = [], [], {"オッズが読めない・買い目を作れない": 0, "結果・払戻が無い": 0}
    for rid in ids:
        snap = realodds.load_race_odds(drift_dir(data_dir, date, at), rid)
        race = tg.loc[tg["レースID"] == rid]
        if not snap or race.empty:
            skipped["オッズが読めない・買い目を作れない"] += 1
            continue
        snap["出どころ"] = f"集めた{DRIFT_KINDS[at]['名前']}ごろのオッズ（{DRIFT_KINDS[at]['dir']}）"
        try:
            plan = compute_plan(race, snap, coefs, day, results_ok=True)
        except Exception:
            skipped["オッズが読めない・買い目を作れない"] += 1
            continue
        h = res.loc[res["レースID"] == rid]
        if h.empty or rid not in payout.index:
            skipped["結果・払戻が無い"] += 1
            continue
        scratched = {int(x) for x in h.loc[h["異常区分"].isin(results.REFUND_IJYO), "馬番"].dropna()}
        wins = bets.winning_combos(payout.loc[rid])
        sc = score_plan(plan, wins, scratched)
        orig = score_plan(plan, wins, scratched, stake="元の金額")
        r0 = race.iloc[0]
        grade = str(r0["リステッド・重賞競走"]) if pd.notna(r0["リステッド・重賞競走"]) else ""
        rows.append({"日付": date, "レースID": rid, "場": r0["競馬場名"], "R": int(rid[-2:]), "レース名": r0["競走名"],
                     "区分": "重賞（参考）" if grade in config.GRADED_VALUES else "平場", "グレード": grade,
                     "芝ダ": r0["芝・ダート区分"], "点数": plan["点数"], "投資": sc["投資"], "払戻": sc["払戻"], "返還": sc["返還"],
                     "的中": sc["的中"], "熱い": sc["熱い"], "当たったのに届かず": bool(sc["的中"] and not sc["熱い"]),
                     "予測の達成確率": plan["予測の達成確率"], "今の買い目の5万円の熱さ": plan["熱さ"][int(TARGET)],
                     "付け替えた点数": plan["付け替え"]["点数"], "元の金額での払戻": orig["払戻"], "元の金額での熱い": orig["熱い"],
                     "確率の出し方": plan["確率の出し方"], "使ったレース": "・".join(plan["使ったレース"]),
                     "オッズの取得時刻": plan["オッズの取得時刻"], "k": k, "m": m})
        plans.append(plan)
    info.update(skipped)
    write_json(practice_dir() / date / plans_name, plans)
    return pd.DataFrame(rows), info


def save_practice(new: pd.DataFrame) -> pd.DataFrame:
    """記録を積み上げる。同じレースID は新しい方で置き換える（同じ日を2回回しても二重に数えない）。"""
    path = practice_dir() / "records.csv"
    old = pd.read_csv(path, dtype={"レースID": str, "日付": str}, encoding="utf-8-sig") if path.exists() else pd.DataFrame()
    if not new.empty:
        new = new.astype({"レースID": str, "日付": str})
        old = old.loc[~old["レースID"].isin(set(new["レースID"]))] if not old.empty else old
    allr = pd.concat([old, new], ignore_index=True) if not old.empty else new
    if not allr.empty:
        allr = allr.sort_values(["日付", "レースID"]).reset_index(drop=True)
        allr.to_csv(path, index=False, encoding="utf-8-sig")
    return allr


def practice_summary(records: pd.DataFrame) -> pd.DataFrame:
    from . import trifecta
    out = []
    for kind in ("平場", "重賞（参考）"):
        g = records.loc[records["区分"] == kind] if not records.empty else records
        if g is None or g.empty:
            continue
        n = len(g)
        hot = int(g["熱い"].astype(bool).sum())
        lo, hi = trifecta.wilson_interval(hot, n)
        hot0 = int(g["元の金額での熱い"].astype(bool).sum())
        ref = PRACTICE_REFERENCE[kind]
        out.append({"区分": kind, "日数": g["日付"].nunique(), "レース数": n, "熱い当たり": hot, "熱い当たりの割合": hot / n,
                    "下限": lo, "上限": hi, "予測の達成確率（平均）": float(g["予測の達成確率"].mean()),
                    "的中したレース": int(g["的中"].astype(bool).sum()),
                    "当たったのに届かず": int(g["当たったのに届かず"].astype(bool).sum()),
                    "付け替える前の金額での熱い当たりの割合": hot0 / n,
                    "検証（F）": ref["F"], "検証（付け替え・ずれあり）": ref["付け替え・ずれあり"]})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# v19 1：「当たったのに5万円に届かない」の調査（記述だけ。F・当日の仕組みは変えない）
# ---------------------------------------------------------------------------
EXPLAIN_F_BAND = ("10〜50倍", "50〜100倍", "100〜300倍")      # F がよく買う帯（当たった組と全部の組の r を比べる範囲）
ODDS_MATCH_TOL = 0.051                                        # 倍。保存したオッズは 0.1 倍刻み


def _combo_key(kind: str, horses) -> tuple:
    h = tuple(int(x) for x in horses)
    return tuple(sorted(h)) if kind in ("馬連", "3連複") else h


def _odds_lookup(snap: dict | None, kind: str) -> dict:
    """スナップショットの券種 → {組: オッズ（倍）}。"""
    if not snap or kind not in snap:
        return {}
    combos, pay = snap[kind]
    return {_combo_key(kind, c): float(v) / 100 for c, v in zip(combos, pay)}


def _minutes_before(date: str, hhmm, when: datetime | None) -> float | None:
    if when is None or hhmm is None or str(hhmm) in ("", "nan"):
        return None
    return round((post_time(date, str(hhmm).zfill(4)) - when).total_seconds() / 60, 1)


def _announced_dt(date: str, ann) -> datetime | None:
    a = str(ann or "")
    if len(a) != 8:
        return None
    try:
        return datetime(int(date[:4]), int(a[:2]), int(a[2:4]), int(a[4:6]), int(a[6:]))
    except ValueError:
        return None


def _v9_hit_miss() -> pd.DataFrame:
    """検証（v9 rebalance の保存した表）の平場・k = 1.4：的中したレースのうち 5万円に届かなかった割合。"""
    base = predict.data_root() / "v9" / "rebalance"
    rows = []
    for f in sorted(base.glob("rebalance_*.csv")) if base.exists() else []:
        if "_pivot_" in f.name or f.name.endswith("_drift_draws.csv"):
            continue
        t = pd.read_csv(f, encoding="utf-8-sig")
        need = {"区分", "k", "付け替え", "ずれ", "レース数", "熱い当たりの割合", "当たったのに届かず"}
        if not need <= set(t.columns):
            continue
        t = t.loc[(t["区分"] == "平場") & (np.isclose(t["k"], MARGIN))
                  & t["付け替え"].isin(["付け替えなし", "m = 1.00"])]
        for _, x in t.iterrows():
            n = int(x["レース数"])
            hot = float(x["熱い当たりの割合"]) * n
            miss = float(x["当たったのに届かず"])
            name = "F（確定オッズで評価・付け替えなし）" if x["付け替え"] == "付け替えなし" else \
                f"F・m = 1.00・ずれ{str(x['ずれ'] or '').split('（')[0]}"
            rows.append({"ファイル": f.name, "検証の形": name, "レース数": n, "熱い当たり": round(hot, 1),
                         "当たったのに届かず": round(miss, 1),
                         "的中のうち届かずの割合": miss / (hot + miss) if hot + miss > 0 else np.nan})
    return pd.DataFrame(rows).drop_duplicates(["検証の形", "レース数", "熱い当たり", "当たったのに届かず"]) if rows else pd.DataFrame()


def explain_practice(data_dir=None, dates: list[str] | None = None) -> dict:
    """練習の記録（records.csv と plans.json）から：届かなかったレースの当たった買い目ごとの中身と、バグかずれかを見分けるための確認。"""
    from . import results
    path = practice_dir() / "records.csv"
    if not path.exists():
        return {}
    rec = pd.read_csv(path, dtype={"レースID": str, "日付": str}, encoding="utf-8-sig")
    if dates:
        rec = rec.loc[rec["日付"].isin(set(dates))]
    if rec.empty:
        return {}
    ids = list(rec["レースID"])
    raw = jvmap.load_raw(data_dir, record_types=("RA", "SE", "HR"))
    res = results.race_results(raw, ids)
    payout = jvmap.prepare_payout(raw["HR"]).set_index("レースID")
    fin_dir = realodds.odds.odds_dir(data_dir)
    hits, misses_cause, odd_rows, winners_r, all_r = [], [], [], [], []
    chk = {"買い目": 0, "本物のオッズあり": 0, "本物のオッズなし": 0, "20分前で届いていない": 0,
           "20分前で届いていないのに印が無い": 0, "保存したオッズと違う": 0, "払戻と確定オッズが合わない": 0,
           "記録はあるのに買い目の保存が無いレース": 0}
    timing = []
    for date, g in rec.groupby("日付", sort=True):
        plans = {str(p.get("レースID")): p for p in (read_json(practice_dir() / date / "plans.json") or [])}
        cpath = day_dir(date) / "drift_collected.csv"
        coll = pd.read_csv(cpath, dtype=str, encoding="utf-8-sig").drop_duplicates("レースID").set_index("レースID") \
            if cpath.exists() else pd.DataFrame()
        spath = day_dir(date) / "all_races.csv"
        sch = pd.read_csv(spath, dtype=str, encoding="utf-8-sig").set_index("レースID")["発走"].to_dict() if spath.exists() else {}
        for _, x in g.iterrows():
            rid = x["レースID"]
            plan = plans.get(rid)
            if plan is None:
                chk["記録はあるのに買い目の保存が無いレース"] += 1
                continue
            pre = realodds.load_race_odds(drift_dir(data_dir, date), rid, require_win=False)
            fin = realodds.load_race_odds(fin_dir, rid, final_only=True, require_win=False)
            got = None
            try:
                got = datetime.strptime(str(plan.get("オッズの取得時刻") or "")[:19], "%Y-%m-%d %H:%M:%S")
            except ValueError:
                pass
            post = sch.get(rid)
            m_coll = float(coll.loc[rid, "分前"]) if not coll.empty and rid in coll.index and str(coll.loc[rid, "分前"]) != "nan" else None
            m_got = _minutes_before(date, post, got)
            m_ann = _minutes_before(date, post, _announced_dt(date, plan.get("オッズの発表")))
            timing.append({"日付": date, "レースID": rid, "区分": x["区分"], "集めたときの分前": m_coll,
                           "オッズを取った時刻の分前": m_got, "オッズの発表の分前": m_ann})
            h = res.loc[res["レースID"] == rid]
            scratched = {int(v) for v in h.loc[h["異常区分"].isin(results.REFUND_IJYO), "馬番"].dropna()} if not h.empty else set()
            wins = bets.winning_combos(payout.loc[rid]) if rid in payout.index else {}
            look_pre = {k: _odds_lookup(pre, k) for k in realodds.KIND_TYPES}
            look_fin = {k: _odds_lookup(fin, k) for k in realodds.KIND_TYPES}
            race_hits = []
            for b in plan["買い目"]:
                kind = b["券種"]
                key = _combo_key(kind, b["馬番"])
                amount = int(b["金額"])
                real = b.get("本物のオッズ")
                chk["買い目"] += 1
                pre_o = look_pre.get(kind, {}).get(key)
                reach_pre = None
                if real is None:
                    chk["本物のオッズなし"] += 1
                else:
                    chk["本物のオッズあり"] += 1
                    if pre_o is None or abs(pre_o - float(real)) > ODDS_MATCH_TOL + 1e-3 * float(real):
                        chk["保存したオッズと違う"] += 1
                        odd_rows.append({"日付": date, "レースID": rid, "券種": kind, "組番": bet_text(b),
                                         "買い目の本物のオッズ": real, "保存した20分前のオッズ": pre_o})
                    reach_pre = float(real) * amount >= TARGET - 1e-6
                    if not reach_pre:
                        chk["20分前で届いていない"] += 1
                        if b.get("届く") is not False:
                            chk["20分前で届いていないのに印が無い"] += 1
                win = wins.get(kind, {}).get(key)
                if not win:
                    continue
                fin_o = look_fin.get(kind, {}).get(key)
                dead = len(wins.get(kind, {})) > 1
                refund = bool(set(int(v) for v in b["馬番"]) & scratched)
                pay = win * amount / 100
                if fin_o is not None and not dead and abs(fin_o * 100 - win) > max(10.0, 0.02 * win):
                    chk["払戻と確定オッズが合わない"] += 1
                orig = int(b.get("元の金額", amount))
                race_hits.append({
                    "日付": date, "レースID": rid, "場": x.get("場", ""), "R": x.get("R", ""), "区分": x["区分"],
                    "届かず": bool(x["当たったのに届かず"]), "券種": kind, "組番": bet_text(b),
                    "金額（付け替え後）": amount, "金額（付け替え前）": orig, "付け替えた": orig != amount,
                    "推定配当（100円）": b.get("推定配当"), "本物のオッズがあった": real is not None,
                    "20分前のオッズ": real, "20分前の払戻見込み": None if real is None else round(float(real) * amount),
                    "20分前で届いていた": reach_pre, "オッズを取った時刻": str(plan.get("オッズの取得時刻") or "")[11:19],
                    "発走の何分前": m_got if m_got is not None else m_coll,
                    "確定オッズ": fin_o, "r（確定÷20分前）": (fin_o / float(real)) if fin_o and real else
                    ((win / 100) / float(real) if real else None),
                    "実際の払戻（100円）": win, "実際の払戻": round(pay), "5万円に足りなかった額": max(0, round(TARGET - pay)),
                    "同着": dead, "返還・取消": refund})
            hits += race_hits
            if x["当たったのに届かず"] and race_hits:
                if any(r["同着"] for r in race_hits):
                    cause = "同着（払戻が分かれた）"
                elif any(r["返還・取消"] for r in race_hits):
                    cause = "返還・取消"
                elif any(not r["本物のオッズがあった"] for r in race_hits):
                    cause = "本物のオッズが無く、推定配当で金額を決めた"
                elif any(r["20分前で届いていた"] is False for r in race_hits):
                    cause = "20分前のオッズでも届いていなかった（予算の中で回しきれなかった）"
                else:
                    cause = "オッズのずれ（20分前のオッズでは届いていた → 確定で下がった）"
                misses_cause.append({"日付": date, "レースID": rid, "場": x.get("場", ""), "R": x.get("R", ""),
                                     "払戻": round(sum(r["実際の払戻"] for r in race_hits)), "見立て": cause})
            # 当たった組と全部の組の r（20分前 → 確定）。F の買い目に関係なく、そのレースの全部の組で
            for kind in realodds.KIND_TYPES:
                lp, lf = look_pre.get(kind, {}), look_fin.get(kind, {})
                for key, w in wins.get(kind, {}).items():
                    p0 = lp.get(key)
                    if p0:
                        winners_r.append({"区分": x["区分"], "券種": kind, "帯": _band_of(p0), "r": (w / 100) / p0})
                for key, p0 in lp.items():
                    f0 = lf.get(key)
                    if f0 and p0 > 0:
                        all_r.append((x["区分"], kind, _band_of(p0), f0 / p0))
    out = {"記録": rec, "当たった買い目": pd.DataFrame(hits), "届かなかったレース": pd.DataFrame(misses_cause),
           "確認": chk, "オッズの食い違い": pd.DataFrame(odd_rows), "時刻": pd.DataFrame(timing),
           "当たった組の r": pd.DataFrame(winners_r),
           "全部の組の r": pd.DataFrame(all_r, columns=["区分", "券種", "帯", "r"]), "検証": _v9_hit_miss()}
    return out


def _band_of(odds_: float) -> str:
    i = int(np.searchsorted(realodds.ODDS_BINS[1:-1], odds_, side="right"))
    return realodds.ODDS_BIN_LABELS[i]


def _cmd_practice_explain(args) -> int:
    dates = parse_dates(args.date) if args.date else None
    print("※ 記述だけ。F・当日の仕組みは変えない（「当たったのに5万円に届かない」がオッズのずれか、バグかを切り分ける）")
    e = explain_practice(args.data, dates)
    if not e:
        print("練習の記録がありません（先に `py -m src.raceday practice --date …`）")
        return 1
    rec, hits, causes, chk = e["記録"], e["当たった買い目"], e["届かなかったレース"], e["確認"]
    print(f"対象: {rec['日付'].nunique()} 日・{len(rec)} レース（{', '.join(sorted(rec['日付'].unique()))}）")
    show = ["日付", "場", "R", "券種", "組番", "金額（付け替え後）", "金額（付け替え前）", "付け替えた", "推定配当（100円）",
            "本物のオッズがあった", "20分前のオッズ", "20分前の払戻見込み", "オッズを取った時刻", "発走の何分前", "確定オッズ",
            "r（確定÷20分前）", "実際の払戻", "5万円に足りなかった額", "同着", "返還・取消"]
    print("\n=== 1. 当たったのに5万円に届かなかったレース：当たった買い目ごと ===")
    miss_hits = hits.loc[hits["届かず"]] if not hits.empty else hits
    if miss_hits.empty:
        print("（ありません）")
    else:
        with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_rows", 200):
            print(miss_hits[show].to_string(index=False))
        print("\n  レースごとの見立て:")
        for _, c in causes.iterrows():
            print(f"    {c['日付']} {c['場']}{c['R']}R 払戻 {c['払戻']:,}円 → {c['見立て']}")
    print("\n=== 2. 確かめたこと（練習の全部の買い目） ===")
    n = max(chk["買い目"], 1)
    print(f"  買い目 {chk['買い目']:,} 点のうち、本物のオッズ（20分前）があった {chk['本物のオッズあり']:,} 点・"
          f"無いまま推定配当で金額を決めた {chk['本物のオッズなし']:,} 点（{chk['本物のオッズなし'] / n:.1%}）")
    print(f"  付けた金額 × 20分前のオッズ が 5万円に届いていなかった買い目: {chk['20分前で届いていない']:,} 点"
          f"（うち「届かない」の印が付いていなかったもの {chk['20分前で届いていないのに印が無い']:,} 点 ← 0 でなければ計算か付け替えのバグ）")
    print(f"  買い目の「本物のオッズ」と、保存した20分前のオッズの食い違い: {chk['保存したオッズと違う']:,} 点（0 でなければ組の読み違いのバグ）")
    print(f"  当たった組の実際の払戻と、確定オッズの食い違い（同着を除く）: {chk['払戻と確定オッズが合わない']:,} 点")
    if chk["記録はあるのに買い目の保存が無いレース"]:
        print(f"  記録はあるのに plans.json に買い目が無いレース: {chk['記録はあるのに買い目の保存が無いレース']}（その日の practice を回し直す）")
    t = e["時刻"]
    if not t.empty:
        lo, hi = DRIFT_WINDOW
        mc = pd.to_numeric(t["集めたときの分前"], errors="coerce")
        mg = pd.to_numeric(t["オッズを取った時刻の分前"], errors="coerce")
        ma = pd.to_numeric(t["オッズの発表の分前"], errors="coerce")
        out_w = int(((mc < lo) | (mc > hi)).sum())
        if mc.notna().any():
            print(f"  20分前のオッズを集めた時刻：発走の {mc.min():.1f}〜{mc.max():.1f} 分前（中央値 {mc.median():.1f}）。"
                  f"決めた範囲（{lo}〜{hi} 分前）の外 {out_w} レース・分からない {int(mc.isna().sum())} レース")
        else:
            print("  20分前のオッズを集めた時刻：記録（drift_collected.csv）がありません")
        if mg.notna().any():
            print(f"  オッズを取った時刻（保存した版）：発走の {mg.min():.1f}〜{mg.max():.1f} 分前（中央値 {mg.median():.1f}）")
        if ma.notna().any():
            print(f"  オッズの発表時刻：発走の {ma.min():.1f}〜{ma.max():.1f} 分前（中央値 {ma.median():.1f}）")
    print("\n=== 3. 的中したレースのうち5万円に届かなかった割合：練習と検証 ===")
    for kind, g in rec.groupby("区分"):
        hit = int(g["的中"].astype(bool).sum())
        miss = int(g["当たったのに届かず"].astype(bool).sum())
        print(f"  練習・{kind}：{len(g)} レース・的中 {hit}・うち届かず {miss}（{miss / hit:.0%}）" if hit else
              f"  練習・{kind}：{len(g)} レース・的中 0")
    v = e["検証"]
    if v.empty:
        print("  検証：保存した表がありません。`py -m src.v9 rebalance --drift none`（30〜60分）のあとに、もう一度")
    else:
        for _, x in v.iterrows():
            print(f"  検証・平場（{x['ファイル']}）{x['検証の形']}：{x['レース数']:,} レース・熱い {x['熱い当たり']:.0f}・"
                  f"届かず {x['当たったのに届かず']:.0f}（的中のうち {x['的中のうち届かずの割合']:.0%}）")
    wr, ar = e["当たった組の r"], e["全部の組の r"]
    print(f"\n=== 4. 20分前 → 確定 のずれ：当たった組と全部の組（{'・'.join(EXPLAIN_F_BAND)}。F がよく買う帯） ===")
    if wr.empty or ar.empty:
        print("（確定オッズか20分前のオッズがありません）")
    else:
        for kind in ("平場", "重賞（参考）"):
            w = wr.loc[(wr["区分"] == kind) & wr["帯"].isin(EXPLAIN_F_BAND), "r"]
            a = ar.loc[(ar["区分"] == kind) & ar["帯"].isin(EXPLAIN_F_BAND), "r"]
            if len(w) and len(a):
                print(f"  {kind}：当たった組 {len(w)} 組の r の中央値 {w.median():.3f}（r < 1 の割合 {(w < 1).mean():.0%}）／"
                      f"全部の組 {len(a):,} 組の r の中央値 {a.median():.3f}（r < 1 の割合 {(a < 1).mean():.0%}）")
        print("    r < 1 = 20分前より確定のほうが低い（20分前でぎりぎり5万円に届く金額だと、確定では届かない）")
    print("\n=== 5. 見立て ===")
    bug = chk["20分前で届いていないのに印が無い"] + chk["保存したオッズと違う"] + chk["払戻と確定オッズが合わない"]
    if bug:
        print("  !!! バグの疑い：上の 2 の「0 でなければバグ」のどれかが 0 ではない。食い違いの組を data\\raceday\\practice\\explain_*.csv で確かめる")
    else:
        print("  計算・付け替え・組の読み・払戻の照合に食い違いは見つからなかった（バグの印なし）")
    if not causes.empty:
        cnt = causes["見立て"].value_counts()
        print("  届かなかったレースの見立て: " + " / ".join(f"{k} {v}" for k, v in cnt.items()))
        drift_n = int(cnt.get("オッズのずれ（20分前のオッズでは届いていた → 確定で下がった）", 0))
        if not bug and drift_n >= len(causes) / 2:
            print("  → 主な原因は「オッズのずれ」と見る：20分前のオッズでちょうど5万円に届く金額にしてあり、当たる組は締切までにオッズが下がりやすい。"
                  "検証は確定オッズで金額を決めるので、このずれが入っていない（m の決定と、最終を10分前にするかの確認で扱う）")
    out = practice_dir()
    hits.to_csv(out / "explain_hits.csv", index=False, encoding="utf-8-sig")
    causes.to_csv(out / "explain_misses.csv", index=False, encoding="utf-8-sig")
    if not e["オッズの食い違い"].empty:
        e["オッズの食い違い"].to_csv(out / "explain_odds_mismatch.csv", index=False, encoding="utf-8-sig")
    print(f"\n保存: {out / 'explain_hits.csv'}（当たった買い目すべて）・{out / 'explain_misses.csv'}")
    return 0


COMPARE10_PATH = "compare_at10.csv"


def practice_compare10(ds, raw: dict, date: str, data_dir=None, refit: bool = False) -> tuple[pd.DataFrame, dict]:
    """v19：同じレース（20分前と10分前の両方のオッズがあるレース）で、20分前に作った F と10分前に作った F を比べる。"""
    both = drift_race_ids(data_dir, date, "20") & drift_race_ids(data_dir, date, "10")
    info = {"日付": date, "両方あり": len(both)}
    if not both:
        return pd.DataFrame(), info
    a, _ = practice_day(ds, raw, date, data_dir, refit, verbose=False, at="20", only=both, plans_name="plans_at20.json")
    b, _ = practice_day(ds, raw, date, data_dir, refit, verbose=False, at="10", only=both, plans_name="plans_at10.json")
    if a.empty or b.empty:
        return pd.DataFrame(), info
    cols = ["レースID", "点数", "投資", "払戻", "的中", "熱い", "当たったのに届かず", "予測の達成確率", "付け替えた点数"]
    m = a[["日付", "レースID", "場", "R", "レース名", "区分", *cols[1:]]].merge(b[cols], on="レースID", suffixes=("（20分前）", "（10分前）"))
    info["比べたレース"] = len(m)
    return m, info


def compare10_summary(t: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, g in t.groupby("区分", sort=False):
        x, y = g["熱い（10分前）"].astype(bool).to_numpy(), g["熱い（20分前）"].astype(bool).to_numpy()
        d = tri_paired(x, y)
        rows.append({"区分": kind, "レース数": len(g), "熱い当たりの割合（20分前）": y.mean(), "熱い当たりの割合（10分前）": x.mean(),
                     "差（10分前 − 20分前）": d["差"], "差の下限": d["差下限"], "差の上限": d["差上限"],
                     "10分前だけ熱い": d["xだけ"], "20分前だけ熱い": d["yだけ"],
                     "当たったのに届かず（20分前）": int(g["当たったのに届かず（20分前）"].astype(bool).sum()),
                     "当たったのに届かず（10分前）": int(g["当たったのに届かず（10分前）"].astype(bool).sum()),
                     "的中（20分前）": int(g["的中（20分前）"].astype(bool).sum()), "的中（10分前）": int(g["的中（10分前）"].astype(bool).sum())})
    return pd.DataFrame(rows)


def tri_paired(x, y) -> dict:
    from . import trifecta
    return trifecta.paired_proportion_test(np.asarray(x, dtype=bool), np.asarray(y, dtype=bool))


def _cmd_practice_at10(args) -> int:
    dates = parse_dates(args.date)
    print("※ 記述だけ。F は変えない。同じレース（20分前と10分前の両方のオッズがあるレース）で、最終を作る時刻だけを変えて比べる")
    ds = jvmap.build_dataset(args.data)
    raw = jvmap.load_raw(args.data)
    news = []
    for d in dates:
        t, info = practice_compare10(ds, raw, d, args.data, args.refit)
        print(f"[{d}] 両方のオッズがあるレース {info['両方あり']}・比べたレース {info.get('比べたレース', 0)}")
        if not t.empty:
            news.append(t)
    path = practice_dir() / COMPARE10_PATH
    old = pd.read_csv(path, dtype={"レースID": str, "日付": str}, encoding="utf-8-sig") if path.exists() else pd.DataFrame()
    new = pd.concat(news, ignore_index=True) if news else pd.DataFrame()
    if not new.empty:
        new = new.astype({"レースID": str, "日付": str})
        old = old.loc[~old["レースID"].isin(set(new["レースID"]))] if not old.empty else old
    allr = pd.concat([old, new], ignore_index=True) if not old.empty else new
    if allr.empty:
        print("\n比べられるレースがありません（10分前ごろのオッズは v19 から当日の自動実行で集めます）")
        return 1
    allr = allr.sort_values(["日付", "レースID"]).reset_index(drop=True)
    allr.to_csv(path, index=False, encoding="utf-8-sig")
    summ = compare10_summary(allr)
    print(f"\n=== 通算（{allr['日付'].nunique()} 日・{len(allr)} レース。対応のある比較・差の区間は 95%） ===")
    with pd.option_context("display.width", 300, "display.max_columns", 30):
        print(summ.to_string(index=False))
    flat = summ.loc[summ["区分"] == "平場"]
    if not flat.empty:
        f = flat.iloc[0]
        ok = f["熱い当たりの割合（10分前）"] >= f["熱い当たりの割合（20分前）"]
        print(f"\n■ 最終の時刻の決め方の 2（平場・{int(f['レース数'])} レース）：熱い当たりの割合 20分前 {f['熱い当たりの割合（20分前）']:.1%} → "
              f"10分前 {f['熱い当たりの割合（10分前）']:.1%} → " + ("満たす（下回らない）" if ok else "満たさない（下回った）"))
    summ.to_csv(practice_dir() / "compare_at10_summary.csv", index=False, encoding="utf-8-sig")
    print(f"保存: {path}")
    return 0


def _cmd_practice(args) -> int:
    if args.explain:
        return _cmd_practice_explain(args)
    if args.at == "10":
        if not args.date:
            print("--date を指定してください")
            return 1
        return _cmd_practice_at10(args)
    if not args.date:
        print("--date を指定してください（--explain なら省略できる）")
        return 1
    dates = parse_dates(args.date)
    print("※ 記述だけ。F は変えない（見張りと確認のための記録。結果を見て F の買い方・確率・係数を変えることはしない）")
    print("  重賞の正式な記録は本番の自動実行（final.json と score）。ここに入る重賞は参考として分けて数える")
    ds = jvmap.build_dataset(args.data)
    raw = jvmap.load_raw(args.data)
    news, infos = [], []
    for d in dates:
        t, info = practice_day(ds, raw, d, args.data, args.refit)
        infos.append(info)
        if not t.empty:
            news.append(t)
        print(f"\n[{d}] 平地 {info['平地のレース']} レースのうち 20分前ごろのオッズあり {info['20分前のオッズあり']}"
              + (f"・記録 {len(t)}（飛ばした: オッズ・買い目 {info.get('オッズが読めない・買い目を作れない', 0)}、"
                 f"結果・払戻なし {info.get('結果・払戻が無い', 0)}）。係数: {info.get('係数', '')}・{info.get('k・m', '')}"
                 if info["20分前のオッズあり"] else "（記録なし）")
              + (f"\n  オッズが無くて飛ばしたレース: {info['平地のレース'] - info['20分前のオッズあり']}"
                 if info["平地のレース"] > info["20分前のオッズあり"] else ""))
    new = pd.concat(news, ignore_index=True) if news else pd.DataFrame()
    allr = save_practice(new)
    if allr.empty:
        print("\n記録がありません")
        return 1
    if not new.empty:
        cols = ["日付", "場", "R", "区分", "点数", "投資", "払戻", "熱い", "予測の達成確率", "付け替えた点数"]
        print("\n=== 今回の日のレースごと ===")
        with pd.option_context("display.width", 250, "display.max_rows", 500):
            print(new[cols].to_string(index=False))
    summ = practice_summary(allr)
    print(f"\n=== 通算（{allr['日付'].nunique()} 日・{len(allr)} レース。積み上げた記録 {practice_dir() / 'records.csv'}） ===")
    with pd.option_context("display.width", 250):
        print(summ.to_string(index=False))
    flat = summ.loc[summ["区分"] == "平場"]
    print(f"\n■ 目安の線：平場の通算の Wilson 区間の上限が {PRACTICE_ALARM_UPPER:.0%} を下回ったら、F を変えるのではなく、"
          "本番の仕組みのバグや前提の違いを探す")
    if not flat.empty:
        up = float(flat["上限"].iloc[0])
        print(f"  今の平場：上限 {up:.2%} → " + ("!!! 目安の線を下回った。仕組みのバグや前提の違いを探す !!!" if up < PRACTICE_ALARM_UPPER
                                            else "目安の線より上（まだ運の範囲として見る）"))
    summ.to_csv(practice_dir() / "summary.csv", index=False, encoding="utf-8-sig")
    if args.sheet:
        from . import sheets
        last = allr.loc[allr["日付"] == allr["日付"].max()]
        cols = ["日付", "場", "R", "レース名", "区分", "点数", "投資", "払戻", "熱い", "予測の達成確率", "付け替えた点数"]
        shown = last[cols].astype(object).where(last[cols].notna(), "")
        shown["日付"] = [sheet_text(f"{d[:4]}-{d[4:6]}-{d[6:]}") for d in shown["日付"]]
        values = [["練習（全レース）", "記述だけ。F は変えない", f"更新 {datetime.now():%Y-%m-%d %H:%M}"], [],
                  list(summ.columns)] + summ.astype(object).where(summ.notna(), "").values.tolist() + \
                 [[], [f"直近の日（{last['日付'].iloc[0]}）のレースごと"], cols] + shown.values.tolist()
        ws = sheets.open_or_add_worksheet(sheets.load_settings(), PRACTICE_SHEET_TITLE)
        sheets.write_grid(ws, values)
        print(f"シート「{PRACTICE_SHEET_TITLE}」に書きました")
        _write_results_safely()
    return 0


def check_results(date: str, prep: dict | None, rt_dir: Path, now: datetime | None = None) -> tuple[pd.DataFrame, list]:
    """保存した 0B12 を読んで、レースごとの版と着順の確定、対象の重賞の当日の傾向に使えるレース（買い目は作らない）。"""
    raw = load_rt_results(rt_dir)
    ra = jvmap.central_only(jvmap.dedupe_records(raw["RA"]))
    ra = ra.loc[(ra["id.Year"] + ra["id.MonthDay"]) == date]
    races = jvmap.map_races(ra)
    day = day_results_from_raw(raw, date)
    done = set(day["レースID"]) if not day.empty else set()
    rows = []
    for _, r in races.sort_values(["競馬場コード", "レースID"]).iterrows():
        rid = r["レースID"]
        top = day.loc[day["レースID"] == rid].sort_values("着順").head(3) if rid in done else pd.DataFrame()
        rows.append({"レースID": rid, "場": r["競馬場名"], "R": int(str(rid)[-2:]), "発走": f"{str(r['発走時刻'])[:2]}:{str(r['発走時刻'])[2:]}",
                     "芝ダ": r["芝・ダート区分"], "データ区分（最新の版）": r["_RAデータ区分"],
                     "着順の確定": "済" if rid in done else "まだ（速報の途中）",
                     "1〜3着": "-".join(str(int(x)) for x in top["馬番"]) if len(top) else ""})
    table = pd.DataFrame(rows)
    usable = []
    for t in (prep or {}).get("レース", []):
        post = post_time(date, t["発走時刻"])
        limit = post - timedelta(minutes=CUTOFF_MIN + DELAY_MIN)
        tgt = pd.DataFrame(prep["対象"])
        tgt = tgt.loc[tgt["レースID"].astype(str) == t["レースID"]]
        _, used = day_terms(tgt, day) if not tgt.empty else (None, [])
        usable.append({"対象": f"{t['競馬場名']}{int(t['レースID'][-2:])}R {t['競走名']}", "発走": f"{post:%H:%M}",
                       "使える条件": f"同じ場・{t['芝ダ']}・{limit:%H:%M} までに発走し着順が確定",
                       "使えるレース（今の時点）": "・".join(used) or "なし"})
    return table, usable


def _cmd_check_results(args) -> int:
    date = args.date or datetime.now().strftime("%Y%m%d")
    rt = day_dir(date) / "rt_results"
    if not (rt / "RA.csv").exists() or not (rt / "SE.csv").exists():
        print(f"その日の 0B12 の保存がありません: {rt}")
        return 1
    table, usable = check_results(date, read_json(day_dir(date) / "prep.json"), rt)
    print(f"=== {date} の当日の結果（0B12 を保存したもの。{rt}） ===")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(table.to_string(index=False) if not table.empty else "（レースなし）")
    print("\n=== 対象の重賞の当日の傾向に使えるレース ===")
    for u in usable:
        print(f"  {u['対象']}（発走 {u['発走']}）: {u['使えるレース（今の時点）']}   条件: {u['使える条件']}")
    if not usable:
        print("  （prep.json が無いか、対象の重賞なし）")
    return 0


def _cmd_sheet(args) -> int:
    """保存した買い目（latest / provisional / final の JSON）から、シートだけを書き直す。買い目は作り直さない。

    v16：スマホ用タブも書き直す（枠を全部書き直すので、チェックも消える）。--sample は見本のタブだけを書く。
    """
    if args.sample:
        print(f"シート「{write_mobile_sample()}」に見本（最終・仮・途中・予備・最終を作れていない・まだ買い目なし・発走済み）を書きました")
        return 0
    date = args.date or datetime.now().strftime("%Y%m%d")
    prep = read_json(day_dir(date, args.replay) / "prep.json")
    if prep is None:
        print(f"{date} の prep.json がありません（{day_dir(date, args.replay)}）")
        return 1
    if not args.mobile_only:
        print(f"シート「{write_sheet(prep, replay=args.replay)}」を、保存した買い目から書き直しました（買い目は作り直していません）")
    if args.now:
        now, collapse = _parse_now(date, args.now), True
    elif date == datetime.now().strftime("%Y%m%d") and not args.replay:
        now, collapse = datetime.now(), True
    else:                                                   # 過去の日：その日の終わりの状態で、発走後もたたまずに見せる
        now, collapse = post_time(date, "2359"), False
    print(f"シート「{write_mobile(prep, replay=args.replay, force=True, now=now, collapse=collapse)}」も書き直しました"
          f"（{now:%H:%M} の時点の状態{'' if collapse else '・発走後もたたまない'}。チェックは消えます）")
    if not args.replay:                                     # ドライランの分は画面用データに書かない（本番の画面を上書きしない）
        try:
            print(f"シート「{write_app(prep, now=now)}」に画面用のデータを書きました（ウェブアプリ用）")
        except (Exception, SystemExit) as e:
            print(f"画面用のデータを書けませんでした（他のタブは書けています）: {type(e).__name__}: {e}")
    return 0


def _parse_now(date: str, hhmm: str) -> datetime:
    return post_time(date, hhmm.replace(":", ""))


def replay_day(ds, date: str, data_dir=None, at: str | None = None, refit: bool = False, log=print) -> dict | None:
    """その日の流れを再現する。at を渡せばその時刻の1回だけ、無ければ朝から10分おき＋発走60分前・20分前の回。"""
    import shutil
    ddir = day_dir(date, replay=True)
    for p in ddir.iterdir():
        if p.is_dir():
            shutil.rmtree(p)                                   # 前回のドライランの買い目は消して作り直す
    (ddir / "log.csv").unlink(missing_ok=True)
    prep = prep_replay(ds, date, refit)
    if prep is None:
        return None
    source = ReplaySource(ds, date, data_dir)
    if at:
        times = [_parse_now(date, at)]
    else:
        posts = [post_time(date, r["発走時刻"]) for r in prep["レース"]]
        t = post_time(date, SCHEDULE_START)
        times = set()
        while t <= max(posts):
            times.add(t)
            t += timedelta(minutes=INTERVAL)
        for p in posts:
            times |= {p - timedelta(minutes=PROVISIONAL_BEFORE), p - timedelta(minutes=final_minutes(prep.get("係数")))}
        times = sorted(times)
    for now in times:
        run_once(prep, source, now, None, replay=True, log=lambda *_: None)
    return prep


def _cmd_replay(args) -> int:
    ds = jvmap.build_dataset(args.data)
    prep = replay_day(ds, args.date, args.data, args.at, args.refit)
    if prep is None:
        return 1
    ddir = day_dir(args.date, replay=True)
    log = pd.read_csv(ddir / "log.csv", encoding="utf-8-sig", dtype={"レースID": str})
    print(f"=== ドライラン {args.date}（{'時刻 ' + args.at if args.at else '朝9時から10分おき＋発走60分前・20分前'}）===")
    for r in prep["レース"]:
        rid = r["レースID"]
        g = log.loc[log["レースID"] == rid]
        print(f"\n■ {r['競馬場名']}{int(rid[-2:])}R {r['競走名']}（{r['グレード']}）発走 {r['発走時刻'][:2]}:{r['発走時刻'][2:]}")
        for _, x in g.iterrows():
            v = {k: (str(x[k]) if k in x and pd.notna(x[k]) else "") for k in ("結果の要約", "確率の出し方", "使ったレース")}
            if v["結果の要約"]:
                extra = f"  [{v['確率の出し方']}・使ったレース: {v['使ったレース'] or 'なし'}]" if v["確率の出し方"] else ""
                print(f"  {x['実行時刻'][11:16]} {x['段階']:<3} {v['結果の要約']}{extra}")
        f = read_json(ddir / rid / "final.json")
        if f:
            print("  最終の買い目: " + " / ".join(f"{b['券種']} {bet_text(b)} {b['金額']:,}円" for b in f["買い目"]))
            print(f"  オッズ: {f['オッズの出どころ']}  届かない買い目 {f['届かない買い目']}")
    finals = [read_json(ddir / r["レースID"] / "final.json") for r in prep["レース"]]
    finals = [f for f in finals if f]
    if finals:
        sc = score_finals(jvmap.load_raw(args.data), finals)
        print("\n=== 答え合わせ（ドライラン。確定データ） ===")
        cols = [c for c in ["レース", "着順", "点数", "投資", "払戻", "返還", "熱い", "予測の達成確率"] if c in sc.columns]
        print(sc[cols].to_string(index=False))
    if args.sheet:
        print(f"シート「{write_sheet(prep, replay=True)}」に書きました")
        print(f"シート「{write_mobile(prep, replay=True, force=True, now=post_time(args.date, '2359'), collapse=False)}」に書きました")
    return 0


def _box_records(raw) -> pd.DataFrame:
    from . import results
    try:
        preds = results.load_predictions()
    except Exception:
        return pd.DataFrame()
    if preds is None or preds.empty:
        return pd.DataFrame()
    rec = results.reconcile(preds, raw)["races"]
    return rec.loc[rec["区分"] == results.LIVE] if not rec.empty else rec


def _cmd_score(args) -> int:
    finals = collect_finals()
    rdates = [d for d in (args.replay_dates or "").split(",") if d.strip()]
    replays = collect_finals(replay=True, dates=rdates) if rdates else []
    live_ids = {f["レースID"] for f in finals}
    replays = [f for f in replays if f["レースID"] not in live_ids]      # 本番の買い目があるレースは本番を使う
    if not finals and not replays:
        print("保存した最終の買い目がありません（data/raceday/<日付>/<レースID>/final.json）")
        return 1
    raw = jvmap.load_raw(args.data)
    drift: list = []
    races = score_finals(raw, finals, args.data, drift) if finals else pd.DataFrame()
    if not races.empty:
        races.insert(0, "区分", "本番（自動実行）")
    rep_races = score_finals(raw, replays, args.data) if replays else pd.DataFrame()
    if not rep_races.empty:
        rep_races.insert(0, "区分", REPLAY_LABEL)
        races = pd.concat([races, rep_races], ignore_index=True)
    box = _box_records(raw)
    if not box.empty:
        box = box.loc[box["レースID"].astype(str).isin(set(races["レースID"]))]
        races = races.merge(box[["レースID", "払戻", "熱い"]].rename(columns={"払戻": "6頭BOXの払戻", "熱い": "6頭BOXの熱い"}),
                            on="レースID", how="left")
    summ = score_summary(races.loc[races["区分"] != REPLAY_LABEL], box)
    if not rep_races.empty:
        rs = score_summary(races.loc[races["区分"] == REPLAY_LABEL])
        rs["買い方"] = f"【{REPLAY_LABEL}】" + rs["買い方"].astype(str)
        summ = pd.concat([summ, rs], ignore_index=True)
    print("=== 答え合わせ：各重賞の最終の買い目（F）を実際の払戻で ===")
    if rdates:
        print(f"    ドライランの分（{', '.join(rdates)}）は「{REPLAY_LABEL}」として分けて数える（本番の通算には入れない）")
    cols = [c for c in ["区分", "日付", "レース", "グレード", "着順", "点数", "投資", "払戻", "返還", "熱い", "予測の達成確率",
                        "付け替えた点数", "元の金額での払戻", "確率の出し方", "6頭BOXの払戻", "6頭BOXの熱い", "照合"]
            if c in races.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(races[cols].to_string(index=False))
        print("\n=== 通算 ===")
        print(summ.to_string(index=False) if not summ.empty else "（照合済みのレースなし）")
    dr = pd.DataFrame(drift)
    print("\n=== 参考：20分前ごろのオッズ → 確定オッズ（最終の買い目。付け替えたあとの金額で、確定オッズでも 5万円に届いたか） ===")
    if dr.empty:
        print("（確定オッズの保存がありません。月曜の fetch のあと `py -m src.jvlink fetch-odds` を）")
    else:
        ratio = pd.to_numeric(dr["確定÷20分前"], errors="coerce")
        print(f"買い目 {len(dr)} 点：確定÷20分前 の中央値 {ratio.median():.3f}（四分位 {ratio.quantile(0.25):.3f}〜{ratio.quantile(0.75):.3f}）"
              f"／20分前で届く {int(dr['20分前で届く'].fillna(False).astype(bool).sum())} 点のうち 確定でも届く "
              f"{int((dr['20分前で届く'].fillna(False).astype(bool) & dr['確定で届く']).sum())} 点")
        moved = dr.loc[dr["付け替えた"]]
        if len(moved):
            print(f"付け替えた買い目 {len(moved)} 点のうち、確定オッズでも届いた {int(moved['確定で届く'].sum())} 点")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(dr.to_string(index=False))
        dr.to_csv(raceday_dir() / "score_odds_drift.csv", index=False, encoding="utf-8-sig")
    out = raceday_dir() / "score_races.csv"
    races.to_csv(out, index=False, encoding="utf-8-sig")
    summ.to_csv(raceday_dir() / "score_summary.csv", index=False, encoding="utf-8-sig")
    print(f"\n保存: {out}")
    if args.sheet:
        from . import sheets
        ws = sheets.open_or_add_worksheet(sheets.load_settings(), SCORE_SHEET_TITLE)
        shown = races[cols].astype(object).where(races[cols].notna(), "")
        for c in ("着順", "日付"):                          # 7-6-4・2026-11-01 が日付に化けないように文字で
            if c in shown.columns:
                shown[c] = [sheet_text(str(v)) if v != "" else "" for v in shown[c]]
        values = [list(summ.columns)] + summ.astype(object).where(summ.notna(), "").values.tolist() + [[]] + \
                 [cols] + shown.values.tolist()
        sheets.write_grid(ws, values)
        print(f"シート「{SCORE_SHEET_TITLE}」に書きました")
        _write_results_safely()
    return 0


def _write_results_safely() -> None:
    try:
        print(f"シート「{write_results()}」に書きました（スマホで見る成績）")
    except Exception as e:
        print(f"シート「{RESULTS_SHEET_TITLE}」に書けませんでした（他の結果は保存済み）: {type(e).__name__}: {e}")
    try:
        print(f"シート「{refresh_app_results()}」の成績を新しくしました（ウェブアプリ用）")
    except (Exception, SystemExit) as e:
        print(f"画面用のデータを書けませんでした（他の結果は保存済み）: {type(e).__name__}: {e}")


FINAL_DECISION_RULE = ("最終を10分前にするのは、次の2つを両方満たすときだけ（結果を見る前に決めたもの。v19・11/19）："
                       "1. 重賞・F がよく買う帯（10〜300倍）・4券種まとめ・同じ組で、「確定でも届く割合」が10分前のほうが20分前より高い"
                       "（raceday drift の比較）。2. 平場の練習の比べ方（practice --at 10）で、10分前の熱い当たりの割合が20分前を下回らない。"
                       "どちらかが満たされなければ（データが無い場合も）20分前のまま")


def final_decision_path() -> Path:
    return raceday_dir() / "final_minutes_decision.csv"


def decided_final_minutes() -> int | None:
    """decide-final で決めた最終の時刻（まだなら None）。rebalance-decide がどちらのずれのサンプルを使うかに使う。"""
    p = final_decision_path()
    if not p.exists():
        return None
    t = pd.read_csv(p, encoding="utf-8-sig")
    return int(t["決めた最終の分前"].iloc[-1]) if not t.empty else None


def _cmd_decide_final(args) -> int:
    prev = pd.read_csv(final_decision_path(), encoding="utf-8-sig") if final_decision_path().exists() else pd.DataFrame()
    if not prev.empty and not args.rerun_reason:
        print("最終の時刻の決定はすでに行われています（やり直さない）:")
        print(prev.to_string(index=False))
        return 1
    print(f"ルール：{FINAL_DECISION_RULE}")
    cp = raceday_dir() / "drift_compare_10.csv"
    cmp = pd.read_csv(cp, encoding="utf-8-sig") if cp.exists() else pd.DataFrame()
    c1 = final10_drift_check(cmp)
    if c1 is None:
        print(f"1. データなし（{cp} に重賞の比べがありません。月曜の fetch-odds のあとに `py -m src.raceday drift`）→ 満たさない")
    else:
        print(f"1. 重賞・10〜300倍・4券種（{c1['組の数']:,} 組・{c1['レース数']} レース）：確定でも届く割合 20分前 {c1['20分前']:.1%}"
              f" → 10分前 {c1['10分前']:.1%} → {'満たす' if c1['満たす'] else '満たさない'}")
    pp = practice_dir() / COMPARE10_PATH
    t = pd.read_csv(pp, dtype={"レースID": str}, encoding="utf-8-sig") if pp.exists() else pd.DataFrame()
    summ = compare10_summary(t) if not t.empty else pd.DataFrame()
    flat = summ.loc[summ["区分"] == "平場"] if not summ.empty else summ
    c2 = None
    if flat.empty:
        print(f"2. データなし（{pp} に平場がありません。`py -m src.raceday practice --date … --at 10`）→ 満たさない")
    else:
        f = flat.iloc[0]
        c2 = {"レース数": int(f["レース数"]), "20分前": float(f["熱い当たりの割合（20分前）"]),
              "10分前": float(f["熱い当たりの割合（10分前）"])}
        c2["満たす"] = c2["10分前"] >= c2["20分前"]
        print(f"2. 平場の練習（{c2['レース数']} レース）：熱い当たりの割合 20分前 {c2['20分前']:.1%} → 10分前 {c2['10分前']:.1%}"
              f" → {'満たす' if c2['満たす'] else '満たさない'}"
              f"（差 {f['差（10分前 − 20分前）']:+.1%}・95% 区間 [{f['差の下限']:+.1%}, {f['差の上限']:+.1%}]）")
    ten = bool(c1 and c1["満たす"] and c2 and c2["満たす"])
    fb = 10 if ten else FINAL_BEFORE
    row = {"実行日時": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "1 重賞の届く割合 20分前": c1["20分前"] if c1 else None, "1 10分前": c1["10分前"] if c1 else None,
           "1 組の数": c1["組の数"] if c1 else 0, "2 平場の熱い 20分前": c2["20分前"] if c2 else None,
           "2 10分前": c2["10分前"] if c2 else None, "2 レース数": c2["レース数"] if c2 else 0,
           "決めた最終の分前": fb, "やり直しの理由": args.rerun_reason or ""}
    pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(final_decision_path(), index=False, encoding="utf-8-sig")
    km = predict.data_root() / "v9" / "rebalance_decision.csv"
    kmt = pd.read_csv(km, encoding="utf-8-sig") if km.exists() else pd.DataFrame()
    print(f"\n■ 決定：最終は発走 {fb} 分前。記録: {final_decision_path()}")
    if fb != FINAL_BEFORE:
        print("  このあと k・m を決める `py -m src.v9 rebalance-decide` は、10分前ごろ → 確定 のずれ（drift10_samples）で試算する")
    if not kmt.empty:
        k, m = float(kmt["決めた k"].iloc[-1]), float(kmt["決めた m"].iloc[-1])
        print(f"  当日の仕組みに入れる: py -m src.raceday freeze --k {k} --m {m} --final-minutes {fb}")
    else:
        print(f"  k・m を決めたあと（rebalance-decide）に: py -m src.raceday freeze --k … --m … --final-minutes {fb}")
    return 0


def _cmd_freeze(args) -> int:
    src = Path(args.source) if args.source else None
    if src is None:
        files = sorted((raceday_dir() / "coefs").glob("coefs_*.json"))
        if not files:
            print("推定済みの係数がありません（先に prep）")
            return 1
        src = files[-1]
    c = read_json(src)
    k = args.k if args.k is not None else float(c.get("k", MARGIN))
    m = args.m if args.m is not None else float(c.get("m", 1.0))
    fb = check_final_minutes(args.final_minutes) if args.final_minutes is not None else final_minutes(c)
    fl = (args.fill == "on") if args.fill is not None else fill_on(c)
    write_json(frozen_path(), {**c, "k": k, "m": m, "最終の分前": fb, "入れ替え": fl,
                               "固定した日": datetime.now().strftime("%Y-%m-%d"), "元": src.name})
    print(f"係数を固定しました（{src.name} → {frozen_path().name}。最初の金額の余裕 k = {k:.2f}・付け替えの目標 m = {m:.2f}・"
          f"最終は発走 {fb} 分前・買い方 {'F（15点で予算が余ったら入れ替え）' if fl else 'F'}）。"
          "これ以降の prep はこの係数を使います")
    return 0


def _cmd_unfreeze(args) -> int:
    frozen_path().unlink(missing_ok=True)
    print("係数の固定をやめました（prep のたびに、その日より前の平場で推定し直します）")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="py -m src.raceday")
    parser.add_argument("--data", default=None, help="JV-Data CSV の場所（既定: data/jvlink）")
    sub = parser.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prep", help="前の晩：翌日の重賞の準備（出馬表の取り込みのあとに）")
    q.add_argument("--date", default=None, help="YYYYMMDD（既定は明日）")
    q.add_argument("--refit", action="store_true", help="保存・固定した係数を使わず推定し直す")
    q.add_argument("--schedule", action="store_true", help="タスクスケジューラにも登録する")
    q.add_argument("--start", default="0900", help="当日の10分おきの開始時刻（既定 0900）")
    q.add_argument("--no-predict", action="store_true", help="--schedule のときの 6頭BOX の予想の記録（predict --sheet）をしない")
    q.add_argument("--no-backup", action="store_true", help="予備の買い目を作らない")
    q.add_argument("--k", type=float, default=None, help="この日だけ最初の金額の余裕 k を変える（既定は固定した値か 1.4）")
    q.add_argument("--m", type=float, default=None, help="この日だけ付け替えの目標 m を変える（既定は固定した値か 1.00）")
    q.add_argument("--final-minutes", type=int, default=None,
                   help="この日だけ最終の買い目を作る時刻（発走の何分前）を変える（既定は固定した値か 20）")
    q.add_argument("--fill", default=None, choices=["on", "off"],
                   help="v24 この日だけ F'（15点で予算が余ったら入れ替え）を on/off（既定は固定した値か off）")
    q.set_defaults(func=_cmd_prep)
    q = sub.add_parser("update", help="当日：速報 → 当日の傾向 → 買い目 → シート（タスクスケジューラから）")
    q.add_argument("--date", default=None, help="YYYYMMDD（既定は今日）")
    q.add_argument("--now", default=None, help="時刻を指定して動かす（HHMM。確認用）")
    q.add_argument("--no-sheet", action="store_true", help="シートに書かない")
    q.add_argument("--log-file", default=None, help="出力をこのファイルに追記する（タスクスケジューラ用）")
    q.add_argument("--no-drift", action="store_true", help="20分前ごろのオッズ（全レース）を集めない")
    q.set_defaults(func=_cmd_update)
    q = sub.add_parser("check-results", help="保存した当日の結果（0B12）の確認：着順の確定と、当日の傾向に使えるレース（買い目は作らない）")
    q.add_argument("--date", default=None, help="YYYYMMDD（既定は今日）")
    q.set_defaults(func=_cmd_check_results)
    q = sub.add_parser("sheet", help="保存した買い目からシートだけを書き直す（買い目は作り直さない）")
    q.add_argument("--date", default=None, help="YYYYMMDD（既定は今日）")
    q.add_argument("--replay", action="store_true", help="ドライランの分（シート「当日の買い目（再現）」「スマホ（再現）」）")
    q.add_argument("--now", default=None, help="スマホ用タブをこの時刻の状態で書く（HHMM。確認用）")
    q.add_argument("--mobile-only", action="store_true", help="スマホ用タブだけを書き直す")
    q.add_argument("--sample", action="store_true", help="スマホ用タブの見本（各状態）をタブ「スマホ（見本）」に書く")
    q.set_defaults(func=_cmd_sheet)
    q = sub.add_parser("keepawake", help="（update が起こす）最後の発走のあとまで待機中のスリープを防ぐ")
    q.add_argument("--date", required=True)
    q.add_argument("--until", required=True, help="HHMM")
    q.set_defaults(func=_cmd_keepawake)
    q = sub.add_parser("schedule", help="タスクスケジューラへの登録（--remove で削除）")
    q.add_argument("--date", default=None)
    q.add_argument("--remove", action="store_true")
    q.add_argument("--start", default="0900")
    q.set_defaults(func=_cmd_schedule)
    q = sub.add_parser("replay", help="練習（ドライラン）：過去の日の流れを再現")
    q.add_argument("--date", required=True, help="YYYYMMDD")
    q.add_argument("--at", default=None, help="この時刻の1回だけ（HHMM）。省略で朝から10分おき")
    q.add_argument("--refit", action="store_true")
    q.add_argument("--sheet", action="store_true", help="シート「当日の買い目（再現）」にも書く")
    q.set_defaults(func=_cmd_replay)
    q = sub.add_parser("score", help="答え合わせ：最終の買い目を実際の払戻で（月曜の fetch のあと）")
    q.add_argument("--sheet", action="store_true", help="シート「当日の答え合わせ」にも書く")
    q.add_argument("--replay-dates", default=None,
                   help="ドライランの最終の買い目も、本番とは分けて数える日付（カンマ区切り。例 20261114）")
    q.set_defaults(func=_cmd_score)
    q = sub.add_parser("drift", help="集めた20分前ごろのオッズと確定オッズのずれの表（月曜の fetch-odds のあと）")
    q.add_argument("--since", default=None, help="この日以降（YYYYMMDD）")
    q.set_defaults(func=_cmd_drift)
    q = sub.add_parser("practice", help="v15 全レースの練習の記録（月曜に。集めた20分前ごろのオッズで F を作り、実際の払戻で答え合わせ）")
    q.add_argument("--date", default=None, help="YYYYMMDD・カンマ区切り・範囲（20261107-20261115）。--explain なら省略で全部の記録")
    q.add_argument("--refit", action="store_true", help="その日の prep.json が無いとき、保存した係数を使わず推定し直す")
    q.add_argument("--explain", action="store_true", help="v19：当たったのに5万円に届かなかったレースの調査（記述だけ。記録は変えない）")
    q.add_argument("--at", default="20", choices=["20", "10"],
                   help="v19：10 なら、同じレースで20分前に作った F と10分前に作った F を比べる（ふだんの記録 records.csv は変えない）")
    q.add_argument("--sheet", action="store_true", help="シート「練習（全レース）」にも書く")
    q.set_defaults(func=_cmd_practice)
    q = sub.add_parser("freeze", help="係数を固定する（12月中旬）")
    q.add_argument("--source", default=None, help="固定する係数のファイル（既定は最新の coefs_*.json）")
    q.add_argument("--k", type=float, default=None, help="最初の金額の余裕 k（既定 1.4）")
    q.add_argument("--m", type=float, default=None, help="付け替えの目標 m（5万円 × m。既定 1.00）")
    q.add_argument("--final-minutes", type=int, default=None, help="最終の買い目を作る時刻（発走の何分前。既定 20）")
    q.add_argument("--fill", default=None, choices=["on", "off"], help="v24 F'（15点で予算が余ったら入れ替え）。既定 off（今の F）")
    q.set_defaults(func=_cmd_freeze)
    sub.add_parser("unfreeze", help="係数の固定をやめる").set_defaults(func=_cmd_unfreeze)
    q = sub.add_parser("decide-final", help="v19 最終の買い目を作る時刻（20分前か10分前か）を、結果を見る前に決めたルールで1回だけ決める（12月中旬）")
    q.add_argument("--rerun-reason", default=None, help="やり直すときだけ：直した実装のバグの説明")
    q.set_defaults(func=_cmd_decide_final)
    q = sub.add_parser("why", help="v22 なぜこの組を選ばなかったか（その時刻の入力で作り直し、貪欲法の順と指定した組の効率。記述だけ）")
    q.add_argument("--date", required=True, help="YYYYMMDD")
    q.add_argument("--race", type=int, default=None, help="レース番号（例 11）。省略でその日の重賞すべて")
    q.add_argument("--venue", default=None, help="競馬場名の一部（同じ日に同じレース番号の重賞が2つあるとき。例 京都）")
    q.add_argument("--combo", action="append", default=None,
                   help="見る組（複数可）。例 \"3連複:1-2-14\"・\"3連単:1-2-14\"。省略すると確定データの実際に来た組")
    q.add_argument("--at", default="final", choices=["final", "provisional", "both"], help="最終・仮・両方（両方なら比べ方も）")
    q.set_defaults(func=lambda a: __import__("src.why", fromlist=["x"]).run_why(a))
    q = sub.add_parser("prov-final", help="v22 本番の重賞すべてで、仮の買い目と最終の買い目を実際の払戻で並べる（記述だけ）")
    q.add_argument("--since", default="20261031", help="この日以降の本番（既定 20261031）")
    q.set_defaults(func=lambda a: __import__("src.why", fromlist=["x"]).run_prov_final(a))
    q = sub.add_parser("parity", help="v23 本番の流れ（compute_plan）と検証の流れ（v9 の F）が同じ答えを出すか（記述だけ・平日に）")
    q.add_argument("--years", default="2024,2025", help="対象の年（カンマ区切り。既定 2024,2025）")
    q.add_argument("--n", type=int, default=300, help="平場・重賞それぞれ何レース（無作為。既定 300）")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--calib-n", type=int, default=5000, help="較正の表に使う検証の平場のレース数（0 で全部。既定 5000）")
    q.add_argument("--calib-all-years", action="store_true", help="較正の表も --years の年だけにする")
    q.add_argument("--no-calibration", action="store_true", help="較正の表（検証の平場）を出さない")
    q.add_argument("--folds", type=int, default=None, help=argparse.SUPPRESS)
    q.add_argument("--rounds", type=int, default=predict.DEFAULT_ROUNDS, help=argparse.SUPPRESS)
    q.set_defaults(func=lambda a: __import__("src.parity", fromlist=["x"]).run_parity(a))
    q = sub.add_parser("parity-live", help="v23 本番で使った入力（速報の結果・脚質スコア・p）と確定データで作り直した入力を比べる（記述だけ）")
    q.add_argument("--date", default=None, help="YYYYMMDD（カンマ区切り。既定は 10/31 からの全部の自動実行の日）")
    q.set_defaults(func=lambda a: __import__("src.parity", fromlist=["x"]).run_parity_live(a))
    q = sub.add_parser("app-preview", help="v17 ウェブアプリの画面を、PC のブラウザで見る HTML に書き出す（シートには書かない）")
    q.add_argument("--date", default=None, help="YYYYMMDD：その日の保存した買い目から（省略すると各状態の見本）")
    q.add_argument("--now", default=None, help="この時刻の状態で（HHMM。--date と一緒に）")
    q.add_argument("--replay", action="store_true", help="ドライランの分から")
    q.add_argument("--out", default=None, help="書き出す場所（既定 data/raceday/app_preview.html）")
    q.add_argument("--open", action="store_true", help="書き出したあとブラウザで開く")
    q.set_defaults(func=_cmd_app_preview)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
