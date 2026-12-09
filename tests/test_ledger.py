"""v25：試した案ごとの結果の一覧（src/ledger.py）。保存した結果のファイルを読むだけ。本物のシート等には触れない。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import ledger  # noqa: E402


def _w(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def test_ledger_reads_saved_results_and_marks_missing(tmp_path, capsys):
    root = tmp_path / "data"
    jv = root / "jvlink"
    jv.mkdir(parents=True)
    _w(root / "v8" / "tilt_compare.csv", [
        {"確率": "市場だけ", "レース数": 5000, "log-loss（1着）": 2.0, "AUC": 0.8, "キャリブレーション誤差": 0.004},
        {"確率": "市場＋開催の傾向（3c）", "レース数": 5000, "log-loss（1着）": 1.999, "AUC": 0.8001, "キャリブレーション誤差": 0.004}])
    _w(root / "v8" / "tilt_coefs.csv", [
        {"検証fold": 2, "β（市場）": 1.0, "θ（開催_内枠×枠位置）": 0.1, "案": "3c"},
        {"検証fold": 3, "β（市場）": 1.0, "θ（開催_内枠×枠位置）": -0.05, "案": "3c"}])
    _w(root / "v8" / "final_compare.csv", [
        {"確率": "市場だけ", "レース数": 42000, "達成率": 0.115, "下限": 0.112, "上限": 0.118},
        {"確率": "市場＋開催の傾向（3c）", "レース数": 42000, "達成率": 0.113, "下限": 0.110, "上限": 0.116}])
    _w(root / "v8" / "final_compare_paired.csv", [
        {"確率": "市場＋開催の傾向（3c）", "レース数": 42000, "こちらだけ熱い当たり": 300, "市場だけだけ熱い当たり": 384,
         "両方": 4400, "差": -0.002, "差の下限": -0.004, "差の上限": 0.0001, "p値": 0.0012, "比べる相手": "市場だけ"}])
    _w(root / "v8" / "growth_judgement.csv", [
        {"判定": "差し替えない（F は「市場＋当日の傾向（3b）」のまま）", "差し替える": False, "レース数": 42000, "差": -0.001,
         "差の下限": -0.003, "差の上限": 0.001, "p値": 0.3, "ルール": "下限が 0 を超えたら差し替える", "サンプル": "全部"}])
    _w(root / "v8" / "growth_coefs.csv", [
        {"検証fold": 2, "θ（AtCoder型_伸び）": -0.001, "θ×SD（AtCoder型_伸び）": -0.01},
        {"検証fold": 3, "θ（AtCoder型_伸び）": -0.002, "θ×SD（AtCoder型_伸び）": -0.015}])
    cd = root / "v9" / "confirm_20261026_120000"
    _w(cd / "judgement.csv", [
        {"比較": "F（券種混合・市場＋3b） − B（モデルの上位6頭BOX）", "レース数": 1643, "前者だけ熱い当たり": 150, "後者だけ熱い当たり": 53,
         "両方": 33, "差": 0.059, "差の下限": 0.0375, "差の上限": 0.0809, "p値": 1e-11, "合格": True, "判定": "F を採用", "ルール": "下限 > 0"}])
    _w(cd / "summary.csv", [{"案": "F（券種混合・市場＋3b）", "レース数": 1643, "達成率": 0.1114, "下限": 0.096, "上限": 0.128},
                            {"案": "B（モデルの上位6頭BOX）", "レース数": 1643, "達成率": 0.0523, "下限": 0.042, "上限": 0.064}])
    _w(jv / "v6_results" / "start_year.csv", [
        {"条件": "学習開始1995", "重賞R数": 2002, "熱い当たり": 95, "達成率": 0.0475, "下限": 0.039, "上限": 0.058,
         "差（−学習開始2003）": 0.001, "差の下限": -0.005, "差の上限": 0.007, "p値": 0.8, "こちらだけ当たり": 30, "学習開始2003だけ当たり": 28},
        {"条件": "学習開始2003", "重賞R数": 2002, "熱い当たり": 93, "達成率": 0.0465, "下限": 0.038, "上限": 0.057}])
    out = tmp_path / "out"
    assert ledger.main(["--data", str(jv), "--out", str(out)]) == 0
    t = pd.read_csv(out / "ledger.csv", encoding="utf-8-sig").set_index("案")
    c3 = t.loc["3c"]
    assert c3["差［区間］・p値"] == "-0.20%［-0.40%, +0.01%］（95%）・p 0.001"
    assert c3["片方だけ熱い当たり（この案／相手）"] == "300 ／ 384" and c3["判定"] == "不採用"
    assert "達成率は下がった" in c3["外した理由・メモ"] and "符号がそろわない" in c3["外した理由・メモ"]
    assert "42,000 レース（全レース）" in c3["評価したレース"] and "AUC" in c3["1着の予測（log-loss・AUC・キャリブレーション誤差）"]
    g = t.loc["v8d-2 市場＋3b＋伸び"]
    assert g["判定"].startswith("差し替えない") and "θ×SD -0.013" in g["係数（θ・θ×SD・fold の符号）"]
    assert "市場が織り込み済み" in g["外した理由・メモ"]                                   # |θ×SD| < 0.02
    v9 = t.loc["v9 F 券種混合・市場＋3b"]
    assert v9["判定"] == "F を採用" and "（97.5%）" in v9["差［区間］・p値"] and v9["片方だけ熱い当たり（この案／相手）"] == "150 ／ 53"
    assert v9["達成率（この案）"].startswith("11.14%") and "5.23%" in v9["比べた相手"]
    sy = t.loc["学習開始 1995年（2003年と比べる）"]
    assert sy["判定"] == "不採用（2003年のまま）" and sy["片方だけ熱い当たり（この案／相手）"] == "30 ／ 28"
    # ファイルが無い案は「記録なし」
    assert t.loc["1.5 格・着差・推移・タイム指数", "1着の予測（log-loss・AUC・キャリブレーション誤差）"] == "記録なし"
    assert t.loc["1.5 格・着差・推移・タイム指数", "結果のファイル"].endswith("（無い）")
    md = (out / "ledger.md").read_text(encoding="utf-8")
    assert "| 3c |" in md and "合計 71" in md
    assert "結果のファイルが無かった案" in capsys.readouterr().out
    # レースごとの行（データそのもの）は載せない：抜き書きは 60 行以下の集計表だけ
    assert "ledger_details" and (out / "ledger_details.md").exists()
