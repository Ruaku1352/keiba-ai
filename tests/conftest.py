"""v21：テストの間は、外のもの（本物のシート・タスクスケジューラ・JV-Link・ネット・本物の data フォルダ）に触れない。

- 手元の local_settings.json と環境変数のシートの設定を読まないようにする
- 既定のシートの設定の読み込み（sheets.load_settings() を引数なしで）・gspread・sheets.open_worksheet・sheets.open_or_add_worksheet、schtasks と keepawake の起動、JV-Link の COM の生成、
  ネット（urllib.request.urlopen）が呼ばれたら、記録して例外にする。本番のコードがその例外を受け止めて先に進んでも
  見逃さないよう、テストの終わりに記録を確かめて、呼ばれていたらテストを失敗させる
- config.JV_DATA_DIR（predict.data_root() の元）を、テストごとの一時フォルダにする（差し替え漏れで本物の data に書かない）
- わざと偽物を渡すテスト（ws=…・run=…・com=…・spawn=… など）や、自分で monkeypatch するテストは今までどおり動く
"""

from __future__ import annotations

import subprocess
import sys
import types
import urllib.request

import pytest


class OutsideCalls(list):
    """テストの中で外に触れようとした呼び出しの記録。"""


@pytest.fixture(autouse=True)
def no_outside(monkeypatch, tmp_path_factory):
    calls = OutsideCalls()

    def guard(name):
        def f(*a, **k):
            calls.append(name)
            raise RuntimeError(f"テストの中で外のものに触れようとした: {name}")
        return f

    # シートの設定：手元の local_settings.json・環境変数を読まない
    safe = tmp_path_factory.mktemp("no_outside")
    monkeypatch.delenv("KEIBA_GOOGLE_KEY", raising=False)
    monkeypatch.delenv("KEIBA_SHEET_ID", raising=False)
    monkeypatch.setenv("KEIBA_SETTINGS", str(safe / "settings_that_do_not_exist.json"))

    # gspread：本物を読み込まず、偽物のモジュールにする（service_account が呼ばれたら失敗）
    fake = types.ModuleType("gspread")
    fake.service_account = guard("gspread.service_account")
    fake.WorksheetNotFound = type("WorksheetNotFound", (Exception,), {})
    monkeypatch.setitem(sys.modules, "gspread", fake)
    from src import config, sheets
    real_load = sheets.load_settings

    def load_settings(path=None):
        if path is None:                                   # 既定（手元の local_settings.json・環境変数）を読もうとした＝本物のシートへ行く途中
            calls.append("sheets.load_settings（本物のシートの設定）")
            raise RuntimeError("テストの中で外のものに触れようとした: sheets.load_settings（本物のシートの設定）")
        return real_load(path)
    monkeypatch.setattr(sheets, "load_settings", load_settings)
    monkeypatch.setattr(sheets, "open_worksheet", guard("sheets.open_worksheet"))
    monkeypatch.setattr(sheets, "open_or_add_worksheet", guard("sheets.open_or_add_worksheet"))

    # schtasks（install_task・remove_task・cleanup_old_tasks の既定の run）と keepawake の起動
    real_run, real_popen = subprocess.run, subprocess.Popen

    def outside(cmd) -> str | None:
        s = " ".join(map(str, cmd)) if isinstance(cmd, (list, tuple)) else str(cmd)
        if "schtasks" in s.lower():
            return "schtasks（タスクスケジューラ）"
        if "keepawake" in s:
            return "keepawake の起動"
        return None

    def run(cmd, *a, **k):
        name = outside(cmd)
        if name:
            calls.append(name)
            raise RuntimeError(f"テストの中で外のものに触れようとした: {name}")
        return real_run(cmd, *a, **k)

    def popen(cmd, *a, **k):
        name = outside(cmd)
        if name:
            calls.append(name)
            raise RuntimeError(f"テストの中で外のものに触れようとした: {name}")
        return real_popen(cmd, *a, **k)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", popen)

    # JV-Link の COM の生成。v21b：pywin32 が無い環境（Linux）でも、偽物の win32com を入れて同じ守りを効かせる
    # （v21 のままでは Linux だと ImportError で止まり、Windows でだけ本物の JV-Link に行くテストを見つけられなかった）
    dispatch = guard("win32com.client.Dispatch（JV-Link）")
    try:
        import win32com.client  # noqa: F401
        monkeypatch.setattr(win32com.client, "Dispatch", dispatch)
    except Exception:
        w32 = types.ModuleType("win32com")
        client = types.ModuleType("win32com.client")
        client.Dispatch = dispatch
        w32.client = client
        monkeypatch.setitem(sys.modules, "win32com", w32)
        monkeypatch.setitem(sys.modules, "win32com.client", client)

    # ネット
    monkeypatch.setattr(urllib.request, "urlopen", guard("urllib.request.urlopen（ネット）"))

    # data フォルダ：テストごとの一時フォルダ（predict.data_root() はこの1つ上）
    monkeypatch.setattr(config, "JV_DATA_DIR", str(safe / "data" / "jvlink"))

    yield calls
    if calls:
        pytest.fail("テストの中で外のものに触れようとした（本番のコードが例外を受け止めていても失敗にする）: "
                    + " / ".join(dict.fromkeys(calls)), pytrace=False)
