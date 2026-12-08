"""
Tests for dbx.exec() writing a journal entry when the evaluated result is a Datablock.

Covers:
    r = __eval__(s, globals(), cxt)
    if isinstance(r, Datablock):
        r.write_journal_entry(event="dbx:exec", note=s, inline_note=True)
    return r
"""

from dataclasses import dataclass
import pandas as pd
import pytest

import dbx
from dbx.datablocks import Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class ExecSampleDatablock(Datablock):
    """Minimal Datablock for dbx.exec testing."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        val: int = 42

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write(str(self.var.val))


def test_exec_writes_journal_entry_for_datablock(tmp_path, monkeypatch):
    """dbx.exec(s) records to $DBX_DATALAKE eval journal and NOT to the Datablock journal."""
    dbx_url = str(tmp_path / "exec_root")
    monkeypatch.setenv('DBX_DATALAKE', dbx_url)

    url = str(tmp_path / "exec_datablock")
    expr = f"ExecSampleDatablock(datalake='{url}')"
    res = dbx.exec(expr, ExecSampleDatablock=ExecSampleDatablock)

    assert isinstance(res, ExecSampleDatablock)
    res.build()
    # Datablock journal should NOT contain note string
    j_datablock = res.buildjournal()
    if not j_datablock.empty and 'event' in j_datablock.columns:
        assert 'dbx:exec' not in j_datablock['event'].values

    # $DBX_DATALAKE eval journal MUST contain the expression
    df_eval = dbx.journal()
    assert isinstance(df_eval, pd.DataFrame)
    assert not df_eval.empty
    assert expr in df_eval['exec'].values


def test_exec_returns_non_datablock_without_journal_error():
    """dbx.exec(s) returning a non-Datablock (int, str, dict) works without error."""
    assert dbx.exec("1 + 1") == 2
    assert dbx.exec("'hello'") == "hello"
    assert dbx.exec("dict(a=1, b=2)") == {"a": 1, "b": 2}


def test_exec_with_kwargs_and_datablock(tmp_path, monkeypatch):
    """dbx.exec(s, **kwargs) passes kwargs into context and records in eval journal."""
    dbx_url = str(tmp_path / "exec_root_kw")
    monkeypatch.setenv('DBX_DATALAKE', dbx_url)

    url = str(tmp_path / "exec_kw_datablock")
    expr = f"ExecSampleDatablock(datalake='{url}', spec=dict(val=val_param))"
    res = dbx.exec(expr, ExecSampleDatablock=ExecSampleDatablock, val_param=99)

    assert isinstance(res, ExecSampleDatablock)
    assert res.var.val == 99

    df_eval = dbx.journal()
    assert expr in df_eval['exec'].values
