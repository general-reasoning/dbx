"""Tests for dbx.valid() / datablocks.valid()."""
import os
import sys
import pytest

import dbx.datablocks as dbxmod
from dbx.datablocks import Datablock, valid


class SampleDatablock(Datablock):
    TOPICS = {'data': 'data.txt'}

    def __build__(self):
        with open(self.path('data', ensure_dirpath=True), 'w') as f:
            f.write("hello world\n")


class SecondDatablock(Datablock):
    TOPICS = {'output': 'output.txt'}

    def __build__(self):
        with open(self.path('output', ensure_dirpath=True), 'w') as f:
            f.write("result\n")


class TestValidProgrammatic:

    def test_valid_single_anchor(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        dblk = SampleDatablock(datalake=str(tmp_path))
        dblk.build()

        anchor_str = dblk.anchor
        res = valid(SampleDatablock, datalake=str(tmp_path))
        assert isinstance(res, dict)
        assert res[SampleDatablock] is True

        res_str = valid(anchor_str, datalake=str(tmp_path))
        assert res_str[anchor_str] is True

    def test_valid_summary_mode(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        dblk = SampleDatablock(datalake=str(tmp_path))
        dblk.build()

        assert valid(SampleDatablock, summary=True, datalake=str(tmp_path)) is True

    def test_valid_invalid_data(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        dblk = SampleDatablock(datalake=str(tmp_path))
        dblk.build()

        # Delete the built data file to make .valid() return False
        os.remove(dblk.path('data'))
        assert dblk.valid() is False

        res = valid(SampleDatablock, datalake=str(tmp_path))
        assert res[SampleDatablock] is False
        assert valid(SampleDatablock, summary=True, datalake=str(tmp_path)) is False

    def test_valid_nonexistent_anchor(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        res = valid("nonexistent.AnchorKey", datalake=str(tmp_path))
        assert res["nonexistent.AnchorKey"] is False
        assert valid("nonexistent.AnchorKey", summary=True, datalake=str(tmp_path)) is False

    def test_valid_multiple_anchors(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b1 = SampleDatablock(datalake=str(tmp_path))
        b1.build()

        b2 = SecondDatablock(datalake=str(tmp_path))
        b2.build()

        # Both valid
        res = valid(SampleDatablock, SecondDatablock, datalake=str(tmp_path))
        assert res[SampleDatablock] is True
        assert res[SecondDatablock] is True
        assert valid(SampleDatablock, SecondDatablock, summary=True, datalake=str(tmp_path)) is True

        # Corrupt b2
        os.remove(b2.path('output'))
        res = valid(SampleDatablock, SecondDatablock, datalake=str(tmp_path))
        assert res[SampleDatablock] is True
        assert res[SecondDatablock] is False
        assert valid(SampleDatablock, SecondDatablock, summary=True, datalake=str(tmp_path)) is False

    def test_valid_with_n_workers(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = SampleDatablock(datalake=str(tmp_path))
        b.build()

        res = valid(SampleDatablock, n_workers=2, datalake=str(tmp_path))
        assert res[SampleDatablock] is True

    def test_valid_custom_events(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = SampleDatablock(datalake=str(tmp_path))
        b.build()

        # Single event in list -> returns boolean for anchor
        res_single = valid(SampleDatablock, events=['build:end'], datalake=str(tmp_path))
        assert res_single[SampleDatablock] is True

        # Multiple events -> returns dict mapping each event to boolean
        res_multi = valid(SampleDatablock, events=['build:end', 'nonexistent:event'], datalake=str(tmp_path))
        assert res_multi[SampleDatablock] == {'build:end': True, 'nonexistent:event': False}

        # Summary mode with multiple events -> returns False because nonexistent:event is False
        assert valid(SampleDatablock, events=['build:end', 'nonexistent:event'], summary=True, datalake=str(tmp_path)) is False


class TestValidCLI:

    def test_cli_invocation_dict(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = SampleDatablock(datalake=str(tmp_path))
        b.build()

        anchor_str = b.anchor
        monkeypatch.setattr(sys, 'argv', ['dbx.valid', anchor_str, '--datalake', str(tmp_path)])
        res = valid()
        assert res == {anchor_str: True}
        captured = capsys.readouterr()
        assert anchor_str in captured.out
        assert "True" in captured.out

    def test_cli_invocation_summary(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = SampleDatablock(datalake=str(tmp_path))
        b.build()

        anchor_str = b.anchor
        monkeypatch.setattr(sys, 'argv', ['dbx.valid', anchor_str, '--summary', '--datalake', str(tmp_path)])
        res = valid()
        assert res is True
        captured = capsys.readouterr()
        assert "True" in captured.out

    def test_cli_invocation_events(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
        b = SampleDatablock(datalake=str(tmp_path))
        b.build()

        anchor_str = b.anchor
        monkeypatch.setattr(sys, 'argv', ['dbx.valid', anchor_str, '--events', 'build:end', 'nonexistent:event', '--datalake', str(tmp_path)])
        res = valid()
        assert res == {anchor_str: {'build:end': True, 'nonexistent:event': False}}
        captured = capsys.readouterr()
        assert "build:end" in captured.out
        assert "nonexistent:event" in captured.out
