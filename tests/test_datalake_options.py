import dbx
from dbx import env
from dbx.databits import location_options


def test_datalake_options_split_off(monkeypatch):
    monkeypatch.setenv("DBX_STORAGE_OPTIONS", "port=2;user=me")
    monkeypatch.setenv("DBX_DATALAKE", "ssh://ws/mnt/lake|port=22;config=c")
    assert env.DBX_DATALAKE == "ssh://ws/mnt/lake"
    assert dbx.default_datalake() == "ssh://ws/mnt/lake"
    assert dbx.default_storage_options() == {"port": "22", "user": "me", "config": "c"}


def test_plain_datalake_unchanged(monkeypatch):
    monkeypatch.setenv("DBX_STORAGE_OPTIONS", "port=2")
    monkeypatch.setenv("DBX_DATALAKE", "/mnt/a|b/lake")  # a '|' with no options after it is the path's
    assert env.DBX_DATALAKE == "/mnt/a|b/lake"
    assert dbx.default_storage_options() == {"port": "2"}
    monkeypatch.delenv("DBX_DATALAKE")
    assert env.DBX_DATALAKE is None and dbx.default_storage_options() == {"port": "2"}


def test_location_options():
    assert location_options("sftp://h/l|port=9", {"port": "1", "x": "y"}) == ("sftp://h/l", {"port": "9", "x": "y"})
    assert location_options("/l", {}) == ("/l", {})


def test_kube_record_is_bare():
    from dbx.kube import _bare_

    assert _bare_("sftp://h/l|port=9") == "sftp://h/l" and _bare_(None) is None
