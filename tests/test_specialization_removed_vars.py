"""
A Specialization reaches builds made with a VAR field the class has since removed: `removed_vars`.

Pins (`spec=`) name fields the class added since, redirect_vars ones renamed; `removed_vars={field: value}` names a
field the narrower datablock had and this class no longer declares, at the value it held. The past rendering puts it
back, in its sorted place, so the reconstructed hash is the one built before the removal.
"""
from dataclasses import dataclass

import pytest

from dbx.datablocks import SAME, Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


def _write_(dblk):
    with open(dblk.path('out', ensure_dirpath=True), 'w') as f:
        f.write(str(dblk.var.a))


class Before(Datablock):
    """The class with the field still in it."""
    TOPICS = {'out': 'out.txt'}
    VERSION = '13'

    @dataclass
    class VAR(Datablock.VAR):
        a: int = 1
        components: tuple = ('images',)
        z: str = 'z'

    __build__ = _write_


class After(Datablock):
    """`components` removed, VERSION bumped: the builds at ('images',) are this datablock's."""
    TOPICS = {'out': 'out.txt'}
    VERSION = '14'
    ANCHOR = Before.anchor
    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics=SAME, version='13',
                                                removed_vars={'components': ('images',)},
                                                note='components removed; the old builds used images')]

    @dataclass
    class VAR(Datablock.VAR):
        a: int = 1
        z: str = 'z'

    __build__ = _write_


def test_a_removed_field_is_put_back_in_its_place_at_its_value(tmp_path):
    before, after = Before(datalake=str(tmp_path), spec={'a': 2}), After(datalake=str(tmp_path), spec={'a': 2})
    assert after.get_hash(After.SPECIALIZATIONS[0]) == before.hash != after.hash
    assert after.get_identitystr(After.SPECIALIZATIONS[0]) == before.identitystr()


def test_a_build_made_with_the_removed_field_is_adopted(tmp_path):
    before = Before(datalake=str(tmp_path), spec={'a': 2}).build()
    row = After(datalake=str(tmp_path), spec={'a': 2}).find_specialization()
    assert row is not None and row['hash'] == before.hash


def test_a_field_still_declared_is_no_removed_var(tmp_path):
    class Wrong(After):
        SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics=SAME, version='13', removed_vars={'a': 1})]

    with pytest.raises(ValueError, match='still declares'):
        Wrong(datalake=str(tmp_path)).find_specialization()


def test_removed_vars_key_the_specialization():
    one = Datablock.Specialization(spec={}, topics=SAME, removed_vars={'b': 1})
    two = Datablock.Specialization(spec={}, topics=SAME, removed_vars={'b': 2})
    assert one.key != two.key != Datablock.Specialization(spec={}, topics=SAME).key
    assert Datablock.Specialization.from_record(one.to_dict()) == one and 'removed_vars' in repr(one)


def test_a_copy_finds_a_datablock_at_the_source_under_the_older_identity_its_specialization_reconstructs(tmp_path):
    from dbx.pipelines import _copy_source_

    there, here = str(tmp_path / 'there'), str(tmp_path / 'here')
    Before(datalake=there, spec={'a': 2}).build()
    after = After(datalake=here, spec={'a': 2})
    url, granted, own = _copy_source_(after, lambda p: there + p[len(here):])
    assert url == Before(datalake=there, spec={'a': 2}).anchorkeypath and granted is None and not own
    assert _copy_source_(After(datalake=here, spec={'a': 3}), lambda p: there + p[len(here):]) == (None, None, False)
