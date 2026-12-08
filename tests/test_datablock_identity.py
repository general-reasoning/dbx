"""
A stack's type names its DATABLOCK -- a table's, its TABLET -- so the class is identity.

It did not: an identity names no class, and a table spelled with the topic
markers carries none of its TABLET's topics, so pointing a stack at another datablock
class left its hash, and its `done`, exactly where they were.

The entry is the class's fqcn: `DATABLOCK=<fqcn>` -- `TABLET=<fqcn>` for a table --
after the spec, before the version and the topics. `with_datablock=False` computes
a type under the rules from before, as reconstructing a stack built then needs;
a Specialization says the same with `DATABLOCK=None` -- a table's with `TABLET=None`.
"""
from dataclasses import dataclass

import pytest

from dbx.datablocks import DATAFILE, SAME, Datablock, Datastack
from dbx.datatables import DATASLICE, Datatablet, Datatable


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Leaf(Datablock):
    TOPICS = {'x': DATAFILE('x.txt')}


class OtherLeaf(Datablock):
    TOPICS = {'x': DATAFILE('x.txt')}


class Stack(Datastack):
    DATABLOCK = Leaf


class OtherStack(Datastack):
    DATABLOCK = OtherLeaf


class TabletA(Datatablet):
    TOPICS = {'a': DATASLICE(i='int')}


class TabletB(Datatablet):
    TOPICS = {'a': DATASLICE(i='int')}


class TableA(Datatable):
    TABLET = TabletA


class TableB(Datatable):
    TABLET = TabletB


def _made(cls, tmp_path):
    return cls(datalake=str(tmp_path))


class TestAStackNamesItsDatablock:

    def test_its_type_says_which(self, tmp_path):
        stack = _made(Stack, tmp_path)
        assert f"/DATABLOCK={Leaf.fqcn}/version=" in stack.typestr()
        assert stack.type()['DATABLOCK'] == Leaf.fqcn

    def test_another_datablock_class_is_another_stack(self, tmp_path):
        assert _made(Stack, tmp_path).hash != _made(OtherStack, tmp_path).hash

    def test_the_old_rules_did_not_tell_them_apart(self, tmp_path):
        a, b = _made(Stack, tmp_path), _made(OtherStack, tmp_path)
        assert 'DATABLOCK=' not in a.typestr(with_datablock=False)
        assert a.get_hash(with_datablock=False) == b.get_hash(with_datablock=False)
        assert 'DATABLOCK' not in a.type(with_datablock=False)

    def test_a_stack_declaring_no_datablock_names_none(self, tmp_path):
        class Bare(Datastack):
            pass
        with pytest.warns(FutureWarning):
            bare = _made(Bare, tmp_path)
        assert 'DATABLOCK=' not in bare.typestr()


class TestATableNamesItsTablet:

    def test_as_TABLET_and_not_DATABLOCK(self, tmp_path):
        tp = _made(TableA, tmp_path).typestr()
        assert f"/TAB={TabletA.fqcn}/version=" in tp and 'DATABLOCK=' not in tp

    def test_another_TABLET_is_another_table(self, tmp_path):
        assert _made(TableA, tmp_path).hash != _made(TableB, tmp_path).hash

    def test_editing_the_TABLET_in_place_does_not_rekey_the_table(self, tmp_path, monkeypatch):
        """The limit of naming the fqcn: the class is named, not its contents.

        See the KNOWN GAP in Datatable's docstring.
        """
        before = _made(TableA, tmp_path).hash
        monkeypatch.setattr(TabletA, 'TOPICS', {'a': DATASLICE(i='int', j='int')})
        assert _made(TableA, tmp_path).hash == before


class TestASpecializationSaysWhichRules:

    def test_DATABLOCK_None_reconstructs_the_old_rules(self, tmp_path):
        stack = _made(Stack, tmp_path)
        sp = Datastack.Specialization(spec={}, topics={}, DATABLOCK=None)
        assert 'DATABLOCK=' not in stack.get_typestr(sp)

    def test_DATABLOCK_SAME_is_this_stacks_own_and_a_string_another(self, tmp_path):
        stack = _made(Stack, tmp_path)
        own = Datastack.Specialization(spec={}, topics={})
        assert own.DATABLOCK is SAME and f"DATABLOCK={Leaf.fqcn}" in stack.get_typestr(own)
        other = Datastack.Specialization(spec={}, topics={}, DATABLOCK='pkg.OldLeaf')
        assert "DATABLOCK=pkg.OldLeaf" in stack.get_typestr(other)

    def test_it_round_trips(self):
        sp = Datastack.Specialization(spec={}, topics={'x': 'x.txt'}, DATABLOCK=None)
        again = Datastack.Specialization.from_record(sp.to_dict())
        assert again.DATABLOCK is None and again.key == sp.key
        assert Datastack.Specialization(spec={}, topics={'x': 'x.txt'}).key != sp.key

    def test_anything_else_is_refused(self):
        with pytest.raises(TypeError, match="DATABLOCK= is SAME, None or a datablock fqcn"):
            Datastack.Specialization(spec={}, topics={}, DATABLOCK=Leaf)

    def test_a_datablock_specialization_has_no_DATABLOCK_and_a_tables_calls_it_TABLET(self, tmp_path):
        assert not hasattr(Datablock.Specialization(spec={}, topics={}), 'DATABLOCK')
        sp = Datatable.Specialization(spec={}, topics={}, TABLET=None)
        assert not hasattr(sp, 'DATABLOCK')
        assert 'TAB=' not in _made(TableA, tmp_path).get_typestr(sp)
        assert f"TAB={TabletA.fqcn}" in _made(TableA, tmp_path).get_typestr(
            Datatable.Specialization(spec={}, topics={}))
        with pytest.raises(TypeError, match="TABLET= is SAME, None or a TABLET fqcn"):
            Datatable.Specialization(spec={}, topics={}, TABLET=TabletA)

    def test_a_plain_datablock_specialization_names_the_stacks_own(self, tmp_path):
        """SAME, as Datastack.Specialization's default: nothing to say about the datablock class."""
        stack = _made(Stack, tmp_path)
        assert f"DATABLOCK={Leaf.fqcn}" in stack.get_typestr(Datablock.Specialization(spec={}, topics={}))


class TestItsNameUntil20261208:
    """A stack's manifest named its DATABLOCK `BLOCK` until 2026-12-08: `legacy=['BLOCK']` reaches what was built then."""

    def test_a_legacy_BLOCK_specialization_has_the_hash_the_stack_had(self, tmp_path):
        import hashlib
        class Topical(Datastack):
            DATABLOCK = Leaf
            TOPICS = {'done': DATAFILE('done.txt')}
        stack = _made(Topical, tmp_path)
        sp = Datastack.Specialization(spec={}, topics=dict(Topical.TOPICS), legacy=['BLOCK'])
        before = stack.manifeststr().replace(f"/DATABLOCK={Leaf.fqcn}/", f"/BLOCK={Leaf.fqcn}/")
        assert stack.get_manifeststr(sp) == before
        assert stack.get_hash(sp) == hashlib.sha256(before.encode()).hexdigest() != stack.hash

    def test_BLOCK_is_kept_with_all_and_a_table_names_neither(self, tmp_path):
        sp = Datastack.Specialization(spec={}, topics=SAME, legacy=['all', 'BLOCK'])
        assert sp.legacy == ('all', 'BLOCK')
        table = _made(TableA, tmp_path)
        assert f"TAB={TabletA.fqcn}" in table.manifeststr() and 'BLOCK=' not in table.manifeststr()

    def test_its_field_and_its_keywords_are_taken_under_their_old_names(self, tmp_path):
        assert Datastack.Specialization(spec={}, topics={}, BLOCK=None).DATABLOCK is None
        with pytest.raises(TypeError, match="not both"):
            Datastack.Specialization(spec={}, topics={}, BLOCK=None, DATABLOCK='pkg.Leaf')
        with pytest.warns(DeprecationWarning, match="use_datablock_specializations"):
            stack = Stack(datalake=str(tmp_path), use_block_specializations=False)
        assert stack.use_datablock_specializations is False

    def test_a_stack_declaring_BLOCK_declares_its_DATABLOCK(self):
        with pytest.warns(DeprecationWarning, match="BLOCK is named DATABLOCK"):
            class Old(Datastack):
                BLOCK = Leaf
        assert Old.DATABLOCK is Leaf

    def test_its_members_answer_under_their_old_names(self, tmp_path):
        class Counted(Datastack):
            DATABLOCK = Leaf

            @property
            def n_datablocks(self):
                return 2

            def __datablock__(self, idx):
                return Leaf(datalake=str(tmp_path))
        stack = Counted(datalake=str(tmp_path))
        assert stack.n_blocks == 2 and stack.block(0).hash == stack.datablock(0).hash
