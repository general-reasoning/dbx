"""
A VAR field holding Datablocks in a list, tuple or dict -- recursively -- holds as many nested datablocks, each by its path.

Each element is what a field holding one datablock is: in its container's identity by its spec alone -- not its tag or
ops -- walked and built by the tree walks (`evals[0]`, `evals[1]`, ...), validated as its upstream, locked shared
by a build of its container, and specialized: when an element's hash moves, its container finds its past build
through the element's own specializations. Before, an element entered the identity as its repr, as constructed.

    Comparison(evals=(Eval(model=Model), Eval(model=Model)))
    Board(boards={'zero': Eval, 'tuned': [Eval, 'not a datablock']})
"""
from dataclasses import dataclass

import pytest

from dbx.datablocks import DATAFILE, SAME, Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Built(Datablock):
    TOPICS = {'out': DATAFILE('out.txt')}

    def __build__(self):
        with open(self.path('out', ensure_dirpath=True), 'w') as f:
            f.write(type(self).__name__)


class Model(Built):
    VERSION = '1'

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1


class Eval(Built):
    @dataclass
    class VAR(Datablock.VAR):
        model: Datablock = None
        k: int = 1


class Comparison(Built):
    @dataclass
    class VAR(Datablock.VAR):
        evals: tuple = ()


class Board(Built):
    @dataclass
    class VAR(Datablock.VAR):
        boards: dict = None


class Skipping(Comparison):
    TREE_SKIP_BUILDING = ('evals',)


# --- an element's class gains a field, VERSION 1 -> 2, as SCVQATrain gained ckpt_builder ---------------------

class NewModel(Built):
    VERSION = '2'
    SPECIALIZATIONS = [Datablock.Specialization(spec={'ckpt': None}, topics=SAME, version='1',
                                                note="VERSION 2 added ckpt; None is what VERSION 1 built")]

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 1
        ckpt: str | None = None


def comparison(url, model=Model, cls=Comparison, **element_kwargs):
    evals = tuple(Eval(datalake=url, anchor='Eval', spec={'model': model(datalake=url, anchor='Model', spec={'n': n}),
                                                          'k': n}, **element_kwargs)
                  for n in (1, 2))
    return cls(datalake=url, anchor='Comparison', spec={'evals': evals})


def test_an_element_enters_the_identity_by_its_type_not_its_tag_or_ops(tmp_path):
    url = str(tmp_path)
    plain = comparison(url)
    assert comparison(url, tag='tagged', n_workers=4).hash == plain.hash, "an element's tag and ops are not its identity"
    assert plain._typed_specdict_()['evals'] == tuple(e._typed_identity_() for e in plain.var.evals)


def test_an_element_changed_moves_the_hash(tmp_path):
    url = str(tmp_path)
    one = comparison(url)
    evals = (one.var.evals[0], Eval(datalake=url, anchor='Eval', spec={'model': one.var.evals[1].var.model, 'k': 3}))
    assert Comparison(datalake=url, anchor='Comparison', spec={'evals': evals}).hash != one.hash


def test_the_tree_walks_each_element(tmp_path):
    url = str(tmp_path)
    c = comparison(url)
    paths = [path for path, _ in c.walk_tree()]
    assert paths == [('evals[0]', 'model'), ('evals[0]',), ('evals[1]', 'model'), ('evals[1]',), ()]
    assert set(c.valid_var()) == {'evals[0]', 'evals[1]'}


def test_an_element_unbuilt_is_an_upstream_not_valid(tmp_path):
    url = str(tmp_path)
    c = comparison(url)
    assert not c.valid_var(reduce=True)
    c.build_tree()
    assert c.valid_var(reduce=True) and all(e.valid() for e in c.var.evals) and c.valid()


def test_a_skipped_field_skips_every_element(tmp_path):
    url = str(tmp_path)
    c = comparison(url, cls=Skipping)
    assert [path for path, _ in c.walk_tree()] == [()]
    assert [path for path, _ in c.walk_tree('TREE_SKIP_VALIDATION')][:2] == [('evals[0]', 'model'), ('evals[0]',)]


def test_a_build_reads_every_element(tmp_path):
    url = str(tmp_path)
    c = comparison(url)
    expected = {b.anchorkeypath for e in c.var.evals for b in (e, e.var.model)}
    assert {d.anchorkeypath for d in c._inputs_()} == expected
    assert comparison(url, cls=Skipping)._inputs_() == [], "nor a skipped field's"


def test_an_element_moved_is_found_through_its_own_past(tmp_path):
    """The elements' models gained a field: the comparison's hash moved, and its old build is adopted, tree and all."""
    url = str(tmp_path)
    old = comparison(url).build_tree()
    new = comparison(url, model=NewModel)
    assert new.hash != old.hash
    row = new.find_specialization()
    assert row is not None and row.hash == old.hash
    assert set(row.specialization.nested) == {'evals[0]', 'evals[1]'}
    new.try_specialize_tree()
    assert new.valid() and all(e.valid() for e in new.var.evals)


def test_a_composed_element_past_round_trips_as_a_record(tmp_path):
    url = str(tmp_path)
    comparison(url).build_tree()
    new = comparison(url, model=NewModel)
    composed = new.find_specialization().specialization
    back = Datablock.Specialization.from_record(composed.to_dict())
    assert back == composed and new.get_hash(back) == new.get_hash(composed)


def test_legacy_containers_renders_the_elements_as_constructed(tmp_path):
    """`legacy=['containers']` reconstructs the identity from before: the elements' repr, tag and ops too."""
    url = str(tmp_path)
    c = comparison(url, tag='tagged')
    legacy = Datablock.Specialization(spec={}, topics=SAME, legacy=['containers'])
    typestr = c.typestr(specialization=legacy)
    assert repr(c.var.evals[0]) in typestr and "tag='tagged'" in typestr
    assert c.get_hash(legacy) != c.hash
    assert c.get_hash(legacy) != comparison(url).get_hash(legacy), "then, an element's tag was its identity"


def board(url, model=Model, **element_kwargs):
    evals = [Eval(datalake=url, anchor='Eval', spec={'model': model(datalake=url, anchor='Model', spec={'n': n}),
                                                     'k': n}, **element_kwargs)
             for n in (1, 2)]
    return Board(datalake=url, anchor='Board', spec={'boards': {'zero': evals[0], 'tuned': [evals[1], 'not a datablock']}})


def test_a_dict_nests_its_blocks_recursively_by_key(tmp_path):
    url = str(tmp_path)
    b = board(url)
    assert board(url, tag='tagged', n_workers=4).hash == b.hash, "an element's tag and ops are not its identity"
    zero, tuned = b.var.boards['zero'], b.var.boards['tuned'][0]
    assert b._typed_specdict_()['boards'] == {'zero': zero._typed_identity_(),
                                              'tuned': [tuned._typed_identity_(), 'not a datablock']}
    assert [path for path, _ in b.walk_tree()] == [("boards['zero']", 'model'), ("boards['zero']",),
                                                   ("boards['tuned'][0]", 'model'), ("boards['tuned'][0]",), ()]
    assert {d.anchorkeypath for d in b._inputs_()} == {x.anchorkeypath for e in (zero, tuned) for x in (e, e.var.model)}


def test_a_dict_without_blocks_renders_as_before(tmp_path):
    b = Board(datalake=str(tmp_path), anchor='Board', spec={'boards': {'a': [1, 2], 'b': {'c': 'd'}}})
    assert b._typed_specdict_()['boards'] == {'a': [1, 2], 'b': {'c': 'd'}} and list(b.walk_tree()) == [((), b)]


def test_a_block_moved_in_a_dict_is_found_through_its_own_past(tmp_path):
    url = str(tmp_path)
    old = board(url).build_tree()
    new = board(url, model=NewModel)
    assert new.hash != old.hash
    row = new.find_specialization()
    assert row is not None and row.hash == old.hash
    assert set(row.specialization.nested) == {"boards['zero']", "boards['tuned'][0]"}
    new.try_specialize_tree()
    assert new.valid() and all(e.valid() for _, e in new.walk_tree(exclude_self=True))
