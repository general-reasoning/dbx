"""
A nested datablock is in its container's identity by its own: in the signature, in its place, its spec, its VERSION
and its TOPICS, its own nested datablocks so in turn -- never its tag or ops.

So a child's VERSION bump moves every hash above it, as a change to its spec does: a container is never read as valid
over what an earlier version of its child computed. Before dbx 2026-12-08 a child entered by its spec alone; every
datablock with nested datablocks tries that identity of itself too (`legacy=['children']`), and adopts a build of it only when
each child it read then is this one -- recorded, as it is or as a past it declares, by the time of that build.

    Eval(model=Model)
"""
import ast
import os
from dataclasses import dataclass

import pytest

from dbx.datablocks import ABSENT, DATAFILE, SAME, Datablock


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


class Report(Built):
    @dataclass
    class VAR(Datablock.VAR):
        evals: tuple = ()


def evaluation(url, **model_kwargs):
    return Eval(datalake=url, anchor='Eval', spec={'model': Model(datalake=url, anchor='Model', spec={'n': 1},
                                                                  **model_kwargs)})


def report(url):
    return Report(datalake=url, anchor='Report', spec={'evals': (evaluation(url),)})


@pytest.fixture
def before():
    """Hashing as before dbx 2026-12-08, while it is entered: nested datablocks by their spec alone."""
    class Before:
        def __enter__(self):
            self.saved = Datablock.__dict__['_typed_identity_']
            Datablock._typed_identity_ = lambda self, specialization=None, legacy=None: (
                self._typed_specdict_(legacy=legacy) if specialization is None else
                self._typed_specdict_(legacy=legacy, omit=specialization.omitted,
                                      redirect_vars=specialization.redirect_vars, nested=specialization.nested))

        def __exit__(self, *exc):
            Datablock._typed_identity_ = self.saved
    return Before()


def test_a_childs_version_moves_its_containers_hash(tmp_path, monkeypatch):
    url = str(tmp_path)
    old = evaluation(url).hash
    monkeypatch.setattr(Model, 'VERSION', '2')
    assert evaluation(url).hash != old


def test_a_childs_topics_move_its_containers_hash(tmp_path, monkeypatch):
    url = str(tmp_path)
    old = evaluation(url).hash
    monkeypatch.setattr(Model, 'TOPICS', {'out': DATAFILE('out.txt'), 'more': DATAFILE('more.txt')})
    assert evaluation(url).hash != old


def test_a_grandchilds_version_moves_every_hash_above_it(tmp_path, monkeypatch):
    url = str(tmp_path)
    old = report(url).hash
    monkeypatch.setattr(Model, 'VERSION', '2')
    assert report(url).hash != old


def test_a_childs_tag_and_ops_are_not_its_identity(tmp_path):
    url = str(tmp_path)
    assert evaluation(url, tag='tagged', n_workers=4).hash == evaluation(url).hash


def test_a_child_renders_in_the_signature_as_its_type(tmp_path):
    e = evaluation(str(tmp_path))
    model = e.var.model
    assert e.signature()['spec']['model'] == {'spec': {'n': 1}, 'version': '1',
                                              'topics': model._topics_signature_()}
    assert e.signature()['spec']['k'] == 1


def test_the_signature_reads_back_as_plain_dicts(tmp_path):
    e = report(str(tmp_path))
    text = e.signaturestr()
    assert ast.literal_eval(text[len('(spec='):-1]) == e.signature()['spec']


def test_a_dotted_pin_follows_into_a_childs_fields(tmp_path):
    e = evaluation(str(tmp_path))
    assert e._spec_entry_(e._typed_specdict_(), 'model.n') == 1
    assert e._spec_entry_(e._typed_specdict_(), 'model.version') is ABSENT


def test_a_build_from_before_is_adopted_tree_and_all(tmp_path, before):
    url = str(tmp_path)
    with before:
        old = report(url).build_tree()
    new = report(url)
    assert new.hash != old.hash
    assert new.find_specialization() is None, "old identities are not searched by default"
    row = new.find_specialization(old_identities=True)
    assert row is not None and row.hash == old.hash and row.specialization.legacy_children
    new.try_specialize_tree(old_identities=True)
    assert all(b.valid() for _, b in new.walk_tree())


def test_a_build_from_before_over_a_child_bumped_since_is_not_adopted(tmp_path, before, monkeypatch):
    """The child's VERSION 2 has no record by the time of the build: the build read VERSION 1, and is stale."""
    url = str(tmp_path)
    with before:
        evaluation(url).build_tree()
    monkeypatch.setattr(Model, 'VERSION', '2')
    new = evaluation(url)
    assert new.find_specialization(old_identities=True) is None
    new.try_specialize_tree(old_identities=True)
    assert not new.valid()


def test_a_build_from_before_over_a_child_whose_old_builds_hold_is_adopted(tmp_path, before, monkeypatch):
    """The child declares its VERSION 1 builds hold for VERSION 2: so does what was built on them."""
    url = str(tmp_path)
    with before:
        old = evaluation(url).build_tree()
    monkeypatch.setattr(Model, 'VERSION', '2')
    monkeypatch.setattr(Model, 'SPECIALIZATIONS', [Datablock.Specialization(
        spec={}, topics=SAME, version='1', note="VERSION 2 computes what VERSION 1 did")])
    new = evaluation(url)
    row = new.find_specialization(old_identities=True)
    assert row is not None and row.hash == old.hash
    new.try_specialize_tree(old_identities=True)
    assert new.valid() and new.var.model.valid()


def test_a_build_from_before_whose_child_was_built_only_later_is_not_adopted(tmp_path, before, monkeypatch):
    """A child recorded only after the build is not the one it read."""
    url = str(tmp_path)
    with before:
        e = evaluation(url)
        e.var.model.build()
        e.build()
    monkeypatch.setattr(Model, 'VERSION', '2')
    new = evaluation(url)
    new.var.model.build()                  # VERSION 2 built now, after the evaluation was
    assert new.find_specialization(old_identities=True) is None


def test_a_build_after_the_change_is_found_by_its_own_hash(tmp_path):
    url = str(tmp_path)
    evaluation(url).build_tree()
    assert evaluation(url).valid()


def test_a_recorded_signature_reads_back_and_a_diff_shows_what_moved_under_a_container(tmp_path, monkeypatch):
    """What hyp shows: an entry's signature, parsed from the journal, and a diff of two entries, leaf by leaf."""
    from dbx.journals import BuildJournal
    url = str(tmp_path)
    one = evaluation(url).build_tree()
    assert BuildJournal.read('Eval', datalake=url, index=None).get(0, dropna=True).pretty.signature() == one.signature()
    monkeypatch.setattr(Model, 'VERSION', '2')
    two = evaluation(url).build_tree()
    d = BuildJournal.diff([one.hash, two.hash], anchor='Eval', datalake=url)
    assert d.loc['spec.model.version'].tolist() == ['1', '2']


class Renamed(Eval):
    """Eval, its builds once filed under the anchor 'OldEval'."""
    SPECIALIZATIONS = [Datablock.Specialization(spec={}, topics=SAME, anchor='OldEval')]


def test_an_adoption_from_before_is_dated_by_the_build_it_adopted(tmp_path, before, monkeypatch):
    """Built over VERSION 1, then -- the child bumped and built since -- adopted under another identity, the hole
    as it was: dated by the adoption, the child would look the one it read; dated by the build, it is not."""
    url = str(tmp_path)
    model = lambda: Model(datalake=url, anchor='Model', spec={'n': 1})
    with before:
        Eval(datalake=url, anchor='OldEval', spec={'model': model()}).build_tree()
        monkeypatch.setattr(Model, 'VERSION', '2')
        model().build()
        adopted = Renamed(datalake=url, anchor='Eval', spec={'model': model()})
        adopted.build_tree()
        assert adopted.redirected(), "before, the stale build was adopted"
    new = Renamed(datalake=url, anchor='Eval', spec={'model': model()})
    assert new.find_specialization(old_identities=True) is None


def test_build_tree_adopts_from_old_identities_only_when_asked(tmp_path, before):
    url = str(tmp_path)
    with before:
        report(url).build_tree()
    assert not report(url).build_tree(exclude_self=True).valid(), "by default, not searched: the report is unbuilt"
    new = report(url).build_tree(old_identities=True)
    assert new.valid() and new.redirected(), "adopted, not built"
    assert report(url).valid(), "recorded: later constructions read it, with no search"


def _v2_over_v1(url, monkeypatch):
    """Model built at VERSION 1, then bumped to 2 with a specialization saying VERSION 1's builds hold: the model,
    and when its VERSION 1 build was recorded."""
    model = Model(datalake=url, anchor='Model', spec={'n': 1}).build()
    built = model._recordings_of_(None)['when'].iloc[-1]
    monkeypatch.setattr(Model, 'VERSION', '2')
    monkeypatch.setattr(Model, 'SPECIALIZATIONS', [Datablock.Specialization(
        spec={}, topics=SAME, version='1', note="VERSION 2 computes what VERSION 1 did")])
    return Model(datalake=url, anchor='Model', spec={'n': 1}), built


def test_a_child_is_recorded_by_a_time_under_a_past_it_declares(tmp_path, monkeypatch):
    """Its VERSION 1 build was there by then, and VERSION 2 says it holds: what read it then read this one."""
    model, built = _v2_over_v1(str(tmp_path), monkeypatch)
    assert model._recordings_of_(None).empty, "nothing recorded under VERSION 2"
    assert model._recorded_by_(None, built)


def test_an_adoption_recorded_later_dates_by_when_what_it_adopted_was_computed(tmp_path, monkeypatch):
    """Adopted after the build that read it -- a rename's adoption, the day after -- the data was there by then."""
    model, built = _v2_over_v1(str(tmp_path), monkeypatch)
    model.UNSAFE_specialize(OVERRIDE=True)
    assert model._recordings_of_(None)['when'].iloc[0] > built
    assert model._records_by_(None, built) == [built]


class Viewed(Eval):
    """An evaluation with a second topic, which a cluster run may leave out."""
    TOPICS = {'out': DATAFILE('out.txt'), 'viz': DATAFILE('viz.txt')}

    def __build__(self):
        for topic in self.ownedtopics():
            with open(self.path(topic, ensure_dirpath=True), 'w') as f:
                f.write(f"{topic} built at {self.datalake}")


def test_a_partial_copy_from_before_is_adopted_for_what_it_copied_and_the_rest_built(tmp_path, before):
    """Copied in without its viz -- `UNSAFE_copy_from:PARTIAL` -- under its old identity: no specialization names
    the copied topics alone, and none need to: the old identity is this datablock's own code, so it adopts what was
    copied and builds the rest here, as the copy would have had it."""
    there, here = str(tmp_path / 'there'), str(tmp_path / 'here')
    viewed = lambda url: Viewed(datalake=url, anchor='Viewed', spec={'model': Model(datalake=url, anchor='Model',
                                                                                     spec={'n': 1})})
    with before:
        built = viewed(there).build_tree()
        os.remove(built.path('viz'))
        copy = viewed(here)
        copy.var.model.UNSAFE_copy_from(built.var.model.anchorkeypath, OVERRIDE=True)
        copy.UNSAFE_copy_from(built.anchorkeypath, OVERRIDE=True, validate=False)
        assert not copy.valid()
    new = viewed(here)
    assert new.hash != copy.hash
    row = new.find_specialization(old_identities=True)
    assert row is not None and row.hash == copy.hash and row['topics'] == ['out'] and row['builds'] == ['viz']
    new.build_tree(old_identities=True)
    assert new.valid() and new.path('out') == copy.path('out')
    with open(new.path('viz')) as f:
        assert f.read() == f"viz built at {here}", "the topic it did not copy is built here"
