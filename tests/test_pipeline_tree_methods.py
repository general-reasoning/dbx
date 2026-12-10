"""A Pipeline's tree calls are its entrypoint's: delegated, not inherited from Datablock."""
import pytest

import dbx.pipelines as pipelines
from dbx.pipelines import Pipeline
from test_pipelines import Flat, Leaf, Root


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


def test_a_pipelines_walk_is_its_entrypoints(tmp_path):
    """The whole tree, bottom up -- not the pipeline alone, which holds no Datablock in its VAR."""
    p = Flat(datalake=str(tmp_path), spec=dict(n=1, m=2), journal=False)
    walk = [(path, dblk.anchorkey) for path, dblk in p.walk_tree()]
    assert [path for path, _ in walk] == [('leaf',), ()]
    assert walk[-1][1] == p.entry.anchorkey
    assert [key for _, key in walk] == [dblk.anchorkey for _, dblk in p.entry.walk_tree()]


def test_a_pipelines_tree_is_built_and_specialized_through_its_entrypoint(tmp_path):
    p = Flat(datalake=str(tmp_path), spec=dict(n=1, m=2), journal=False)
    assert p.try_specialize_tree() == p.entry.try_specialize_tree(), "every datablock of the tree, not the pipeline"
    assert set(p.try_specialize_tree()) == {dblk.anchorkey for _, dblk in p.entry.walk_tree('TREE_SKIP_VALIDATION')}
    p.build_tree()
    assert p.entry.valid_tree() == p.valid_tree()
    assert p.entry.valid() and all(dblk.valid() for _, dblk in p.entry.walk_tree())


def test_an_undelegated_tree_call_is_refused_on_import(monkeypatch):
    """A new Datablock tree call that Pipeline does not delegate is an error, not a silent no-op."""
    monkeypatch.delattr(Pipeline, 'walk_tree')
    with pytest.raises(TypeError, match='does not delegate walk_tree'):
        pipelines._refuse_undelegated_tree_methods_()
