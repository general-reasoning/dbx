"""
Serialization roundtrip tests for Datablock and Datastack.

Verifies that Datablock and Datastack instances survive:
    1. copy.deepcopy()
    2. pickle.dumps() / pickle.loads()  (full ser/des)
    3. manual __getstate__() → __setstate__() roundtrip

Each path must preserve:
    - Identity: hash, tag, anchor, url, var, keyby
    - Functionality: valid(), build(), executor_cls (Datastack)
"""
import copy
import math
import os
import pickle
import tempfile
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock, Datastack


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


@pytest.fixture
def url(tmp_path):
    return str(tmp_path)


# ---------------------------------------------------------------------------
# Sample subclasses
# ---------------------------------------------------------------------------

class SimpleDatablock(Datablock):
    """Minimal single-topic Datablock for serialization tests."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'test'"

    def __build__(self):
        path = self.path('output', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"built:{self.var.label}")

    def __read__(self, topic):
        with open(self.path('output'), 'r') as f:
            return f.read()


class TaggedDatablock(Datablock):
    """Datablock with an explicit tag."""
    TOPICS = {'tagged': 'tagged.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        value: int = 42

    def __build__(self):
        path = self.path('tagged', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"v={self.var.value}")

    def __read__(self, topic):
        with open(self.path('tagged'), 'r') as f:
            return f.read()


class MultiTopicDatablock(Datablock):
    """Multi-topic Datablock."""
    TOPICS = {'alpha': 'alpha.txt', 'beta': 'beta.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        n: int = 5

    def __build__(self):
        for topic in self.TOPICS:
            self.dirpath(topic, ensure=True)
            with open(self.path(topic), 'w') as f:
                f.write(f"{topic}:{self.var.n}")


class StackDatablock(Datablock):
    """Trivial datablock for Datastack tests."""
    TOPICS = {'datablock': 'datablock.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        idx: int = 0

    def __build__(self):
        path = self.path('datablock', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"datablock:{self.var.idx}")

    def __read__(self, topic):
        with open(self.path('datablock'), 'r') as f:
            return f.read()


class SimpleStack(Datastack):
    """Concrete Datastack for serialization tests."""
    DATABLOCK = StackDatablock
    TOPICS = {'stack_meta': 'stack_meta.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        total_items: int = 6
        datablock_size: int = 2

    @property
    def n_datablocks(self):
        return math.ceil(self.var.total_items / self.var.datablock_size)

    def __datablock__(self, idx):
        return StackDatablock(datalake=self.datalake, spec=dict(idx=idx))

    def datablocks(self):
        return [self.__datablock__(i) for i in range(self.n_datablocks)]

    def __read__(self, topic):
        return f"stack:{self.n_datablocks}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _assert_identity_preserved(original, restored):
    """Assert that identity-defining attributes survived the roundtrip."""
    assert restored.hash == original.hash, "hash mismatch"
    assert restored.datalake == original.datalake, "datalake mismatch"
    assert restored.anchor == original.anchor, "anchor mismatch"
    assert restored.keyby == original.keyby, "keyby mismatch"
    assert restored.fqcn == original.fqcn, "fqcn mismatch"
    assert restored.spec == original.spec, "spec mismatch"
    # var fields
    for field in vars(original.var):
        assert getattr(restored.var, field) == getattr(original.var, field), \
            f"var.{field} mismatch"


def _roundtrip_deepcopy(obj):
    return copy.deepcopy(obj)


def _roundtrip_pickle(obj):
    return pickle.loads(pickle.dumps(obj))


def _roundtrip_state(obj):
    """Manual __getstate__ → new instance via __setstate__."""
    state = obj.__getstate__()
    restored = obj.__class__.__new__(obj.__class__)
    restored.__setstate__(state)
    return restored


ROUNDTRIPS = [
    pytest.param(_roundtrip_deepcopy, id="deepcopy"),
    pytest.param(_roundtrip_pickle, id="pickle"),
    pytest.param(_roundtrip_state, id="getstate-setstate"),
]


# ===========================================================================
# Datablock serialization tests
# ===========================================================================

class TestDatablockSerialization:
    """Datablock identity and functionality survive all roundtrip paths."""

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_identity_preserved(self, url, roundtrip):
        dblk = SimpleDatablock(datalake=url, spec=dict(label="'hello'"))
        restored = roundtrip(dblk)
        _assert_identity_preserved(dblk, restored)

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_tag_preserved(self, url, roundtrip):
        dblk = TaggedDatablock(datalake=url, tag="my-tag", spec=dict(value=99))
        restored = roundtrip(dblk)
        _assert_identity_preserved(dblk, restored)
        assert restored._tag_ == "my-tag"
        assert restored.tag == "my-tag"

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_custom_anchor_preserved(self, url, roundtrip):
        dblk = SimpleDatablock(datalake=url, anchor="custom/anchor")
        restored = roundtrip(dblk)
        assert restored.anchor == "custom/anchor"
        _assert_identity_preserved(dblk, restored)

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_multi_topic_identity(self, url, roundtrip):
        dblk = MultiTopicDatablock(datalake=url, spec=dict(n=10))
        restored = roundtrip(dblk)
        _assert_identity_preserved(dblk, restored)
        assert restored.TOPICS == dblk.TOPICS

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_valid_false_before_build(self, url, roundtrip):
        """A fresh datablock is invalid; the clone should also be invalid."""
        dblk = SimpleDatablock(datalake=url)
        restored = roundtrip(dblk)
        assert dblk.valid() is False
        assert restored.valid() is False

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_build_after_roundtrip(self, url, roundtrip):
        """A cloned datablock can be built independently."""
        dblk = SimpleDatablock(datalake=url, spec=dict(label="'rt'"))
        restored = roundtrip(dblk)
        restored.build()
        assert restored.valid() is True
        assert restored.read('output') == "built:'rt'"

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_keyby_variants(self, url, roundtrip):
        """All keyby modes survive the roundtrip."""
        for keyby in ('hash', 'tag', 'taghash', 'tag_hash', 'version_hash', 'tag_version_hash', 'tag_version_shorthash'):
            kwargs = dict(keyby=keyby)
            if keyby == 'tag':
                kwargs['tag'] = 'test-tag'
            dblk = SimpleDatablock(datalake=url, **kwargs)
            restored = roundtrip(dblk)
            assert restored.keyby == keyby
            assert restored.key == dblk.key


class TestDatablockSetPreservation:
    """Datablock.set() uses deepcopy internally — verify it works."""

    def test_set_preserves_identity(self, url):
        dblk = SimpleDatablock(datalake=url, tag="v1", spec=dict(label="'orig'"))
        clone = dblk.set(tag="v2")
        assert clone.tag == "v2"
        assert clone.hash == dblk.hash  # spec unchanged, hash same
        assert clone.var.label == "'orig'"

    def test_set_refuses_a_new_spec(self, url):
        """A new spec is a new datablock, so set() sends you to construct it."""
        dblk = SimpleDatablock(datalake=url, spec=dict(label="'a'"))
        with pytest.raises(ValueError, match='spec'):
            dblk.set(spec=dict(label="'b'"))
        with pytest.raises(ValueError, match='spec'):
            dblk.replace(spec=dict(label="'b'"))

    def test_respecifying_through_dfn_keeps_everything_else(self, url):
        dblk = SimpleDatablock(datalake=url, tag="v1", spec=dict(label="'a'"))
        other = type(dblk)(**{**dblk.dfn, 'spec': dict(label="'b'")})
        assert other.var.label == "'b'"
        assert other.hash != dblk.hash
        assert other.tag == "v1"


# ===========================================================================
# Datastack serialization tests
# ===========================================================================

class TestDatastackSerialization:
    """Datastack identity, executor_cls, and build survive all roundtrip paths."""

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_identity_preserved(self, url, roundtrip):
        stack = SimpleStack(datalake=url, spec=dict(total_items=6, datablock_size=2))
        restored = roundtrip(stack)
        _assert_identity_preserved(stack, restored)

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_executor_cls_default(self, url, roundtrip):
        """Default (inline) executor_cls survives roundtrip."""
        from dbx.databits import InlineCallableExecutor
        stack = SimpleStack(datalake=url)
        restored = roundtrip(stack)
        assert restored.executor_cls is InlineCallableExecutor

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_executor_cls_multithreading(self, url, roundtrip):
        """Multithreading executor_cls survives roundtrip."""
        from dbx.databits import MultithreadingCallableExecutor
        stack = SimpleStack(datalake=url, parallelization='multithreading', n_workers=4)
        restored = roundtrip(stack)
        assert restored.executor_cls is MultithreadingCallableExecutor
        assert restored.n_workers == 4

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_executor_cls_multiprocessing(self, url, roundtrip):
        """Multiprocessing executor_cls survives roundtrip."""
        from dbx.databits import MultiprocessingCallableExecutor
        stack = SimpleStack(datalake=url, parallelization='multiprocessing', n_workers=2)
        restored = roundtrip(stack)
        assert restored.executor_cls is MultiprocessingCallableExecutor

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_n_datablocks_preserved(self, url, roundtrip):
        stack = SimpleStack(datalake=url, spec=dict(total_items=10, datablock_size=3))
        restored = roundtrip(stack)
        assert restored.n_datablocks == stack.n_datablocks

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_build_after_roundtrip(self, url, roundtrip):
        """A roundtripped Datastack can still build all its datablocks."""
        stack = SimpleStack(datalake=url, spec=dict(total_items=4, datablock_size=2))
        restored = roundtrip(stack)
        restored.build()
        dblks = restored.datablocks()
        for blk in dblks:
            assert blk.valid(), f"Datablock {blk.var.idx} invalid after build"

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_tag_on_stack(self, url, roundtrip):
        stack = SimpleStack(datalake=url, tag="stack-v1")
        restored = roundtrip(stack)
        assert restored.tag == "stack-v1"
        _assert_identity_preserved(stack, restored)


class TestDatastackSetPreservation:
    """Datastack.set() (which deepcopies internally) must preserve executor_cls."""

    def test_set_tag_preserves_executor(self, url):
        """This is the exact bug that motivated the executor_cls property fix."""
        from dbx.databits import MultithreadingCallableExecutor
        stack = SimpleStack(
            datalake=url,
            parallelization='multithreading',
            n_workers=4,
            tag="v1",
        )
        clone = stack.set(tag="v2")
        assert clone.tag == "v2"
        assert clone.executor_cls is MultithreadingCallableExecutor
        assert clone.n_workers == 4

    def test_respec_through_dfn_preserves_executor(self, url):
        from dbx.databits import MultiprocessingCallableExecutor
        stack = SimpleStack(
            datalake=url,
            parallelization='multiprocessing',
            n_workers=2,
            spec=dict(total_items=6, datablock_size=2),
        )
        clone = type(stack)(**{**stack.dfn,
                               'spec': dict(total_items=10, datablock_size=5)})
        assert clone.executor_cls is MultiprocessingCallableExecutor
        assert clone.var.total_items == 10
        assert clone.n_datablocks == 2

    def test_set_then_build(self, url):
        """set() clone can build successfully."""
        stack = SimpleStack(
            datalake=url,
            parallelization='multithreading',
            n_workers=2,
            spec=dict(total_items=4, datablock_size=2),
        )
        clone = stack.set(tag="built-clone")
        clone.build()
        for blk in clone.datablocks():
            assert blk.valid()


# ===========================================================================
# Nested Datablock inside spec — the real-world trigger
# ===========================================================================

class OuterDatablock(Datablock):
    """A Datablock whose spec contains another Datablock (the deepcopy trigger)."""
    TOPICS = {'outer': 'outer.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        name: str = "'outer'"

    def __build__(self):
        path = self.path('outer', ensure_dirpath=True)
        with open(path, 'w') as f:
            f.write(f"outer:{self.var.name}")

    def __read__(self, topic):
        with open(self.path('outer'), 'r') as f:
            return f.read()


class TestNestedDatablockInSpec:
    """When a Datablock's spec/kwargs contains another Datablock,
    deepcopy must not crash on the inner datablock."""

    @pytest.mark.parametrize("roundtrip", ROUNDTRIPS)
    def test_deepcopy_datablock_with_datablock_attr(self, url, roundtrip):
        inner = SimpleDatablock(datalake=url, spec=dict(label="'inner'"))
        outer = OuterDatablock(datalake=url, inner_datablock=inner)
        restored = roundtrip(outer)
        _assert_identity_preserved(outer, restored)
        # The inner datablock attribute should also survive
        assert hasattr(restored, 'inner_datablock')

    def test_set_with_nested_datablock(self, url):
        """set() on a datablock that holds another datablock in kwargs."""
        inner = SimpleDatablock(datalake=url, spec=dict(label="'inner'"))
        outer = OuterDatablock(datalake=url, inner_datablock=inner)
        clone = outer.set(tag="cloned")
        assert clone.tag == "cloned"
        assert hasattr(clone, 'inner_datablock')


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
