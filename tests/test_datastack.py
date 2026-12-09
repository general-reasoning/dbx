"""
Tests for Datastack — the abstract datablock-orchestrating Datablock.

Coverage
--------
1. Subclass must implement datablocks().
2. Default __build__ invokes the correct builder on the datablocks.
3. All four parallelization strategies are accepted.
4. Invalid parallelization string is rejected.
5. Inline build actually builds every datablock.
6. Multithreading build actually builds every datablock.
7. n_workers is forwarded to the builder.
8. Datastack itself is a proper Datablock (has hash, root, etc.).
"""
import os
import math
import tempfile
import unittest
from dataclasses import dataclass

from dbx.datablocks import Datablock, Datastack


# ---------------------------------------------------------------------------
# Minimal concrete datablock
# ---------------------------------------------------------------------------
class CounterDatablock(Datablock):
    """Trivial datablock that records that it was built."""

    @dataclass
    class VAR(Datablock.VAR):
        idx: int = None

    TOPICS = {'datablock': 'datablock.txt'}

    def __build__(self, *args, **kwargs):
        # Write a small marker file so we can verify the build happened
        path = self.path('datablock', ensure_dirpath=True)
        fs, _ = __import__('fsspec').url_to_fs(path)
        with fs.open(path, "w") as f:
            f.write(f"built:{self.var.idx}")
        return self

    def __read__(self, topic):
        path = self.path('datablock')
        fs, _ = __import__('fsspec').url_to_fs(path)
        with fs.open(path, "r") as f:
            return f.read()


# ---------------------------------------------------------------------------
# Concrete Datastack for testing
# ---------------------------------------------------------------------------
class SimpleStack(Datastack):
    """A stack that produces N datablocks based on total_items / datablock_size."""
    DATABLOCK = CounterDatablock

    @dataclass
    class VAR(Datablock.VAR):
        total_items: int = 10
        datablock_size: int = 3

    TOPICS = {'stack_meta': 'stack_meta.txt'}

    @property
    def n_datablocks(self):
        return math.ceil(self.var.total_items / self.var.datablock_size)

    def __datablock__(self, idx):
        return CounterDatablock(
            datalake=self.datalake,
            spec=dict(idx=idx),
        )

    def datablocks(self):
        return [self.__datablock__(i) for i in range(self.n_datablocks)]

    def __read__(self, topic):
        return f"stack with {len(self.datablocks())} datablocks"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestDatastackAbstract(unittest.TestCase):
    """Verify the abstract contract."""

    def test_datablocks_not_implemented(self):
        """Direct Datastack subclass without datablocks() should raise."""
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')
        class BadStack(Datastack):
            DATABLOCK = Datablock
            TOPICS = {'bad': 'bad.txt'}

        with tempfile.TemporaryDirectory() as tmp:
            stack = BadStack(datalake=tmp)
            with self.assertRaises(NotImplementedError):
                stack.datablocks()

    def test_invalid_parallelization_rejected(self):
        """Unknown parallelization string raises ValueError."""
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                SimpleStack(datalake=tmp, parallelization='quantum')


class TestDatastackIsDatablock(unittest.TestCase):
    """Verify Datastack instances are valid Datablocks."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DATALAKE', self.tmpdir)
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_isinstance(self):
        stack = SimpleStack(datalake=self.tmpdir)
        self.assertIsInstance(stack, Datablock)

    def test_has_hash(self):
        stack = SimpleStack(datalake=self.tmpdir, spec=dict(total_items=10, datablock_size=3))
        self.assertIsNotNone(stack.hash)

    def test_has_var(self):
        stack = SimpleStack(datalake=self.tmpdir, spec=dict(total_items=6, datablock_size=2))
        self.assertEqual(stack.var.total_items, 6)
        self.assertEqual(stack.var.datablock_size, 2)


class TestDatastackDatablocks(unittest.TestCase):
    """Verify datablocks() returns the correct child Datablocks."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_datablock_count(self):
        stack = SimpleStack(datalake=self.tmpdir, spec=dict(total_items=10, datablock_size=3))
        dblks = stack.datablocks()
        self.assertEqual(len(dblks), 4)  # ceil(10/3) = 4

    def test_datablock_count_exact(self):
        stack = SimpleStack(datalake=self.tmpdir, spec=dict(total_items=9, datablock_size=3))
        dblks = stack.datablocks()
        self.assertEqual(len(dblks), 3)  # 9/3 = 3

    def test_datablocks_are_datablocks(self):
        stack = SimpleStack(datalake=self.tmpdir, spec=dict(total_items=4, datablock_size=2))
        for blk in stack.datablocks():
            self.assertIsInstance(blk, Datablock)
            self.assertIsInstance(blk, CounterDatablock)

    def test_datablock_configs(self):
        stack = SimpleStack(datalake=self.tmpdir, spec=dict(total_items=6, datablock_size=3))
        dblks = stack.datablocks()
        indices = [s.var.idx for s in dblks]
        self.assertEqual(indices, [0, 1])


class TestDatastackBuild(unittest.TestCase):
    """Verify __build__ orchestrates datablock building correctly."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DATALAKE', self.tmpdir)
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_inline_build(self):
        """Default (inline) build should build all datablocks."""
        stack = SimpleStack(
            datalake=self.tmpdir,
            spec=dict(total_items=6, datablock_size=2),
        )
        stack.build()
        # All 3 datablocks should have been built
        dblks = stack.datablocks()
        for blk in dblks:
            self.assertTrue(blk.valid(), f"Datablock {blk.var.idx} was not built")
            content = blk.read('datablock')
            self.assertEqual(content, f"built:{blk.var.idx}")

    def test_multithreading_build(self):
        """Multithreading build should build all datablocks."""
        stack = SimpleStack(
            datalake=self.tmpdir,
            spec=dict(total_items=6, datablock_size=2),
            parallelization='multithreading',
            n_workers=2,
        )
        stack.build()
        dblks = stack.datablocks()
        for blk in dblks:
            self.assertTrue(blk.valid(), f"Datablock {blk.var.idx} was not built")
            content = blk.read('datablock')
            self.assertEqual(content, f"built:{blk.var.idx}")

    def test_multiprocessing_build(self):
        """Multiprocessing build should build all datablocks (no cross-process state)."""
        stack = SimpleStack(
            datalake=self.tmpdir,
            spec=dict(total_items=4, datablock_size=2),
            parallelization='multiprocessing',
            n_workers=2,
        )
        stack.build()
        dblks = stack.datablocks()
        for blk in dblks:
            self.assertTrue(blk.valid(), f"Datablock {blk.var.idx} was not built")


    def test_build_returns_self(self):
        """build() should return the stack itself."""
        stack = SimpleStack(
            datalake=self.tmpdir,
            spec=dict(total_items=3, datablock_size=3),
        )
        result = stack.build()
        self.assertIs(result, stack)


class TestDatastackParallelization(unittest.TestCase):
    """Verify parallelization parameter handling."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_default_is_inline(self):
        stack = SimpleStack(datalake=self.tmpdir)
        from dbx.databits import InlineCallableExecutor
        self.assertIs(stack.executor_cls, InlineCallableExecutor)

    def test_explicit_inline(self):
        stack = SimpleStack(datalake=self.tmpdir, parallelization='inline')
        from dbx.databits import InlineCallableExecutor
        self.assertIs(stack.executor_cls, InlineCallableExecutor)

    def test_multithreading(self):
        stack = SimpleStack(datalake=self.tmpdir, parallelization='multithreading')
        from dbx.databits import MultithreadingCallableExecutor
        self.assertIs(stack.executor_cls, MultithreadingCallableExecutor)

    def test_multiprocessing(self):
        stack = SimpleStack(datalake=self.tmpdir, parallelization='multiprocessing')
        from dbx.databits import MultiprocessingCallableExecutor
        self.assertIs(stack.executor_cls, MultiprocessingCallableExecutor)

    def test_ray(self):
        stack = SimpleStack(datalake=self.tmpdir, parallelization='ray')
        from dbx.databits import RayCallableExecutor
        self.assertIs(stack.executor_cls, RayCallableExecutor)

    def test_case_insensitive(self):
        stack = SimpleStack(datalake=self.tmpdir, parallelization='Multithreading')
        from dbx.databits import MultithreadingCallableExecutor
        self.assertIs(stack.executor_cls, MultithreadingCallableExecutor)

    def test_n_workers_stored(self):
        stack = SimpleStack(datalake=self.tmpdir, n_workers=8)
        self.assertEqual(stack.n_workers, 8)


class TestDatastackClearDatablocks(unittest.TestCase):
    """Verify UNSAFE_clear_datablocks() removes datablock data correctly."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DATALAKE', self.tmpdir)
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def _build_stack(self, **kwargs):
        stack = SimpleStack(
            datalake=self.tmpdir,
            spec=dict(total_items=6, datablock_size=2),
            **kwargs,
        )
        stack.build()
        return stack

    def test_inline_clear(self):
        """UNSAFE_clear_datablocks with inline parallelization removes datablock files."""
        stack = self._build_stack()
        # All datablocks valid after build
        for blk in stack.datablocks():
            self.assertTrue(blk.valid())
        # Clear
        stack.UNSAFE_clear_datablocks(OVERRIDE=True)
        # All datablocks invalid after clear
        for blk in stack.datablocks():
            self.assertFalse(blk.valid())

    def test_multithreading_clear(self):
        """UNSAFE_clear_datablocks with multithreading removes datablock files."""
        stack = self._build_stack(parallelization='multithreading', n_workers=2)
        for blk in stack.datablocks():
            self.assertTrue(blk.valid())
        stack.UNSAFE_clear_datablocks(OVERRIDE=True)
        for blk in stack.datablocks():
            self.assertFalse(blk.valid())

    def test_rebuild_after_clear(self):
        """Datablocks can be rebuilt after clearing."""
        stack = self._build_stack()
        stack.UNSAFE_clear_datablocks(OVERRIDE=True)
        for blk in stack.datablocks():
            self.assertFalse(blk.valid())
        # Rebuild
        for blk in stack.datablocks():
            blk.build()
        for blk in stack.datablocks():
            self.assertTrue(blk.valid())
            content = blk.read('datablock')
            self.assertEqual(content, f"built:{blk.var.idx}")

    def test_clear_single_datablock(self):
        """UNSAFE_clear_datablock clears only the specified datablock."""
        stack = self._build_stack()
        for i in range(stack.n_datablocks):
            self.assertTrue(stack.valid_datablock(i))

        # Clear datablock 1
        stack.UNSAFE_clear_datablock(1, OVERRIDE=True)
        self.assertTrue(stack.valid_datablock(0))
        self.assertFalse(stack.valid_datablock(1))
        self.assertTrue(stack.valid_datablock(2))

    def test_datatable_clear_tablet_removes_sentinel(self):
        """UNSAFE_clear_tablet/block on Datatable removes .path file so valid_tablet/datablock returns False."""
        from dbx.datatables import Datatable, Datatablet, SLICETOPIC

        class MinimalTablet(Datatablet):
            VERSION = 1
            TOPICS = {'data': SLICETOPIC}
            COLUMNS = {'data': {'x': 'int'}}
            @dataclass
            class VAR(Datatablet.VAR):
                index: int = 0
            def __build__(self):
                with self.slice_writers(self.COLUMNS) as writers:
                    writers['data'].write({'x': 1})

        class MinimalTable(Datatable):
            VERSION = 1
            TABLET = MinimalTablet
            @property
            def n_tablets(self):
                return 2
            def __tablet__(self, idx, **kw):
                return super().__tablet__(idx, index=idx, **kw)

        tbl = MinimalTable(datalake=os.path.join(self.tmpdir, 'tbl')).build()
        self.assertTrue(tbl.valid_tablet(0))
        self.assertTrue(tbl.valid_datablock(0))
        self.assertTrue(os.path.exists(tbl._roll_path_()))

        tbl.UNSAFE_clear_tablet(0, OVERRIDE=True)
        self.assertFalse(os.path.exists(tbl._roll_path_()))
        self.assertFalse(tbl.valid_tablet(0))
        self.assertFalse(tbl.valid_datablock(0))
        self.assertTrue(tbl.valid_tablet(1))

    def test_a_failing_validate_datablock_forgets_the_roll(self):
        """validate_datablock failing forgets the roll, which vouched for every datablock."""
        from dbx.datatables import Datatable, Datatablet, SLICETOPIC

        class ValidatableTablet(Datatablet):
            VERSION = 1
            TOPICS = {'data': SLICETOPIC}
            COLUMNS = {'data': {'x': 'int'}}
            @dataclass
            class VAR(Datatablet.VAR):
                index: int = 0
            def __build__(self):
                with self.slice_writers(self.COLUMNS) as writers:
                    writers['data'].write({'x': 1})
            def validate(self, **kwargs):
                return self.valid()

        class ValidatableTable(Datatable):
            VERSION = 1
            TABLET = ValidatableTablet
            @property
            def n_tablets(self):
                return 2
            def __tablet__(self, idx, **kw):
                return super().__tablet__(idx, index=idx, **kw)

        tbl = ValidatableTable(datalake=os.path.join(self.tmpdir, 'val_tbl')).build()
        self.assertTrue(os.path.exists(tbl._roll_path_()))

        # Tablet 0's data removed behind the stack's back: the roll still
        # vouches under 'cross_check' -- what it cannot see -- and 'valid' asks.
        tbl.tablet(0).UNSAFE_clear(OVERRIDE=True)
        self.assertTrue(tbl.valid_tablet(0))
        self.assertFalse(tbl.valid_tablet(0, validation='valid'))
        # validate_datablock fails, and forgets the roll.
        self.assertFalse(tbl.validate_datablock(0))
        self.assertFalse(os.path.exists(tbl._roll_path_()))
        self.assertFalse(ValidatableTable(datalake=os.path.join(self.tmpdir, 'val_tbl')).valid_tablet(0))

        tbl.tablet(0).build()
        self.assertTrue(tbl.validate_datablock(0))

    def test_returns_self(self):
        """UNSAFE_clear_datablocks should return the stack itself."""
        stack = self._build_stack()
        result = stack.UNSAFE_clear_datablocks(OVERRIDE=True)
        self.assertIs(result, stack)


class TestCallableExecutorFactory(unittest.TestCase):
    """Verify the callable_executor() factory from databits."""

    def test_default_is_inline(self):
        from dbx.databits import callable_executor, InlineCallableExecutor
        executor = callable_executor(n_workers=1)
        self.assertIsInstance(executor, InlineCallableExecutor)

    def test_explicit_inline(self):
        from dbx.databits import callable_executor, InlineCallableExecutor
        executor = callable_executor('inline', n_workers=1)
        self.assertIsInstance(executor, InlineCallableExecutor)

    def test_multithreading(self):
        from dbx.databits import callable_executor, MultithreadingCallableExecutor
        executor = callable_executor('multithreading', n_workers=2)
        self.assertIsInstance(executor, MultithreadingCallableExecutor)

    def test_multiprocessing(self):
        from dbx.databits import callable_executor, MultiprocessingCallableExecutor
        executor = callable_executor('multiprocessing', n_workers=2)
        self.assertIsInstance(executor, MultiprocessingCallableExecutor)

    def test_unknown_raises(self):
        from dbx.databits import callable_executor
        with self.assertRaises(ValueError):
            callable_executor('quantum', n_workers=1)

    def test_case_insensitive(self):
        from dbx.databits import callable_executor, MultithreadingCallableExecutor
        executor = callable_executor('Multithreading', n_workers=1)
        self.assertIsInstance(executor, MultithreadingCallableExecutor)


class TestDatastackPreStack(unittest.TestCase):
    """Verify __split__() hook is called before datablocks are built."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DATALAKE', self.tmpdir)
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_pre_stack_called_during_build(self):
        """__split__() should be called when build() runs."""
        class TrackedStack(Datastack):
            DATABLOCK = CounterDatablock
            pre_stack_called = False

            @dataclass
            class VAR(Datablock.VAR):
                total_items: int = 3
                shard_size: int = 3

            TOPICS = {'tracked_meta': 'tracked_meta.txt'}

            @property
            def n_datablocks(self):
                return math.ceil(self.var.total_items / self.var.shard_size)

            def __datablock__(self, idx):
                return CounterDatablock(datalake=self.datalake, spec=dict(idx=idx))

            def datablocks(self):
                return [self.__datablock__(i) for i in range(self.n_datablocks)]

            def __split__(self):
                TrackedStack.pre_stack_called = True
                return super().__split__()

        TrackedStack.pre_stack_called = False
        stack = TrackedStack(datalake=self.tmpdir, spec=dict(total_items=3, shard_size=3))
        stack.build()
        self.assertTrue(TrackedStack.pre_stack_called)

    def test_pre_stack_called_before_datablocks(self):
        """__split__() should be called before any datablock is built."""
        call_order = []

        class OrderedDatablock(Datablock):
            @dataclass
            class VAR(Datablock.VAR):
                idx: int = None

            TOPICS = {'datablock': 'datablock.txt'}

            def __build__(self, *args, **kwargs):
                call_order.append(f"datablock:{self.var.idx}")
                path = self.path('datablock', ensure_dirpath=True)
                fs, _ = __import__('fsspec').url_to_fs(path)
                with fs.open(path, "w") as f:
                    f.write(f"built:{self.var.idx}")
                return self

            def __read__(self, topic):
                return "x"

        class OrderedStack(Datastack):
            DATABLOCK = OrderedDatablock
            @dataclass
            class VAR(Datablock.VAR):
                n: int = 2

            TOPICS = {'ordered_meta': 'ordered_meta.txt'}

            @property
            def n_datablocks(self):
                return self.var.n

            def __datablock__(self, idx):
                return OrderedDatablock(datalake=self.datalake, spec=dict(idx=idx))

            def datablocks(self):
                return [self.__datablock__(i) for i in range(self.n_datablocks)]

            def __split__(self, *args, **kwargs):
                call_order.append("pre_stack")
                return super().__split__(*args, **kwargs)

            def __stack__(self, results=None):
                call_order.append("stack")
                return self

        call_order.clear()
        stack = OrderedStack(datalake=self.tmpdir, spec=dict(n=2))
        stack.build()
        # pre_stack must come first, then datablocks, then stack
        self.assertEqual(call_order[0], "pre_stack")
        self.assertIn("datablock:0", call_order)
        self.assertIn("datablock:1", call_order)
        self.assertEqual(call_order[-1], "stack")
        pre_idx = call_order.index("pre_stack")
        stack_idx = call_order.index("stack")
        self.assertLess(pre_idx, stack_idx)

    def test_default_split_returns_callables(self):
        """Default __split__() should return (callables, kwargs) tuple."""
        stack = SimpleStack(datalake=self.tmpdir)
        callables, kwargs = stack.__split__()
        self.assertIsInstance(callables, list)
        self.assertIsInstance(kwargs, dict)


class TestValidateAndCustomCallable(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DATALAKE', self.tmpdir)
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_validate_default_calls_valid(self):
        dblk = CounterDatablock(datalake=self.tmpdir, spec=dict(idx=0))
        dblk.build()
        self.assertTrue(dblk.validate())

    def test_validate_override_used_by_copy_from(self):
        validated = []
        class CustomDatablock(CounterDatablock):
            def validate(self):
                validated.append(True)
                return self.valid()

        b1 = CustomDatablock(datalake=os.path.join(self.tmpdir, 'src'), spec=dict(idx=0)).build()
        b2 = CustomDatablock(datalake=os.path.join(self.tmpdir, 'dst'), spec=dict(idx=0))
        b2.UNSAFE_copy_from(b1.anchorkeypath, OVERRIDE=True, validate=True)
        self.assertTrue(validated)

    def test_custom_callable_clear_and_copy_datablocks(self):
        cleared_custom = []
        copied_custom = []

        from dbx.datastacks import UNSAFE_clear_datablock_callable, UNSAFE_copy_datablock_from_callable

        def custom_clear(dblk, topics, clear_dirpath, **kwargs):
            cleared_custom.append(dblk.var.idx)
            return UNSAFE_clear_datablock_callable(dblk, topics, clear_dirpath, **kwargs)

        def custom_copy(dblk, anchorkeypath, overwrite=False, topicpaths=None, validate=True, always_copy_whole_dirpath=False):
            copied_custom.append(dblk.var.idx)
            return UNSAFE_copy_datablock_from_callable(dblk, anchorkeypath, overwrite, topicpaths, validate, always_copy_whole_dirpath)

        src_stack = SimpleStack(datalake=os.path.join(self.tmpdir, 'src_stack'), spec=dict(total_items=4, datablock_size=2)).build()
        dst_stack = SimpleStack(datalake=os.path.join(self.tmpdir, 'dst_stack'), spec=dict(total_items=4, datablock_size=2))

        dst_stack.UNSAFE_copy_datablocks_from(lambda blk: src_stack.datablocks()[blk.var.idx].anchorkeypath, OVERRIDE=True, callable=custom_copy)
        self.assertEqual(len(copied_custom), 2)

        src_stack.UNSAFE_clear_datablocks(OVERRIDE=True, callable=custom_clear)
        self.assertEqual(len(cleared_custom), 2)


class TestValidAndRedirectedDatablocks(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        os.environ.setdefault('DBX_DATALAKE', self.tmpdir)
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_valid_datablocks(self):
        import pandas as pd
        stack = SimpleStack(
            datalake=os.path.join(self.tmpdir, 'valid_stack'),
            spec=dict(total_items=12, datablock_size=3),  # 4 datablocks: 0, 1, 2, 3
            parallelization='multithreading',
            n_workers=2,
        )
        self.assertIsInstance(stack.valid_datablocks(), pd.Series)
        self.assertEqual(stack.valid_datablocks().tolist(), [False, False, False, False])

        # Test overrides
        self.assertEqual(stack.valid_datablocks(parallelization='inline').tolist(), [False, False, False, False])
        self.assertEqual(stack.valid_datablocks(n_workers=1).tolist(), [False, False, False, False])

        # Build datablocks 0 and 2
        stack.datablock(0).build()
        stack.datablock(2).build()

        self.assertEqual(stack.valid_datablocks().tolist(), [True, False, True, False])
        self.assertEqual(stack.valid_datablocks(parallelization='inline').tolist(), [True, False, True, False])

        # Test false_only and true_only
        self.assertEqual(stack.valid_datablocks(false_only=True).index.tolist(), [1, 3])
        self.assertEqual(stack.valid_datablocks(true_only=True).index.tolist(), [0, 2])
        with self.assertRaises(ValueError):
            stack.valid_datablocks(false_only=True, true_only=True)

        self.assertTrue(stack.valid_datablock(0))
        self.assertFalse(stack.valid_datablock(1))
        self.assertTrue(stack.valid_datablock(2))
        self.assertFalse(stack.valid_datablock(3))

        stack.build()
        self.assertEqual(stack.valid_datablocks().tolist(), [True, True, True, True])
        self.assertTrue(stack.valid_datablocks(false_only=True).empty)
        self.assertEqual(stack.valid_datablocks(true_only=True).index.tolist(), [0, 1, 2, 3])

    def test_redirected_datablocks(self):
        import pandas as pd
        src_stack = SimpleStack(
            datalake=os.path.join(self.tmpdir, 'red_src_stack'),
            spec=dict(total_items=9, datablock_size=3),  # 3 datablocks: 0, 1, 2
        ).build()

        dst_stack = SimpleStack(
            datalake=os.path.join(self.tmpdir, 'red_dst_stack'),
            spec=dict(total_items=9, datablock_size=3),
            parallelization='multithreading',
            n_workers=2,
        )
        self.assertIsInstance(dst_stack.redirected_datablocks(), pd.Series)
        self.assertEqual(dst_stack.redirected_datablocks().tolist(), [False, False, False])

        # Test overrides
        self.assertEqual(dst_stack.redirected_datablocks(parallelization='inline').tolist(), [False, False, False])

        dst_stack.datablock(1).UNSAFE_redirect(paths=src_stack.datablock(1).paths(), OVERRIDE=True)

        self.assertTrue(dst_stack.datablock(1).redirected())
        self.assertFalse(dst_stack.datablock(0).redirected())
        self.assertTrue(dst_stack.redirected_datablock(1))
        self.assertFalse(dst_stack.redirected_datablock(0))
        self.assertEqual(dst_stack.redirected_datablocks().tolist(), [False, True, False])
        self.assertEqual(dst_stack.redirected_datablocks(parallelization='inline').tolist(), [False, True, False])

        # Test false_only and true_only
        self.assertEqual(dst_stack.redirected_datablocks(false_only=True).index.tolist(), [0, 2])
        self.assertEqual(dst_stack.redirected_datablocks(true_only=True).index.tolist(), [1])
        with self.assertRaises(ValueError):
            dst_stack.redirected_datablocks(false_only=True, true_only=True)

    def test_validate_datablocks(self):
        import pandas as pd

        class CustomValidateDatablock(CounterDatablock):
            def __validate__(self, threshold: int = 0, **kwargs):
                return self.valid() and (self.var.idx >= threshold)

        class CustomValidateStack(Datastack):
            DATABLOCK = CustomValidateDatablock
            @dataclass
            class VAR(Datablock.VAR):
                total_items: int = 12
                datablock_size: int = 3

            TOPICS = {'stack_meta': 'stack_meta.txt'}

            @property
            def n_datablocks(self):
                return 4

            def __datablock__(self, idx):
                return CustomValidateDatablock(datalake=self.datalake, spec=dict(idx=idx))

        stack = CustomValidateStack(
            datalake=os.path.join(self.tmpdir, 'validate_stack'),
            parallelization='multithreading',
            n_workers=2,
        )
        # Before building: all invalid
        self.assertIsInstance(stack.validate_datablocks(), pd.Series)
        self.assertEqual(stack.validate_datablocks().tolist(), [False, False, False, False])

        # Build all datablocks
        for i in range(4):
            stack.datablock(i).build()

        # Default threshold=0 -> all True
        self.assertEqual(stack.validate_datablocks().tolist(), [True, True, True, True])

        # Forward kwargs: threshold=2 -> indices >= 2 are True
        self.assertEqual(stack.validate_datablocks(threshold=2).tolist(), [False, False, True, True])
        self.assertEqual(stack.validate_datablocks(threshold=2, false_only=True).index.tolist(), [0, 1])
        self.assertEqual(stack.validate_datablocks(threshold=2, true_only=True).index.tolist(), [2, 3])

        # Overrides and single datablock validation
        self.assertEqual(stack.validate_datablocks(threshold=3, parallelization='inline').tolist(), [False, False, False, True])
        self.assertTrue(stack.validate_datablock(3, threshold=2))
        self.assertFalse(stack.validate_datablock(1, threshold=2))

    def test_find_datablocks(self):
        stack = SimpleStack(
            datalake=os.path.join(self.tmpdir, 'find_stack'),
            spec=dict(total_items=12, datablock_size=3),  # 4 datablocks: idx 0, 1, 2, 3
            parallelization='multithreading',
            n_workers=2,
        )
        # Datablock 0 has idx=0, Datablock 1 has idx=1, etc. in their spec/signature
        self.assertEqual(stack.find_datablocks(signature="idx=0"), [0])
        self.assertEqual(stack.find_datablocks(signature="idx=1"), [1])
        self.assertEqual(stack.find_datablocks("idx=2"), [2])
        self.assertEqual(stack.find_datablocks(["idx=3"]), [3])

        # Test overrides
        self.assertEqual(stack.find_datablocks("idx=0", parallelization='inline'), [0])
        self.assertEqual(stack.find_datablocks("idx=1", n_workers=1, work_stealing=True), [1])

        # Match multiple (single string)
        self.assertEqual(stack.find_datablocks("CounterDatablock"), [0, 1, 2, 3])

        # Tuple (ANDed)
        self.assertEqual(stack.find_datablocks(signature=("CounterDatablock", "idx=1")), [1])
        self.assertEqual(stack.find_datablocks("CounterDatablock", "idx=1"), [1])
        self.assertEqual(stack.find_datablocks(signature=("idx=0", "idx=1")), [])

        # List of strings (ORed)
        self.assertEqual(stack.find_datablocks(signature=["idx=0", "idx=2"]), [0, 2])

        # List of tuples (OR of ANDs)
        self.assertEqual(
            stack.find_datablocks(signature=[("CounterDatablock", "idx=0"), ("CounterDatablock", "idx=3")]),
            [0, 3],
        )

        # Test tag matching
        stack.datablock(1)._tag_ = "tagged_run_1"
        stack.datablock(3)._tag_ = "tagged_run_3"
        self.assertEqual(stack.find_datablocks(tag="tagged_run_1"), [1])
        self.assertEqual(stack.find_datablocks(tag=("tagged", "run_1")), [1])
        self.assertEqual(stack.find_datablocks(tag=["tagged_run_1", "tagged_run_3"]), [1, 3])
        self.assertEqual(stack.find_datablocks(tag=[("tagged", "1"), ("tagged", "3")]), [1, 3])
        self.assertEqual(stack.find_datablocks(signature="idx=1", tag="tagged_run_1"), [1])
        self.assertEqual(stack.find_datablocks(signature="idx=0", tag="tagged_run_1"), [])

        # Test path matching
        self.assertEqual(stack.find_datablocks(path="datablock.txt"), [0, 1, 2, 3])
        self.assertEqual(stack.find_datablocks(path=("datablock", "datablock.txt")), [0, 1, 2, 3])
        self.assertEqual(stack.find_datablocks(path=["datablock.txt", "nonexistent"]), [0, 1, 2, 3])
        self.assertEqual(stack.find_datablocks(signature="idx=1", path="datablock.txt"), [1])
        self.assertEqual(stack.find_datablocks(signature="idx=1", tag="tagged_run_1", path="datablock.txt"), [1])
        self.assertEqual(stack.find_datablocks(path="nonexistent_path"), [])

        # Non-existent pattern
        self.assertEqual(stack.find_datablocks("nonexistent_pattern"), [])
        self.assertEqual(stack.find_datablocks(tag="nonexistent_tag"), [])
        self.assertEqual(stack.find_datablocks(path="nonexistent_path"), [])


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------------------
# DATABLOCK: the class a stack's datablocks are
# ---------------------------------------------------------------------------

import pytest


class TestDATABLOCK:

    def _stack(self, datablock_cls, made):
        class S(Datastack):
            DATABLOCK = datablock_cls

            @property
            def n_datablocks(self):
                return 1

            def __datablock__(self, idx):
                return made(datalake=self.datalake, spec=dict(idx=idx))
        return S

    def test_a_datablock_of_the_declared_class(self, tmp_path):
        S = self._stack(CounterDatablock, CounterDatablock)
        assert isinstance(S(datalake=str(tmp_path)).datablock(0), CounterDatablock)

    def test_a_datablock_of_another_class_is_refused(self, tmp_path):
        class Other(Datablock):
            @dataclass
            class VAR(Datablock.VAR):
                idx: int = 0
        S = self._stack(CounterDatablock, Other)
        with pytest.raises(TypeError, match="not the CounterDatablock its DATABLOCK declares"):
            S(datalake=str(tmp_path)).datablock(0)

    def test_no_datablock_warns_once_per_class(self, tmp_path):
        S = self._stack(None, CounterDatablock)
        with pytest.warns(FutureWarning, match="declares no DATABLOCK"):
            S(datalake=str(tmp_path))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            S(datalake=str(tmp_path))                     # the same class: not again

    def test_a_tables_tablet_is_its_datablock(self):
        from dbx.datatables import Datatablet, Datatable

        class T(Datatablet):
            pass

        class Table(Datatable):
            TABLET = T

        assert Table.DATABLOCK is T

    def test_a_table_naming_its_own_datablock_must_tablet_one(self):
        from dbx.datatables import Datatablet, Datatable

        class Base(Datatablet):
            pass

        class T(Base):
            pass

        class Ok(Datatable):
            DATABLOCK = Base
            TABLET = T

        assert Ok.DATABLOCK is Base
        with pytest.raises(TypeError, match="is not a CounterDatablock, the DATABLOCK it declares"):
            class Bad(Datatable):
                DATABLOCK = CounterDatablock
                TABLET = T

    def test_a_part_has_its_tables_datablock(self, tmp_path):
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        from test_partition_part import DummyTable
        from dbx.dataparts import DatatablePartition
        table = DummyTable(datalake=str(tmp_path / 'table')).build()
        part = DatatablePartition(datalake=str(tmp_path / 'p'), spec=dict(
            datatable=table, fractions=[0.5, 0.5], partition_slice=0)).build().part(0).pullback()
        assert part._datablock_class_() is DummyTable.DATABLOCK is DummyTable.TABLET
        assert isinstance(part.datablock(0), DummyTable.TABLET)


class TestAnchorOnTheClass:

    def test_the_class_answers_as_its_instances_do(self, tmp_path):
        assert CounterDatablock.anchor == CounterDatablock.fqcn == f"{__name__}.CounterDatablock"
        assert CounterDatablock(datalake=str(tmp_path)).anchor == CounterDatablock.anchor

    def test_ANCHOR_is_the_class_anchor_and_an_instance_may_still_name_its_own(self, tmp_path):
        class Anchored(CounterDatablock):
            ANCHOR = 'lake.anchored'
        assert Anchored.anchor == 'lake.anchored'
        assert Anchored(datalake=str(tmp_path)).anchor == 'lake.anchored'
        assert Anchored(datalake=str(tmp_path), anchor='mine').anchor == 'mine'
        assert Anchored.fqcn.endswith('.Anchored')

    def test_a_class_journal_is_read_under_its_anchor(self, tmp_path):
        import dbx

        class Anchored(CounterDatablock):
            ANCHOR = 'lake.anchored2'
        Anchored(datalake=str(tmp_path), spec=dict(idx=0)).build()
        assert len(dbx.buildjournal(Anchored, datalake=str(tmp_path), event='build:end')) == 1

    def test_a_stack_finds_its_datablocks_journal_from_DATABLOCK_alone(self, tmp_path):
        class S(Datastack):
            DATABLOCK = CounterDatablock

            @property
            def n_datablocks(self):
                return 2

            def __datablock__(self, idx):
                return CounterDatablock(datalake=self.datalake, spec=dict(idx=idx))

        for i in range(2):
            CounterDatablock(datalake=str(tmp_path), spec=dict(idx=i)).build()
        stack = S(datalake=str(tmp_path))
        formed = []
        original = S.__datablock__
        S.__datablock__ = lambda self, idx: formed.append(idx) or original(self, idx)
        try:
            journal = stack._datablocks_buildjournal_()
        finally:
            S.__datablock__ = original
        assert formed == [], "no datablock is formed to find the journal"
        assert journal.read_anchor == CounterDatablock.anchor and len(journal) >= 2
