"""Datastack: a Datablock that builds many datablocks in parallel.

See DATASTACKS.md. `Datablock` itself, the markers and the journal helpers
both use are in `dbx.datablocks`. The module-level callables here --
`UNSAFE_clear_block_callable`, the `Datablock*Checker`s and the rest -- are
what a stack hands its executor, so each must pickle by reference.

`dbx.datablocks` still exports `Datastack` and `InvalidBlocksError`, so the
older imports, and pickles made before the move, keep resolving.
"""
import contextlib
from dataclasses import dataclass
import functools
import gc
import inspect
import os
import random
import re
import time
from typing import Callable
import warnings

import pandas as pd
import tqdm

from .databits import (
    InlineCallableExecutor,
    MultiprocessingCallableExecutor,
    MultithreadingCallableExecutor,
    RayCallableExecutor,
    TorchMultiprocessingCallableExecutor,
    TorchMultithreadingCallableExecutor,
    UNSAFE_allowed,
    callable_executor,
    ensure_path,
)
from .datablocks import (
    ABSENT,
    BY_HASH,
    SAME,
    Datablock,
    _BLOCK_SPECIALIZATIONS,
    _OWN_SETTING,
    _forming_journal_,
    _shared_journal_,
    forming_with_journal,
    shown_tag,
    takes_old_identities,
)
from .journals import (
    BuildJournal,
    BuildJournalFrame,
)


def UNSAFE_clear_block_callable(block, topics=(), clear_dirpath=False, *, stack=None, idx=None, **kwargs):
    """Module-level callable for UNSAFE_clear_blocks (must be picklable)."""
    block.UNSAFE_clear(*topics, OVERRIDE=True, clear_dirpath=clear_dirpath)
    return block


def UNSAFE_copy_block_from_callable(block, anchorkeypath, overwrite=False, topicpaths=None, validate=True, always_copy_whole_dirpath=False):
    """Module-level callable for UNSAFE_copy_blocks_from (must be picklable).

    show_progress=False: UNSAFE_copy_blocks_from's executor already
    reports real aggregate per-block progress; each block's own
    (typically 1-topic, so always instantly "100%") bar would just
    flood the output otherwise.

    OVERRIDE=True: UNSAFE_copy_blocks_from already confirmed once at the
    top level; without this, each block's own UNSAFE_copy_from would
    re-prompt (or hang waiting on stdin in a worker process) once per block.
    """
    block.UNSAFE_copy_from(anchorkeypath, OVERRIDE=True, overwrite=overwrite, topicpaths=topicpaths, validate=validate, always_copy_whole_dirpath=always_copy_whole_dirpath, show_progress=False)
    return block


class DatablockValidityChecker:
    """Lightweight callable that checks if a block at index `idx` is valid.

    *validation* 'valid' asks the block's valid(), 'validate' its validate(),
    and anything else is the stack's `valid_block`. With *with_path*, the
    answer comes as `(ok, anchorkeypath)`: what a full pass records in the
    stack's manifest without forming every block a second time.
    """

    def __init__(self, idx: int, validation: str | None = None, with_path: bool = False):
        self.idx = idx
        self.validation = validation
        self.with_path = with_path

    def __call__(self, stack):
        if self.validation not in ('valid', 'validate'):
            return stack.valid_block(self.idx, validation=self.validation)
        block = stack.block(self.idx)
        ok = bool(block.validate() if self.validation == 'validate' else block.valid())
        return (ok, block.anchorkeypath) if self.with_path else ok


class DatablockRedirectionGetter:
    """Lightweight callable resolving the redirection of the block at index `idx`.

    *journal* is the one the stack read for all its blocks, under *anchor*. A
    block of another anchor -- a stack whose blocks are not all one kind --
    would find none of its entries there, so it reads its own instead.
    """

    def __init__(self, idx: int):
        self.idx = idx

    def __call__(self, stack, *, journal=None):
        with forming_with_journal(journal):
            block = stack.block(self.idx)
        return block.get_redirection(journal=_shared_journal_(journal, block))


class DatablockSpecializationFinder:
    """Lightweight callable finding the specialization the block at index `idx` would install.

    The block is formed with specializations OFF and not cached: finding must
    not install anything, and forming a block normally can.
    """

    def __init__(self, idx: int):
        self.idx = idx

    def __call__(self, stack, *, journal=None):
        with forming_with_journal(journal):
            block = stack._form_block_(self.idx, use_specializations=False)
        return block.find_specialization(journal=_shared_journal_(journal, block))


class DatablockSpecializationInstaller:
    """Lightweight callable installing the specialization the block at `idx` resolves -- building nothing.

    What the block's own build() would do first. Run over a stack's blocks by
    the stack's build(), which is the call that sanctions writing it.
    Returns `(specialization | None, status)`, *status* one of:

    - `'valid'`: its data is there, and passes *validation*;
    - `'fails_validation'`: its data is there but fails validate(). Nothing
      but clearing and building it again makes it valid;
    - `'adoption_fails_validation'`: what its specialization resolves to
      fails validate(), and was not adopted. Only building it without its
      specializations makes it valid;
    - `'adopted'`: a specialization was installed, and the block is valid;
    - `'owes'`: a specialization was installed, and topics are left owed;
    - `'unresolved'`: no specialization resolves -- or *install* is False.
    """

    def __init__(self, idx: int, validation: str = 'valid', install: bool = True):
        self.idx = idx
        self.validation = validation
        self.install = install

    def _passes_(self, block) -> bool:
        return bool(block.validate()) if self.validation == 'validate' else True

    def __call__(self, stack, *, journal=None):
        with forming_with_journal(journal):
            block = stack._form_block_(self.idx)
        red_yaml = os.path.join(block.anchorkeypath, '.redirection', 'paths.yaml')
        is_recorded = block.fs.exists(red_yaml)
        if (is_recorded and block.valid()) or block.__valid__(path=None) or (block.valid() and not getattr(block, 'SPECIALIZATIONS', None)):
            return (None, 'valid' if self._passes_(block) else 'fails_validation')
        if not self.install:
            return (None, 'unresolved')
        sp = block._install_specialization_(journal=_shared_journal_(journal, block))
        if sp is None:
            return (None, 'unresolved')
        # Adopted is not built: a specialization that leaves topics owed leaves the block invalid.
        if not block.valid():
            return (sp, 'owes')
        if not self._passes_(block):
            # What was adopted fails the checks it was adopted to pass: not this block's.
            block.UNSAFE_clear_redirection(OVERRIDE=True)
            return (None, 'adoption_fails_validation')
        return (sp, 'adopted')


class DatablockRedirectionClearer:
    """Lightweight callable clearing the redirection of the block at index `idx`."""

    def __init__(self, idx: int):
        self.idx = idx

    def __call__(self, stack):
        return stack.block(self.idx).UNSAFE_clear_redirection(OVERRIDE=True)


class DatablockRedirectionChecker:
    """Lightweight callable that checks if a block at index `idx` is redirected."""

    def __init__(self, idx: int):
        self.idx = idx

    def __call__(self, stack):
        return stack.redirected_block(self.idx)


class DatablockValidationChecker:
    """Lightweight callable that checks if a block at index `idx` validates."""

    def __init__(self, idx: int, **kwargs):
        self.idx = idx
        self.kwargs = kwargs

    def __call__(self, stack):
        return stack.validate_block(self.idx, **self.kwargs)


class DatablockSignatureMatcher:
    """Lightweight callable that checks if a block at index `idx` matches signature, tag, and/or path pattern clauses."""

    def __init__(self,
                 idx: int,
                 signature_clauses: list[tuple] | None = None,
                 tag_clauses: list[tuple] | None = None,
                 path_clauses: list[tuple] | None = None):
        self.idx = idx
        self.signature_clauses = signature_clauses
        self.tag_clauses = tag_clauses
        self.path_clauses = path_clauses

    def __call__(self, stack):
        blk = stack.block(self.idx)
        if self.signature_clauses:
            sig = f"{getattr(blk, 'fqcn', blk.__class__.__name__)}{blk.signaturestr()}"
            if not stack._matches_sig_clauses_(sig, self.signature_clauses):
                return False
        if self.tag_clauses:
            tag = getattr(blk, 'tag', None)
            if not stack._matches_tag_clauses_(tag, self.tag_clauses):
                return False
        if self.path_clauses:
            paths = stack._get_block_paths_(blk)
            if not stack._matches_path_clauses_(paths, self.path_clauses):
                return False
        return True


class InvalidBlocksError(RuntimeError):
    """Blocks of a stack that are not valid, found before anything fails reading them.

    Raised by `Datastack.build` for a stack that is valid, or reads an older
    build, over blocks that are not -- rather than returning a stack whose
    blocks would fail later, far from here, when something reads them; by
    anything that adopts or builds blocks, for blocks whose data fails
    validate(); and by whatever is about to read invalid blocks, before it
    starts. *invalid* is the indices of the blocks that are not valid;
    *state* says what the stack claims, *reader* who was about to read them,
    *validation* how they were found invalid.
    """

    # How many of the invalid blocks the message names.
    SHOWN = 5

    # Why a block fails validation, when whoever raises knows -- see `DatablockSpecializationInstaller`.
    REASONS = {
        'fails_validation': ("its data is there but fails validate(), which no build repairs: "
                             "clear it -- UNSAFE_clear() -- and build it again"),
        'adoption_fails_validation': ("what its specialization resolves to fails validate(), and was not "
                                      "adopted: build it without its specializations"),
    }

    def __init__(self,
                 stack,
                 invalid,
                 *,
                 state: str | None = None,
                 reader: str | None = None,
                 validation: str = 'valid',
                 reasons: dict | None = None):
        self.stack = stack
        self.invalid = list(invalid)
        reasons = reasons or {}
        n, k = stack.n_blocks, len(self.invalid)
        lines, kinds = [], set()
        for i in self.invalid[:self.SHOWN]:
            try:
                block = stack.block(i)
                if i in reasons:
                    kind, why = reasons[i], self.REASONS[reasons[i]]
                else:
                    kind, why = block._invalidity_(validation)
                kinds.add(kind)
                named = f" [{shown_tag(block.tag)}]" if getattr(block, "tag", None) else ""
                lines.append(f"  block {i}{named}: {block.anchorkeypath}: {why}")
            except Exception as e:
                lines.append(f"  block {i}: cannot say why: {type(e).__name__}: {e}")
        if k > self.SHOWN:
            lines.append(f"  ... and {k - self.SHOWN} more")
        if kinds & {'fails_validation', 'adoption_fails_validation'}:
            own = [i for i in self.invalid if reasons.get(i, 'fails_validation') == 'fails_validation']
            adopted = [i for i in self.invalid if reasons.get(i) == 'adoption_fails_validation']
            remedy = " ".join(
                ([f"Clear what fails validate() and build it again: stack.UNSAFE_clear_blocks("
                  f"indices={own!r}, clear_done=False), then stack.build_blocks()."] if own else [])
                + ([f"Build {adopted!r} without their specializations: a stack constructed with "
                    f"use_block_specializations=False, then its build_blocks({adopted!r})."] if adopted else []))
        else:
            remedy = (("stack.specialize_blocks() adopts what resolves; " if 'unadopted' in kinds else "")
                      + "stack.build() adopts what resolves and builds the rest -- "
                        "stack.build_blocks() the same, without the stack's own topics.")
        super().__init__(
            (f"{reader}: " if reader else "")
            + f"{stack.anchorkeypath}: {k} of {n} blocks are not valid"
            + (f", but the stack {state}" if state else "")
            + (f" (validation={validation!r})" if validation != 'valid' else "") + ":\n"
            + "\n".join(lines) + f"\n{remedy}"
        )


class Datastack(Datablock):
    """Abstract Datablock that orchestrates the building of multiple child
    Datablocks (blocks).

    Subclasses must implement:

        blocks() -> list[Datablock]
            Return the list of child Datablocks to be built.

    Parallelisation is controlled by two `__init__`-only parameters
    (they are passed through to the Datablock `__init__` via `**kwargs`
    and stored on `self`, but do **not** affect the hash):

        parallelization : str | None
            Which CallableExecutor to use:
                None / 'inline'           → InlineCallableExecutor  (sequential)
                'multithreading'          → MultithreadingCallableExecutor
                'multiprocessing'         → MultiprocessingCallableExecutor
                'ray'                     → RayCallableExecutor
                'torch_multithreading'    → TorchMultithreadingCallableExecutor
                'torch_multiprocessing'   → TorchMultiprocessingCallableExecutor
        n_workers : int
            Passed straight through to the selected executor.
        devices : list[str] | str | None
            Required for torch parallelizations.  Devices are assigned to
            workers round-robin when `n_workers > len(devices)`.
        worker_parallelization : str | None
            The executor of every pass but the build on *devices* -- checking,
            validating, adopting, clearing the blocks, and building them when
            there are no devices -- at *n_workers*. Falls back to
            *parallelization*.
        device_parallelization : str | None
            The executor of the build on *devices*. Falls back to
            *parallelization*. A stack whose device build is one worker per
            device -- `Featuretable` -- has a default of its own after that.
        worker_work_stealing : bool | None
            Work stealing in the passes of *worker_parallelization*. Falls
            back to *work_stealing*.
        device_work_stealing : bool | None
            Work stealing in the build on *devices*. Falls back to
            *work_stealing*.

    Device work wants threads or processes of its own -- one per GPU, sharing
    a CUDA context or not -- while the passes around it want *n_workers* of
    whatever reads storage fastest; *parallelization* names both when they
    are the same.

    Example
    -------

        class MyStack(Datastack):
            BLOCK = MyBlock
            @dataclass
            class VAR(Datablock.VAR):
                path: str = None
                block_size: int = 100

            def blocks(self):
                n = self._total_items()
                return [
                    MyBlock(datalake=self._datalake_, spec=dict(path=self.var.path, idx=i))
                    for i in range(math.ceil(n / self.var.block_size))
                ]

        stack = MyStack(root='/data', spec=dict(path='/input', block_size=100),
                        parallelization='multithreading', n_workers=4)
        stack.build()
    """

    class BlockMaker:
        """Lightweight callable that forms and optionally builds a block.

        Designed to be dispatched to a CallableExecutor so that both
        block *formation* (`__block__`) and *building* happen inside
        the worker, parallelizing the expensive Datablock instantiation.
        """

        def __init__(self, idx: int):
            self.idx = idx

        def __call__(self, stack, *, build=True, journal=None):
            # *journal*, the journal the stack read once -- `_blocks_buildjournal_` -- and the executor
            # handed each worker, is what the block resolves its
            # specializations against, rather than reading the journal itself.
            with forming_with_journal(journal), stack._block_specializations_in_force_():
                block = stack.__block__(self.idx)
                if stack._keyby_given_():
                    block.keyby = stack.keyby
                if build:
                    block.build()
            del block
            gc.collect()

    # The Datablock class this stack's blocks are -- every `block(i)` is one.
    # A declaration: it says what the stack holds and is checked as each block
    # is formed, but it does not locate anything -- a block's journal is under
    # that block's url and anchor, which `block(0)` knows. A `Datatable`'s
    # `TABLET` is its BLOCK. Not declaring one is deprecated.
    BLOCK = None

    # Classes already warned about a missing BLOCK, so a stack built in a loop warns once.
    _NO_BLOCK_WARNED = set()

    DatablockValidityChecker = DatablockValidityChecker
    DatablockRedirectionChecker = DatablockRedirectionChecker
    DatablockRedirectionGetter = DatablockRedirectionGetter
    DatablockRedirectionClearer = DatablockRedirectionClearer
    DatablockSpecializationFinder = DatablockSpecializationFinder
    DatablockSpecializationInstaller = DatablockSpecializationInstaller
    DatablockValidationChecker = DatablockValidationChecker
    DatablockSignatureMatcher = DatablockSignatureMatcher
    BlockValidChecker = DatablockValidityChecker
    BlockRedirectedChecker = DatablockRedirectionChecker
    BlockValidationChecker = DatablockValidationChecker
    BlockSignatureMatcher = DatablockSignatureMatcher

    # 1. Protocol and hooks ------------------------------------------------

    # How a stack establishes that its blocks are valid -- see `valid_blocks`.
    VALIDATIONS = ('cross_check', 'valid', 'validate')
    VALIDATION = 'cross_check'
    # How many blocks 'cross_check' compares with the manifest: block 0 and the rest at random.
    CROSS_CHECK_BLOCKS = 3

    def __init__(self, *args, parallelization: str | None = None, n_workers: int = 1, devices: list | str | None = None, multiprocessing_start_method: str = 'spawn', worker_done_timeout_sec: int = 1000, result_idle_timeout_sec: float | None = None, shuffle_callables: bool = False, work_stealing: bool = False, worker_parallelization: str | None = None, worker_work_stealing: bool | None = None, device_parallelization: str | None = None, device_work_stealing: bool | None = None, use_block_specializations: 'bool | str | None' = None, validation: str | None = None, cross_check_blocks: int | None = None, cross_check_seed: int | None = None, specialization_use_full_journal: bool = False, **kwargs):
        # The executors of the passes off the devices and of the build on them,
        # each falling back to *parallelization* -- see the class docstring.
        # Operational, and passed on only when set, as below.
        if worker_parallelization is not None:
            kwargs['worker_parallelization'] = worker_parallelization
        if worker_work_stealing is not None:
            kwargs['worker_work_stealing'] = worker_work_stealing
        if device_parallelization is not None:
            kwargs['device_parallelization'] = device_parallelization
        if device_work_stealing is not None:
            kwargs['device_work_stealing'] = device_work_stealing
        # The use_specializations the blocks are formed with -- see _form_block_.
        # Passed on only when given: every keyword of a stack reaches its
        # quote(), and a default spelled out would change that of every stack.
        # The same goes for how its blocks are validated -- see valid_blocks.
        if use_block_specializations is not None:
            kwargs['use_block_specializations'] = use_block_specializations
        if validation is not None:
            kwargs['validation'] = self._check_validation_(validation)
        if cross_check_blocks is not None:
            if not (isinstance(cross_check_blocks, int) and cross_check_blocks >= 1):
                raise ValueError(f"cross_check_blocks must be an int >= 1, got {cross_check_blocks!r}")
            kwargs['cross_check_blocks'] = cross_check_blocks
        if cross_check_seed is not None:
            kwargs['cross_check_seed'] = cross_check_seed
        # How a build's blocks find earlier builds of themselves to adopt: by
        # default each looks its own pasts up by hash (`BY_HASH`), in the
        # workers, in seconds. True reads the whole of their anchor's journal
        # once, in the parent -- minutes over thousands of blocks -- and finds a
        # past filed anywhere, not only where its hash would be
        # (`BuildJournal.read_hash`). Operational: in no hash, and passed on
        # only when set, as above.
        if specialization_use_full_journal:
            kwargs['specialization_use_full_journal'] = True
        super().__init__(*args, parallelization=parallelization, n_workers=n_workers, devices=devices, multiprocessing_start_method=multiprocessing_start_method, worker_done_timeout_sec=worker_done_timeout_sec, result_idle_timeout_sec=result_idle_timeout_sec, shuffle_callables=shuffle_callables, work_stealing=work_stealing, **kwargs)
        if self._block_class_() is None and type(self) not in Datastack._NO_BLOCK_WARNED:
            Datastack._NO_BLOCK_WARNED.add(type(self))
            warnings.warn(
                f"{type(self).__qualname__} declares no BLOCK: set BLOCK = <the Datablock class "
                f"its blocks are>. It will be required.", FutureWarning, stacklevel=2)
        # Early validation only — executor_cls is a property so deepcopy/setstate paths work.
        for name in ('parallelization', 'worker_parallelization', 'device_parallelization'):
            self._executor_class_(getattr(self, name, None), name)

    def __block__(self, idx: int):
        """Return a single child `Datablock` for the given index.

        Subclasses **must** override this method.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement __block__(idx)"
        )

    @dataclass(frozen=True, repr=False, eq=False)   # the base's repr (note last) and equality
    class Specialization(Datablock.Specialization):
        """A Datablock's Specialization, and the BLOCK the narrower stack's type names.

        *BLOCK*: SAME for this stack's own; a string for another fqcn; None for
        a stack built before a stack's type named its BLOCK at all.
        """
        BLOCK: str | SAME | None = SAME

        __hash__ = Datablock.Specialization.__hash__

        def __post_init__(self):
            super().__post_init__()
            if not (self.BLOCK is SAME or self.BLOCK is None or (isinstance(self.BLOCK, str) and self.BLOCK)):
                raise TypeError(f"Specialization BLOCK= is SAME, None or a block fqcn, got {self.BLOCK!r}")

        @property
        def _block_(self):
            return self.BLOCK

    def _type_entries_(self, specialization=None, *, with_block: bool = True) -> dict:
        """`{'BLOCK': fqcn}`: the block class is part of what a stack IS -- a Datatable calls it TABLET.

        Without it a stack's hash disregarded its BLOCK -- an identity names no
        class, and a marker-spelled table carries none of its TABLET's topics --
        so editing the BLOCK, or pointing it at another class, moved every
        block and left the stack valid over them. *with_block* False, or a
        *specialization* whose BLOCK is None, computes the type under the rules
        from before: no entry. A specialization's BLOCK string names another.
        """
        entries = super()._type_entries_(specialization, with_block=with_block)
        block = self._block_class_()
        if specialization is not None and specialization._block_ is not SAME:
            block = specialization._block_
        if not with_block or block is None:
            return entries
        return {**entries, 'BLOCK': block if isinstance(block, str) else block.fqcn}

    @takes_old_identities
    def specialize(self,
                   journal=None,
                   parallelization: str | None = None,
                   n_workers: int | None = None,
                   **kwargs):
        """Install block and stack specializations without building any unspecialized topics."""
        # The blocks' journal is read by the adoption, and only if a block needs it.
        self.specialize_blocks(journal=journal, parallelization=parallelization,
                               n_workers=n_workers, **kwargs)
        stack_journal = None if getattr(journal, 'read_anchor', None) is not None else journal
        super().specialize(journal=stack_journal)
        return self

    def specialize_blocks(self,
                          parallelization: str | None = None,
                          n_workers: int | None = None,
                          journal=None,
                          validation: str | None = None,
                          **kwargs) -> pd.Series | None:
        """Install the specialization each block that is not valid resolves -- building nothing (parallelized).

        The block half of `specialize`, whatever the stack's own state:
        every block is asked whether it is valid, by *validation* -- see
        `valid_blocks` -- and those that are not adopt what their
        specializations resolve to. Returns the installed `Specialization`s by
        block index, or None when BLOCK declares none. Raises
        `InvalidBlocksError` when a block fails validate().
        """
        return self._install_block_specializations_(parallelization=parallelization, n_workers=n_workers,
                                                    journal=journal, validation=validation, **kwargs)

    @takes_old_identities
    def build(self, *args, deep: bool = False, **kwargs):
        # The blocks adopt what their specializations resolve to FIRST, before
        # the stack's own state is consulted. A stack whose build is then
        # elided -- itself adopted whole -- or skipped as valid says nothing
        # about blocks that moved to identities of their own; left unadopted,
        # they would read as unbuilt. The journal, when a block needs it, is
        # read once for the whole build -- see `_build_journal_`.
        self.__dict__['__building__'] = True
        self.log.info(f"{self.anchorkeypath}: building -- first, which of its {self.n_blocks} blocks are built")
        validation = self._validation_()
        # deep=True takes no short cut: not the stack's validity, nor the manifest's -- every block is asked.
        if deep and validation == 'cross_check':
            validation = 'valid'
        try:
            _, invalid, failed, paths = self._adopt_block_specializations_(validation=validation)
            # Data that is there and fails validate() is repaired by nothing a build does.
            if failed:
                raise InvalidBlocksError(self, list(failed), validation=validation, reasons=failed)
            # A stack that is completely redirected answers from elsewhere;
            # its build is elided regardless of deep. An unredirected (or
            # partially redirected) stack that is already valid and owes no
            # topics has nothing of its OWN to build unless deep=True forces
            # it. Either way, it is done -- and so must its blocks be: those
            # that are not are built here, as build_blocks() builds them, and
            # the stack's own topics are left as they are. A block still not
            # valid after that is an error, said here rather than by whatever
            # reads it, far from here.
            # A stack with no topics of its own claims nothing by being
            # valid, which it is vacuously: its build is its blocks'.
            redirected = self._redirected_paths_ is not None and not self.ownedtopics()
            if not self.topics():
                self._build_owed_blocks_(invalid, validation, state=None)
                invalid = []
            if redirected or (not deep and self.valid() and not self.owedtopics()):
                self._build_owed_blocks_(invalid, validation, state=self._claim_(redirected))
                return super().build(*args, deep=deep, _specialized_=True, **kwargs)
            # The stack's own specialization; its blocks' are installed above.
            # Adopted whole, it elides the build that would have built them.
            Datablock.specialize(self)
            if invalid and self._redirected_paths_ is not None and not self.ownedtopics():
                self._build_owed_blocks_(invalid, validation, state=self._claim_(True))
                return super().build(*args, deep=deep, _specialized_=True, **kwargs)
            result = super().build(*args, deep=deep, _specialized_=True, **kwargs)
            # Datablock.build skips a valid stack, deep or not, and its blocks with it.
            full = 'validate' if validation == 'validate' else 'valid'
            invalid = [i for i in invalid if not self.valid_block(i, validation=full)]
            self._build_owed_blocks_(invalid, validation, state=self._claim_(False))
            if self.valid() and paths is not None:
                self._record_blocks_manifest_(paths)
            return result
        finally:
            self.__dict__.pop('__building__', None)
            self.__dict__.pop('__build_journal__', None)

    def _build_owed_blocks_(self, invalid, validation, *, state):
        """Build the blocks at *invalid* -- none of this stack's own topics -- and raise for any still not valid.

        What a stack's build does for blocks its own build will not reach: the
        stack is valid, or reads an older build, and so is done, but these are
        not. *state* is what the stack claims, for the error.
        """
        if not invalid:
            return
        self.log.info(f"{self.anchorkeypath}: the stack {state or 'has no topics of its own'}; "
                      f"building the {len(invalid)} of its {self.n_blocks} blocks that are not valid")
        self.build_blocks(invalid, validation=validation)
        full = 'validate' if validation == 'validate' else 'valid'
        still = [i for i in invalid if not self.valid_block(i, validation=full)]
        if still:
            raise InvalidBlocksError(self, still, state=f"{state}, and they were built" if state else
                                     "built them", validation=validation)

    @staticmethod
    def _claim_(redirected: bool) -> str:
        """What a stack that declines to build claims, for `InvalidBlocksError`."""
        return ("reads an older build (it is redirected), whose blocks are not these" if redirected
                else "is valid")

    def build_blocks(self, indices=None, validation: str | None = None, **kwargs):
        """Build the blocks that are not valid -- or those at *indices* -- and none of this stack's own topics.

        `build` does this too, for a stack that is valid or reads an older
        build -- done itself, but not its blocks; this is the same without the
        stack's own state consulted at all. The blocks adopt what their
        specializations resolve to first, and the rest are built as
        `__build__` builds them, by the stack's executor. Raises
        `InvalidBlocksError` for blocks that fail validate(), which a build
        does not repair.

        Journaled on the stack, as well as by each block it builds: a
        `build_blocks:end` entry -- or `build_blocks:exception` -- noting
        which blocks, in a file of its own beside any `build:end`. A pass
        with every block valid builds nothing and writes nothing.
        """
        validation = self._validation_(validation)
        # Within a build(), that build's: its journal read is shared, and it clears it.
        owns_build = '__building__' not in self.__dict__
        self.__dict__['__building__'] = True
        try:
            if indices is None:
                _, indices, failed, _ = self._adopt_block_specializations_(validation=validation)
                if failed:
                    raise InvalidBlocksError(self, list(failed), validation=validation, reasons=failed)
            indices = [int(i) for i in indices]
            if not indices:
                self.log.verbose(f"{self.anchorkeypath}: build_blocks: every block is valid")
                return self
            callables, callable_kwargs = self.__split__(**kwargs)
            callables = [callables[i] for i in indices]
            self.log.info(f"{self.anchorkeypath}: building {len(indices)} of {self.n_blocks} blocks")
            # The stack's own entry: each block journals its build, and without this the
            # stack's journal would not say its blocks were rebuilt, when, or at what revision.
            note = f"{len(indices)} of {self.n_blocks} blocks: {indices}"
            journal = dict(note=note, inline_note=True)
            self.write_journal_entry(event='build_blocks:begin', **journal)
            try:
                executor = self._build_executor_(f"BUILDING {len(indices)} of {self.n_blocks} blocks [{self.__class__.__name__}]")
                callable_kwargs = self._with_build_journal_(callables, callable_kwargs)
                executor.exec_callables(callables, self, **callable_kwargs)
                # A full pass, which records the manifest when every block is valid.
                self._check_blocks_('validate' if validation == 'validate' else 'valid')
            except BaseException:
                self.write_journal_entry(event='build_blocks:exception', **journal)
                raise
            self.write_journal_entry(event='build_blocks:end', **journal)
            return self
        finally:
            if owns_build:
                self.__dict__.pop('__building__', None)
                self.__dict__.pop('__build_journal__', None)

    def __build__(self, *args, **kwargs):
        """Build all blocks using BlockMaker + the configured executor.

        Block formation (`__block__`) and building both happen inside
        the worker callables, so they are fully parallelized.
        """
        callables, callable_kwargs = self.__split__(*args, **kwargs)
        work_stealing_state = self._worker_work_stealing_()
        self.log.info(
            f"Building {self.__class__.__name__}: blocks using {len(callables)} callables, "
            f"executor={self.executor_cls.__name__}, n_workers={self.n_workers}, work_stealing={work_stealing_state}"
        )
        executor = self._build_executor_(self._build_tag_(len(callables)))
        callable_kwargs = self._with_build_journal_(callables, callable_kwargs)
        callable_results = executor.exec_callables(callables, self, **callable_kwargs)
        self.log.info(f"Stacking the results of {len(callable_results)} callables of {self.__class__.__name__}")
        result = self.__stack__(callable_results)
        self.log.info(f"Build complete: {self.__class__.__name__}")
        return result

    def __split__(self, *args, **kwargs):
        callables = [self.BlockMaker(idx) for idx in range(self.n_blocks)]
        callable_kwargs = dict(build=True)
        return callables, callable_kwargs

    def __stack__(self, results=None):
        return self

    # 2. Declared API ------------------------------------------------------

    def block(self, idx: int):
        """Return the block at *idx*, lazily forming `_blocks_` if needed.

        Does **not** require `n_blocks` to be available — a block can
        be formed by index alone via `__block__`.  When `n_blocks`
        *is* available it is used for bounds-checking.
        """
        if not hasattr(self, '_blocks_') or self._blocks_ is None:
            self._blocks_ = {}
        # Bounds-check when the count is known.
        try:
            n = self.n_blocks
            if idx < 0 or idx >= n:
                raise IndexError(
                    f"Block index {idx} out of range for "
                    f"{self.__class__.__name__} with {n} blocks"
                )
        except NotImplementedError:
            pass
        if idx not in self._blocks_:
            self._blocks_[idx] = self._form_block_(idx)
        return self._blocks_[idx]

    def blocks(self) -> list:
        """Return all blocks, forming them via `block` if needed."""
        n = self.n_blocks
        indices = tqdm.tqdm(range(n), desc=f"Forming {n} blocks") if n > 100 else range(n)
        return [self.block(idx) for idx in indices]

    def block_buildjournal(self, **kwargs) -> BuildJournalFrame | None:
        """Return the BuildJournalFrame for child blocks, or None if no blocks exist or journal fails to load."""
        if self.n_blocks == 0:
            return None
        try:
            return self._blocks_buildjournal_(**kwargs)
        except Exception as e:
            self.log.detailed(f"block_buildjournal: could not load journal for child blocks: {e}")
            return None

    def child_specialization_buildjournal(self):
        """The children's journal, read ONCE, for them to resolve against.

        A block that declares `SPECIALIZATIONS` resolves them in its
        build() -- never at construction -- and resolving means reading the
        journal. A stack's build builds every child, so a stack whose children
        are specialized would pay one journal read PER CHILD: invisible against
        a local directory, and a glob over `**/*.parquet` plus a parquet read
        per child against object storage, which is where these stacks live.

        A stack's build reads it once and hands it to the callables that adopt
        and build its blocks; this is the same read, for a caller that forms
        the children itself and hands it down as `specialization_journal=`.
        A stack whose children declare no specializations should not call this
        at all -- there is nothing for them to resolve.

        Reading it means constructing child 0 -- for where its journal is, with
        specializations off and uncached -- which is itself a child
        construction, so the reentrant call is answered with None. The child 0
        the stack then caches resolves against the snapshot like the rest.

        A snapshot, deliberately. A child resolving against it cannot see an
        entry a SIBLING wrote during this same build -- which is right, since a
        specialization resolves to a build that predates this one, and a child
        reading a sibling's fresh entry would be resolving to data being
        written underneath it.
        """
        cached = self.__dict__.get('__child_journal__', ABSENT)
        if cached is not ABSENT:
            return cached
        block_cls = self._block_class_()
        if block_cls is not None:
            forming = _forming_journal_(block_cls.anchor, self._blocks_datalake_())
            if forming is not None:
                # Handed down with the callable that is forming this stack's
                # blocks -- read once, in the parent -- so not read here again.
                self.__dict__['__child_journal__'] = forming
                return forming
        if self.__dict__.get('__reading_child_journal__'):
            return None
        self.__dict__['__reading_child_journal__'] = True
        try:
            journal = self.block_buildjournal()
        finally:
            self.__dict__.pop('__reading_child_journal__', None)
        n = 'no' if journal is None else len(journal)
        self.log.verbose(
            f"{self.__class__.__name__}: read the child journal once "
            f"({n} entries) for {self.n_blocks} children to resolve against"
        )
        self.__dict__['__child_journal__'] = journal
        return journal

    def valid_block(self, idx: int, validation: str | None = None) -> bool:
        """Whether the block at index *idx* is valid, by *validation* -- see `valid_blocks`."""
        validation = self._validation_(validation)
        if validation == 'cross_check' and self._blocks_cross_checked_():
            return True
        block = self.block(idx)
        return bool(block.validate() if validation == 'validate' else block.valid())

    def redirected_block(self, idx: int) -> bool:
        """Return whether the block at index *idx* is redirected."""
        return self.block(idx).redirected()

    def valid_blocks(self, parallelization: str | None = None, n_workers: int | None = None, false_only: bool = False, true_only: bool = False, validation: str | None = None, **kwargs) -> pd.Series:
        """Whether each block is valid, as a Series of booleans (parallelized).

        *validation*, this stack's own unless given:

        - `'cross_check'`: the manifest -- recorded when a full pass last
          found every block valid -- vouches for all of them when block 0 and
          `cross_check_blocks - 1` others at random still have the paths it
          records; no data is looked at. Without a manifest, or when one does
          not match, every block is asked, as by 'valid'.
        - `'valid'`: every block's valid() -- its data is there.
        - `'validate'`: every block's validate() -- whatever its __validate__
          checks, which is valid() unless a block says otherwise.

        A full pass that finds every block valid, and this stack too, records
        the manifest.
        """
        if false_only and true_only:
            raise ValueError("false_only and true_only are mutually exclusive")
        series, _ = self._check_blocks_(validation, parallelization=parallelization,
                                        n_workers=n_workers, **kwargs)
        if false_only:
            return series[~series]
        if true_only:
            return series[series]
        return series

    def _check_blocks_(self,
                       validation: str | None = None,
                       parallelization: str | None = None,
                       n_workers: int | None = None,
                       **kwargs):
        """`(valid, paths)`: whether each block is valid, and each block's path -- None when the manifest vouched."""
        n = self.n_blocks
        if n == 0:
            return pd.Series([], dtype=bool), []
        validation = self._validation_(validation)
        if validation == 'cross_check':
            if self._blocks_cross_checked_():
                return pd.Series(True, index=pd.RangeIndex(n), dtype=bool), None
            validation = 'valid'
        executor_cls = self._worker_executor_cls_(parallelization, n_workers)
        exec_kwargs = self._executor_kwargs_(
            tag=f"CHECKING VALIDITY ({validation}) of {n} blocks [{self.__class__.__name__}]",
            n_workers=n_workers,
            executor_cls=executor_cls,
            **kwargs,
        )
        executor = executor_cls(**exec_kwargs)
        checkers = [self.DatablockValidityChecker(i, validation=validation, with_path=True) for i in range(n)]
        results = executor.exec_callables(checkers, self)
        series = pd.Series([ok for ok, _ in results], dtype=bool)
        paths = [path for _, path in results]
        if series.all() and self.valid():
            self._record_blocks_manifest_(paths)
        return series, paths

    def blocks_redirected(self, parallelization: str | None = None, n_workers: int | None = None, false_only: bool = False, true_only: bool = False, **kwargs) -> pd.Series:
        """Whether each block is redirected, as a Series of booleans (parallelized).

        Each block's `redirected`: the cheap question, reading no journal. For
        WHERE they read from, see `get_block_redirections`.
        """
        if false_only and true_only:
            raise ValueError("false_only and true_only are mutually exclusive")
        n = self.n_blocks
        if n == 0:
            return pd.Series([], dtype=bool)
        results = self._exec_over_blocks_(
            [self.DatablockRedirectionChecker(i) for i in range(n)],
            tag=f"CHECKING REDIRECTION of {n} blocks [{self.__class__.__name__}]",
            parallelization=parallelization, n_workers=n_workers, **kwargs)
        series = pd.Series(results, dtype=bool)
        if false_only:
            return series[~series]
        if true_only:
            return series[series]
        return series

    # The name `blocks_redirected` had first.
    redirected_blocks = blocks_redirected

    def get_block_redirections(self,
                               parallelization: str | None = None,
                               n_workers: int | None = None,
                               journal=None,
                               redirected_only: bool = False,
                               **kwargs) -> pd.Series:
        """Each block's `Redirection`, or None, as a Series indexed by block (parallelized).

        Resolving one reads the journal its entries are in, unlike
        `blocks_redirected`. The stack reads it ONCE -- its blocks'
        journal, through `block(0)`, as `block_buildjournal` does -- and
        hands it to every block; a block of another anchor reads its own. A
        *journal* passed in is used for every block as it is.
        *redirected_only* drops the Nones.
        """
        n = self.n_blocks
        if n == 0:
            return pd.Series([], dtype=object)
        # Read only when BLOCK declares SPECIALIZATIONS: without them, a block not
        # redirected answers from its own hash directory, and one redirected from
        # its record -- neither needs the anchor's journal.
        shared = None
        if journal is not None or self._block_specializations_():
            try:
                shared = self._blocks_buildjournal_(journal)
            except FileNotFoundError:
                pass            # nothing to share: each block reads its own
        results = self._exec_over_blocks_(
            [self.DatablockRedirectionGetter(i) for i in range(n)], journal=shared,
            tag=f"RESOLVING REDIRECTION of {n} blocks [{self.__class__.__name__}]",
            parallelization=parallelization, n_workers=n_workers, **kwargs)
        series = pd.Series(results, dtype=object)
        if redirected_only:
            return series[series.notna()]
        return series

    def find_block_specializations(self,
                                   parallelization: str | None = None,
                                   n_workers: int | None = None,
                                   journal=None,
                                   found_only: bool = False,
                                   **kwargs) -> pd.Series:
        """The `Specialization` each block would install, or None, by block -- found, not installed (parallelized).

        Each block is formed with specializations off, so nothing is redirected
        or recorded: what this reports is what forming them normally WOULD do.
        The journal is read once, as `get_block_redirections` reads it.
        *found_only* drops the Nones.
        """
        n = self.n_blocks
        if n == 0:
            return pd.Series([], dtype=object)
        block_cls = self._block_class_()
        block_specs = self._block_specializations_()
        if not block_specs:
            series = pd.Series([None] * n, dtype=object)   # nothing declared: nothing to find
            return series[series.notna()] if found_only else series
        # Read only when BLOCK declares SPECIALIZATIONS: without them, a block not
        # redirected answers from its own hash directory, and one redirected from
        # its record -- neither needs the anchor's journal.
        shared = None
        if journal is not None or self._block_specializations_():
            try:
                shared = self._blocks_buildjournal_(journal)
            except FileNotFoundError:
                pass            # nothing to share: each block reads its own
        results = self._exec_over_blocks_(
            [self.DatablockSpecializationFinder(i) for i in range(n)], journal=shared,
            tag=f"FINDING SPECIALIZATIONS of {n} blocks [{self.__class__.__name__}]",
            parallelization=parallelization, n_workers=n_workers, **kwargs)
        series = pd.Series(results, dtype=object)
        if found_only:
            return series[series.notna()]
        return series

    def _install_block_specializations_(self,
                                        parallelization: str | None = None,
                                        n_workers: int | None = None,
                                        journal=None,
                                        validation: str | None = None,
                                        **kwargs):
        """Install, block by block, the specialization each resolves -- only when BLOCK declares any.

        Returns the installed `Specialization`s by block index, or None when
        there is nothing to install. Raises `InvalidBlocksError` when a block
        fails validate() -- see `_adopt_block_specializations_`.
        """
        if self.n_blocks == 0 or self._block_class_() is None or not self._block_specializations_():
            return None
        specializations, _, failed, _ = self._adopt_block_specializations_(
            parallelization=parallelization, n_workers=n_workers, journal=journal,
            validation=validation, **kwargs)
        if failed:
            raise InvalidBlocksError(self, list(failed), validation=self._validation_(validation), reasons=failed)
        return specializations

    def _refuse_one_path_for_two_blocks_(self, paths) -> None:
        """Raise when two of its blocks are filed at one path -- the same hash -- before either is built.

        A block is filed by its hash. Two blocks alike in everything their identity holds are one
        block, built and read at one path: a table whose tablets differ only in their tags -- once
        filed apart by them -- would read one tablet's data for both. Said here, with the indices.
        """
        first, twice = {}, []
        for i, p in enumerate(paths):
            if p in first:
                twice.append((first[p], i))
            else:
                first[p] = i
        if twice:
            raise ValueError(
                f"{self.anchorkeypath}: blocks {twice[:5]}{' ...' if len(twice) > 5 else ''} are filed at one "
                f"path each pair -- the same hash, nothing in their identity telling them apart -- and would "
                f"be built and read as one: give each block what tells it apart, its index say, in its spec")

    def _adopt_block_specializations_(self,
                                      parallelization: str | None = None,
                                      n_workers: int | None = None,
                                      journal=None,
                                      validation: str | None = None,
                                      **kwargs):
        """The blocks that are not valid adopt what their specializations resolve to: `(specializations, invalid, failed, paths)`.

        Which blocks need one is asked of the blocks themselves, by
        *validation* -- see `valid_blocks` -- never of the stack: a stack's own
        validity says nothing about its blocks when it is redirected, its
        topics then being an older build's. The journal is read only when some
        block is not valid, once, here, and handed to every callable.

        *specializations* is the installed `Specialization`s by block index,
        or None when BLOCK declares none or there is no journal to resolve
        against; *invalid* the indices of the blocks STILL not valid --
        unresolved, or adopted with topics left owed; *failed* those that fail
        validate(), which no build as it stands repairs, as `{index: why}` --
        see `DatablockSpecializationInstaller`; *paths*
        every block's path, when a full pass found them -- else None.
        """
        n = self.n_blocks
        if n == 0:
            return None, [], {}, []
        validation = self._validation_(validation)
        kind = self._block_kind_()
        item_label = 'tablets' if kind == 'TABLET' else 'blocks'

        valid, paths = self._check_blocks_(validation, parallelization=parallelization, n_workers=n_workers)
        invalid = list(valid[~valid].index)
        if invalid and paths:
            self._refuse_one_path_for_two_blocks_(paths)
        if not invalid:
            self.log.info(f"{self.anchorkeypath}: all {n} {item_label} already valid")
            return pd.Series([None] * n, dtype=object), [], {}, paths

        full = 'validate' if validation == 'validate' else 'valid'
        # use_block_specializations=False: no block of it adopts a past, so none is looked for -- no
        # journal handed out, no lookup per block; the invalid ones are classified and built.
        specs = (self._block_class_() is not None and getattr(self, 'use_block_specializations', None) is not False
                 and self._block_specializations_())
        self.log.info(f"{self.anchorkeypath}: {len(invalid)} of {n} {item_label} not valid"
                      + ("; looking for earlier builds of them to adopt, before computing any" if specs else ""))
        # The journal handed to the blocks: the caller's, or `_build_journal_`'s -- by
        # default `BY_HASH`, with which each block looks its own pasts up by hash,
        # in the workers. Reading the whole anchor journal here instead took 423 s
        # for DeepFeatureBag's 11,079 entries (2026-10-03), sent 72 MB to every
        # worker, and adopted nothing for new blocks. specialization_use_full_journal=True
        # brings it back, for blocks whose journals are not filed where read_hash looks.
        shared = (journal if journal is not None else self._build_journal_()) if specs else None
        install = shared is not None
        tag = (f"ATTEMPTING SPECIALIZATION of {len(invalid)} of {n} {item_label} [{self.__class__.__name__}]"
               if install else f"CLASSIFYING {len(invalid)} of {n} invalid {item_label} [{self.__class__.__name__}]")
        self.log.info(f"{self.anchorkeypath}: "
                      + (f"ATTEMPTING SPECIALIZATION of {len(invalid)} {item_label}: each looks for an earlier "
                         f"build of itself to adopt" if install else
                         f"classifying {len(invalid)} invalid {item_label}"))
        results = self._exec_over_blocks_(
            [self.DatablockSpecializationInstaller(i, validation=full, install=install) for i in invalid],
            journal=shared, tag=tag, parallelization=parallelization, n_workers=n_workers, **kwargs)

        specializations = [None] * n
        by_status = {}
        for i, (sp, status) in zip(invalid, results):
            specializations[i] = sp
            by_status.setdefault(status, []).append(i)
        still_invalid = by_status.get('owes', []) + by_status.get('unresolved', [])
        failed = {i: status for status in ('fails_validation', 'adoption_fails_validation')
                  for i in by_status.get(status, [])}
        adopted, owes, unresolved = (len(by_status.get(k, [])) for k in ('adopted', 'owes', 'unresolved'))
        fails = len(by_status.get('fails_validation', [])) + len(by_status.get('adoption_fails_validation', []))
        verdict = ("ALL ADOPTED" if adopted == len(invalid) else "NONE ADOPTED" if adopted == 0
                   else f"{adopted} OF {len(invalid)} ADOPTED")
        self.log.info(
            f"{self.anchorkeypath}: SPECIALIZATION {verdict} -- of {n} {item_label}: "
            f"{n - len(invalid) + len(by_status.get('valid', []))} ALREADY VALID, {adopted} ADOPTED, "
            f"{owes} ADOPTED BUT OWING, {unresolved} UNRESOLVED, {fails} FAILING VALIDATE(); "
            f"{owes + unresolved} TO BE COMPUTED"
        )
        if not still_invalid and not failed and paths is not None and self.valid():
            self._record_blocks_manifest_(paths)
        return (pd.Series(specializations, dtype=object) if install else None), still_invalid, failed, paths

    def validate_block(self, idx: int, **kwargs) -> bool:
        """Return whether the block at index *idx* validates."""
        if self.block(idx).validate(**kwargs):
            return True
        # The manifest vouches for every block: not for this one.
        self._forget_blocks_manifest_()
        return False

    def validate_blocks(self,
                        parallelization: str | None = None,
                        n_workers: int | None = None,
                        work_stealing: bool | None = None,
                        false_only: bool = False,
                        true_only: bool = False,
                        **kwargs) -> pd.Series:
        """Return a pandas Series of booleans, one per block, indicating validation result (parallelized)."""
        if false_only and true_only:
            raise ValueError("false_only and true_only are mutually exclusive")
        n = self.n_blocks
        if n == 0:
            return pd.Series([], dtype=bool)
        executor_cls = self._worker_executor_cls_(parallelization, n_workers)
        exec_kwargs = self._executor_kwargs_(
            tag=f"VALIDATING {n} blocks [{self.__class__.__name__}]",
            n_workers=n_workers,
            executor_cls=executor_cls,
            **({"work_stealing": work_stealing} if work_stealing is not None else {}),
        )
        executor = executor_cls(**exec_kwargs)
        checkers = [self.DatablockValidationChecker(i, **kwargs) for i in range(n)]
        results = executor.exec_callables(checkers, self)
        series = pd.Series(results, dtype=bool)
        if false_only:
            return series[~series]
        if true_only:
            return series[series]
        return series

    def find_blocks(self,
                    signature=None,
                    *patterns,
                    tag=None,
                    path=None,
                    parallelization: str | None = None,
                    n_workers: int | None = None,
                    work_stealing: bool | None = None,
                    **kwargs) -> list[int]:
        """Return a list of indices of all blocks matching signature, tag, and/or path pattern(s) (parallelized)."""
        executor_kw_names = {
            'executor_cls', 'worker_done_timeout_sec', 'result_idle_timeout_sec',
            'shuffle_callables',
            'start_method', 'multiprocessing_start_method', 'devices'
        }
        extra_filter_kwargs = {k: v for k, v in kwargs.items() if k not in executor_kw_names}
        clean_kwargs = {k: v for k, v in kwargs.items() if k in executor_kw_names}

        extra_sig_patterns = [f"{k}={v}" for k, v in extra_filter_kwargs.items()]
        sig_clauses = self._normalize_pattern_spec_(signature, *(list(patterns) + extra_sig_patterns))
        tag_clauses = self._normalize_pattern_spec_(tag)
        path_clauses = self._normalize_pattern_spec_(path)

        if not sig_clauses and not tag_clauses and not path_clauses:
            return []

        n = self.n_blocks
        if n == 0:
            return []

        executor_cls = self._worker_executor_cls_(parallelization, n_workers)
        exec_kwargs = self._executor_kwargs_(
            tag=f"FINDING BLOCKS matching sig={sig_clauses} tag={tag_clauses} path={path_clauses} in {n} blocks [{self.__class__.__name__}]",
            n_workers=n_workers,
            executor_cls=executor_cls,
            **({"work_stealing": work_stealing} if work_stealing is not None else {}),
            **clean_kwargs,
        )
        executor = executor_cls(**exec_kwargs)
        matchers = [
            self.DatablockSignatureMatcher(
                i,
                signature_clauses=sig_clauses if sig_clauses else None,
                tag_clauses=tag_clauses if tag_clauses else None,
                path_clauses=path_clauses if path_clauses else None,
            )
            for i in range(n)
        ]
        results = executor.exec_callables(matchers, self)
        return [i for i, matched in enumerate(results) if matched]

    def UNSAFE_clear_block(self, idx: int, *topics, OVERRIDE: bool = False, clear_dirpath: bool = False):
        """Clear a single child block's data.

        Parameters
        ----------
        idx : int
            Index of the block to clear.
        *topics : str
            Forwarded to the block's `UNSAFE_clear()`.
        OVERRIDE : bool
            If `True`, skip the interactive confirmation.
        clear_dirpath : bool
            Forwarded to the block's `UNSAFE_clear()`.
        """
        if not UNSAFE_allowed("UNSAFE_clear_block", OVERRIDE=OVERRIDE):
            return self.block(idx)
        # The manifest vouches for every block: not for this one any more.
        self._forget_blocks_manifest_()
        blk = self.block(idx)
        return UNSAFE_clear_block_callable(blk, topics, clear_dirpath, stack=self, idx=idx)

    def UNSAFE_clear_blocks(self, *topics, indices=None, clear_done: bool = True, OVERRIDE: bool = False, clear_dirpath: bool = False, callable=UNSAFE_clear_block_callable):
        """Clear block data, parallelized using the stack's builder settings.

        The interactive UNSAFE confirmation prompt is shown **once** at the
        stack level.  Individual `block.UNSAFE_clear()` calls are invoked
        with `OVERRIDE=True` so they do not re-prompt.

        Parameters
        ----------
        *topics : str
            Forwarded to each block's `UNSAFE_clear()`.
        indices : sequence of int, optional
            If provided, only clear the blocks at these indices. If None,
            clears all blocks in the stack.
        clear_done : bool, default True
            If True and the stack has a 'done' topic that is valid, clear it
            so subsequent builds will rebuild the cleared blocks.
        OVERRIDE : bool
            If `True`, skip the interactive confirmation.
        clear_dirpath : bool
            Forwarded to each block's `UNSAFE_clear()`.
        callable : callable, default UNSAFE_clear_block_callable
            Callable invoked per block to execute the clear operation.
        """
        if not UNSAFE_allowed("UNSAFE_clear_blocks", OVERRIDE=OVERRIDE):
            return self
        # They may leave a block invalid: nothing vouches for the blocks until they are asked again.
        self._forget_blocks_manifest_()

        if indices is not None:
            idx_list = [int(i) for i in indices]
            block_list = [self.block(i) for i in idx_list]
            callables = [functools.partial(callable, blk, topics, clear_dirpath, stack=self, idx=i) for i, blk in zip(idx_list, block_list)]
        else:
            block_list = self.blocks()
            callables = [functools.partial(callable, blk, topics, clear_dirpath, stack=self, idx=idx) for idx, blk in enumerate(block_list)]

        self.log.info(
            f"UNSAFE_clear_blocks: clearing {len(block_list)} blocks, "
            f"executor={self.executor_cls.__name__}, n_workers={self.n_workers}"
        )
        self.write_journal_entry(event="UNSAFE_clear_blocks:begin")

        tag = f"CLEARING {len(block_list)} blocks [{self.__class__.__name__}, n_workers={self.n_workers}]"
        executor = self.executor_cls(**self._executor_kwargs_(tag=tag))

        executor.exec_callables(callables)

        if clear_done and getattr(self, 'has_topics', lambda: False)() and 'done' in self.topics() and self.valid_topic('done'):
            self.UNSAFE_clear('done', OVERRIDE=True)

        self.log.info(f"UNSAFE_clear_blocks complete: {self.__class__.__name__}")
        self.write_journal_entry(event="UNSAFE_clear_blocks:end")
        return self

    def UNSAFE_clear_block_redirections(self,
                                        *,
                                        OVERRIDE: bool = False,
                                        parallelization: str | None = None,
                                        n_workers: int | None = None,
                                        **kwargs) -> pd.Series:
        """Every block's `UNSAFE_clear_redirection`, parallelized; which ones had one, by block.

        Asks once, here, rather than once per block. No data is touched.
        """
        if not UNSAFE_allowed("UNSAFE_clear_block_redirections", OVERRIDE=OVERRIDE):
            return pd.Series([], dtype=bool)
        # They may leave a block invalid: nothing vouches for the blocks until they are asked again.
        self._forget_blocks_manifest_()
        n = self.n_blocks
        if n == 0:
            return pd.Series([], dtype=bool)
        self.write_journal_entry(event="UNSAFE_clear_block_redirections:begin")
        results = self._exec_over_blocks_(
            [self.DatablockRedirectionClearer(i) for i in range(n)],
            tag=f"CLEARING REDIRECTION of {n} blocks [{self.__class__.__name__}]",
            parallelization=parallelization, n_workers=n_workers, **kwargs)
        cleared = pd.Series(results, dtype=bool)
        self.__dict__.pop('block_redirections', None)
        self.write_journal_entry(event="UNSAFE_clear_block_redirections:end",
                                 note=f"{int(cleared.sum())}/{n}")
        return cleared

    def UNSAFE_copy_blocks_from(self, anchorkeypath_callable, *, OVERRIDE: bool = False, overwrite: bool = False, topicpaths=None, validate: bool = True, always_copy_whole_dirpath: bool = False, callable=UNSAFE_copy_block_from_callable):
        """Copy each block's data from a per-block anchor path, parallelized using the stack's builder settings.

        Parameters
        ----------
        anchorkeypath_callable : callable
            Called as `anchorkeypath_callable(block)` for each block to obtain
            the `anchorkeypath` forwarded to that block's `UNSAFE_copy_from()`.
        OVERRIDE : bool
            If `True`, skip the interactive confirmation.
        overwrite, topicpaths, validate, always_copy_whole_dirpath :
            Forwarded to each block's `UNSAFE_copy_from()`.
        callable : callable, default UNSAFE_copy_block_from_callable
            Callable invoked per block to execute the copy operation.
        """
        if not UNSAFE_allowed("UNSAFE_copy_blocks_from", OVERRIDE=OVERRIDE):
            return self
        # They may leave a block invalid: nothing vouches for the blocks until they are asked again.
        self._forget_blocks_manifest_()

        block_list = self.blocks()
        work_stealing_state = self._worker_work_stealing_()
        self.log.info(
            f"UNSAFE_copy_blocks_from: copying {len(block_list)} blocks, "
            f"executor={self.executor_cls.__name__}, n_workers={self.n_workers}, work_stealing={work_stealing_state}"
        )
        self.write_journal_entry(event="UNSAFE_copy_blocks_from:begin")

        blocks_iter = tqdm.tqdm(block_list, desc="UNSAFE_copy_blocks_from", unit="block", disable=not self.log_volume.info)
        callables = [
            functools.partial(callable, blk, anchorkeypath_callable(blk), overwrite, topicpaths, validate, always_copy_whole_dirpath)
            for blk in blocks_iter
        ]

        tag = f"COPYING {len(block_list)} blocks [{self.__class__.__name__}, n_workers={self.n_workers}]"
        executor = self.executor_cls(**self._executor_kwargs_(tag=tag))
        executor.exec_callables(callables)

        self.log.info(f"UNSAFE_copy_blocks_from complete: {self.__class__.__name__}")
        self.write_journal_entry(event="UNSAFE_copy_blocks_from:end")
        return self

    def UNSAFE_redirect_blocks(self, *, redirector: Callable = None, filter: dict = {}, validate: bool = False, OVERRIDE: bool = False, parallelization=None, n_workers=None):
        """Redirect each child block in the stack using redirector(block, stack, idx, journal=journal) callable.

        Parameters
        ----------
        redirector : Callable
            Callable with signature `redirector(block, stack, idx, journal=journal) -> dict | None`.
            Returns kwargs for `block.UNSAFE_redirect(**target)`, or None/empty if not redirecting.
        filter : dict, default {}
            Column filter kwargs passed to `buildjournal()` when reading the child block's journal.
        validate : bool, default False
            If True, validates each block after redirection and considers invalid blocks as failures.
        OVERRIDE : bool, default False
            Must be True to allow unsafe redirection.
        parallelization : str, optional
            CallableExecutor to use. Defaults to the stack's *worker_parallelization*, else *parallelization*.
        n_workers : int, optional
            Worker count for parallel redirection and journal scanning.

        Returns
        -------
        list
            What each block's `UNSAFE_redirect` returned, in block order:
            a `(Redirection, Validation)` pair under `dry_run, dry_validate`,
            a bare `Datablock.Redirection` under `dry_run` alone, True
            when a redirection was installed and False when it was refused, and
            None where the redirector declined a block entirely.
        """
        allowed = UNSAFE_allowed("UNSAFE_redirect_blocks", OVERRIDE=OVERRIDE)
        if redirector is None:
            raise ValueError("UNSAFE_redirect_blocks requires a redirector callable")
        block_list = self.blocks()
        total = len(block_list)
        if not allowed:
            return 0, total
        # They may leave a block invalid: nothing vouches for the blocks until they are asked again.
        self._forget_blocks_manifest_()

        par = parallelization if parallelization is not None else self._worker_parallelization_()
        nw = n_workers if n_workers is not None else getattr(self, 'n_workers', 1)
        self.log.info(
            f"UNSAFE_redirect_blocks: redirecting {total} blocks, "
            f"parallelization={par}, n_workers={nw}"
        )
        self.write_journal_entry(event="UNSAFE_redirect_blocks:begin")

        try:
            blk0 = block_list[0] if total > 0 else None
            journal = blk0.buildjournal(n_workers=nw, **(filter or {})) if blk0 is not None else None
        except Exception as e:
            self.log.detailed(f"UNSAFE_redirect_blocks: buildjournal() lookup: {e}")
            journal = None

        tag = f"REDIRECTING {total} blocks [{self.__class__.__name__}, n_workers={nw}]"
        executor = callable_executor(par, n_workers=nw, tag=tag)

        callables = [functools.partial(_UNSAFE_redirect_block_callable_, redirector, blk, self, idx, journal=journal, validate=validate) for idx, blk in enumerate(block_list)]
        results = list(executor.exec_callables(callables) or [])

        successes = sum(1 for r in results if _redirect_succeeded_(r))

        self.log.info(f"UNSAFE_redirect_blocks complete: {self.__class__.__name__} ({successes}/{total} succeeded)")
        self.write_journal_entry(event="UNSAFE_redirect_blocks:end", note=f"{successes}/{total}")
        return results

    # 3. Accessors ---------------------------------------------------------

    @property
    def executor_cls(self):
        """The executor class of the passes off the devices: *worker_parallelization*, else *parallelization*.

        Implemented as a property (not set in __init__) so that objects
        reconstructed via deepcopy / __setstate__ — which bypass __init__ —
        still return the correct class.
        """
        return self._executor_class_(self._worker_parallelization_(),
                                     'worker_parallelization' if getattr(self, 'worker_parallelization', None)
                                     else 'parallelization')

    @property
    def n_blocks(self) -> int:
        """Return the number of blocks.

        Subclasses **must** override this property.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement n_blocks"
        )

    @functools.cached_property
    def block_redirections(self) -> pd.Series:
        """`get_block_redirections` with its defaults, resolved once."""
        return self.get_block_redirections()

    # 4. Helpers -----------------------------------------------------------

    @classmethod
    def _get_executors_(cls):
        """Lazily resolve executor classes (defined in databits)."""
        if not hasattr(cls, '_executors_cache'):
            cls._executors_cache = {
                "inline":                InlineCallableExecutor,
                "multithreading":        MultithreadingCallableExecutor,
                "multiprocessing":       MultiprocessingCallableExecutor,
                "ray":                   RayCallableExecutor,
                "torch_multithreading":  TorchMultithreadingCallableExecutor,
                "torch_multiprocessing": TorchMultiprocessingCallableExecutor,
            }
        return cls._executors_cache

    @staticmethod
    def _normalize_pattern_spec_(spec, *extra_patterns) -> list[tuple]:
        """Normalize pattern spec into list of tuples: OR of ANDs.

        - single string/pattern: `[(pattern,)]`
        - tuple: `[(p1, p2, ...)]` (ANDed)
        - list of strings: `[(s1,), (s2,), ...]` (ORed)
        - list of tuples: `[(p1, p2), (p3, p4)]` (OR of ANDs)
        - spec + extra_patterns: `[(spec, *extra_patterns)]` (ANDed)
        """
        if spec is None and not extra_patterns:
            return []

        if extra_patterns:
            first = [spec] if spec is not None else []
            return [tuple(first + list(extra_patterns))]

        if isinstance(spec, list):
            clauses = []
            for item in spec:
                if isinstance(item, tuple):
                    clauses.append(item)
                elif isinstance(item, list):
                    clauses.append(tuple(item))
                else:
                    clauses.append((item,))
            return clauses
        elif isinstance(spec, tuple):
            return [spec]
        else:
            return [(spec,)]

    @staticmethod
    def _match_single_sig_pattern_(sig: str, p) -> bool:
        if isinstance(p, str):
            if p in sig:
                return True
            # Try key=value or key: value fuzzy match in dict/kwargs representations
            if '=' in p:
                k, v = p.split('=', 1)
                k, v = k.strip(), v.strip().strip("'\"")
                pattern_re = rf"['\"]?{re.escape(k)}['\"]?\s*[:=]\s*['\"]?[^,;)\n]*?{re.escape(v)}"
                if re.search(pattern_re, sig):
                    return True
            elif ':' in p:
                k, v = p.split(':', 1)
                k, v = k.strip(), v.strip().strip("'\"")
                pattern_re = rf"['\"]?{re.escape(k)}['\"]?\s*[:=]\s*['\"]?[^,;)\n]*?{re.escape(v)}"
                if re.search(pattern_re, sig):
                    return True
            try:
                if re.search(p, sig):
                    return True
            except re.error:
                pass
            return False
        elif isinstance(p, re.Pattern):
            return bool(p.search(sig))
        elif callable(p):
            return bool(p(sig))
        else:
            return str(p) in sig

    @classmethod
    def _matches_sig_clauses_(cls, sig: str, clauses: list[tuple]) -> bool:
        if not clauses:
            return True
        for clause in clauses:
            if all(cls._match_single_sig_pattern_(sig, p) for p in clause):
                return True
        return False

    @staticmethod
    def _match_single_tag_pattern_(text: str | None, p) -> bool:
        if text is None:
            return False
        if isinstance(p, str):
            if p in text:
                return True
            if '=' in p:
                k, v = p.split('=', 1)
                k, v = k.strip(), v.strip().strip("'\"")
                pattern_re = rf"['\"]?{re.escape(k)}['\"]?\s*[:=]\s*['\"]?[^,;)\n]*?{re.escape(v)}"
                if re.search(pattern_re, text):
                    return True
            elif ':' in p:
                k, v = p.split(':', 1)
                k, v = k.strip(), v.strip().strip("'\"")
                pattern_re = rf"['\"]?{re.escape(k)}['\"]?\s*[:=]\s*['\"]?[^,;)\n]*?{re.escape(v)}"
                if re.search(pattern_re, text):
                    return True
            try:
                if re.search(p, text):
                    return True
            except re.error:
                pass
            return False
        elif isinstance(p, re.Pattern):
            return bool(p.search(text))
        elif callable(p):
            return bool(p(text))
        else:
            return str(p) in text

    @classmethod
    def _matches_tag_clauses_(cls, tag: str | None, clauses: list[tuple]) -> bool:
        if not clauses:
            return True
        if tag is None:
            return False
        for clause in clauses:
            if all(cls._match_single_tag_pattern_(tag, p) for p in clause):
                return True
        return False

    @classmethod
    def _collect_path_strings_(cls, val, out: list[str]):
        if isinstance(val, str):
            out.append(val)
        elif isinstance(val, dict):
            for v in val.values():
                cls._collect_path_strings_(v, out)
        elif isinstance(val, (list, tuple, set)):
            for v in val:
                cls._collect_path_strings_(v, out)

    @classmethod
    def _get_block_paths_(cls, blk) -> list[str]:
        """Extract all path strings for a block."""
        paths_list = []
        try:
            p = blk.paths()
            cls._collect_path_strings_(p, paths_list)
        except Exception:
            pass
        if hasattr(blk, 'anchorkeypath'):
            try:
                akp = blk.anchorkeypath
                if akp and akp not in paths_list:
                    paths_list.append(akp)
            except Exception:
                pass
        return paths_list

    @classmethod
    def _matches_path_clauses_(cls, block_paths: list[str], clauses: list[tuple]) -> bool:
        if not clauses:
            return True
        if not block_paths:
            return False
        for clause in clauses:
            if all(any(cls._match_single_tag_pattern_(path_str, p) for path_str in block_paths) for p in clause):
                return True
        return False

    def _build_executor_(self, tag: str):
        """The executor that BUILDS this stack's blocks -- not the one that checks or adopts them.

        Without *devices*, that of every other pass: *worker_parallelization*.
        With them, *device_parallelization* and *device_work_stealing*, at
        *n_workers*; both fall back to the stack's own, *parallelization* and
        *work_stealing*. A stack whose device build is shaped otherwise
        overrides it: `Featuretable` queues its feature evaluations off its
        devices, one worker per device.
        """
        if getattr(self, 'devices', None) is None:
            return self.executor_cls(**self._executor_kwargs_(tag=tag))
        cls = self._executor_class_(self._device_parallelization_(), 'device_parallelization')
        return cls(**self._device_executor_kwargs_(tag=tag, executor_cls=cls))

    def _device_parallelization_(self) -> str | None:
        """What the build on *devices* runs on: *device_parallelization*, else *parallelization* -- None when neither."""
        return getattr(self, 'device_parallelization', None) or getattr(self, 'parallelization', None)

    def _worker_work_stealing_(self) -> bool:
        """Whether the passes off the devices steal work: *worker_work_stealing*, else *work_stealing*."""
        stealing = getattr(self, 'worker_work_stealing', None)
        return bool(getattr(self, 'work_stealing', False) if stealing is None else stealing)

    def _device_work_stealing_(self) -> bool:
        """Whether the build on *devices* steals work: *device_work_stealing*, else *work_stealing*."""
        stealing = getattr(self, 'device_work_stealing', None)
        return bool(getattr(self, 'work_stealing', False) if stealing is None else stealing)

    def _device_executor_kwargs_(self, **kwargs) -> dict:
        """`_executor_kwargs_`, with the device build's work stealing in place of the stack's."""
        executor_kwargs = self._executor_kwargs_(**kwargs)
        executor_kwargs.pop('work_stealing', None)
        if self._device_work_stealing_():
            executor_kwargs['work_stealing'] = True
        return executor_kwargs

    def _worker_executor_cls_(self, parallelization: str | None = None, n_workers: int | None = None):
        """The executor class of a pass off the devices: *parallelization* if the pass is given one.

        Given only *n_workers*, threads (none: inline); given neither, the
        stack's -- `executor_cls`.
        """
        if parallelization is not None:
            return self._executor_class_(parallelization)
        if n_workers is not None:
            return self._executor_class_('multithreading' if n_workers > 0 else 'inline')
        return self.executor_cls

    @classmethod
    def _executor_class_(cls, parallelization: str | None, name: str = 'parallelization'):
        """The executor class *parallelization* names -- None: inline -- refusing, as *name*, one it does not."""
        executors = cls._get_executors_()
        key = (parallelization or 'inline').lower()
        if key not in executors:
            raise ValueError(f"Unknown {name} {parallelization!r}. Choose from {list(executors)}")
        return executors[key]

    def _executor_kwargs_(self, tag: str | None = None, n_workers: int | None = None, executor_cls=None, **kwargs) -> dict:
        nw = n_workers if n_workers is not None else getattr(self, 'n_workers', 1)
        cls = executor_cls or self.executor_cls
        executor_kwargs = dict(
            n_workers=nw,
            tag=tag or f"EXECUTING [{self.__class__.__name__}]",
        )
        if hasattr(self, 'worker_done_timeout_sec') and self.worker_done_timeout_sec is not None:
            executor_kwargs['worker_done_timeout_sec'] = self.worker_done_timeout_sec
        if getattr(self, 'result_idle_timeout_sec', None) is not None:
            executor_kwargs['result_idle_timeout_sec'] = self.result_idle_timeout_sec
        if hasattr(self, 'shuffle_callables') and self.shuffle_callables:
            executor_kwargs['shuffle_callables'] = self.shuffle_callables
        if (hasattr(self, 'multiprocessing_start_method')
                and self.multiprocessing_start_method is not None
                and issubclass(cls, MultiprocessingCallableExecutor)):
            executor_kwargs['start_method'] = self.multiprocessing_start_method
        if getattr(self, 'devices', None) is not None:
            executor_kwargs['devices'] = self.devices
        if self._worker_work_stealing_():
            executor_kwargs['work_stealing'] = True
        executor_kwargs.update(kwargs)
        return executor_kwargs

    @classmethod
    def _check_validation_(cls, validation: str) -> str:
        if validation not in cls.VALIDATIONS:
            raise ValueError(f"validation must be one of {cls.VALIDATIONS}, got {validation!r}")
        return validation

    def _validation_(self, validation: str | None = None) -> str:
        """The validation in force: *validation* when given, else this stack's -- see `valid_blocks`."""
        if validation is not None:
            return self._check_validation_(validation)
        return getattr(self, 'validation', None) or self.VALIDATION

    def _blocks_manifest_path_(self) -> str:
        """Where the record of this stack's valid blocks is: in its OWN directory, never redirected."""
        return os.path.join(self.anchorkeypath, '.blocks', 'manifest')

    def _read_blocks_manifest_(self) -> list[str] | None:
        """The block paths the manifest records, by index -- or None when there is none."""
        path = self._blocks_manifest_path_()
        try:
            if not self.fs.exists(path):
                return None
            with self.fs.open(path, 'r') as f:
                lines = f.read().splitlines()
        except Exception as e:
            self.log.warning(f"{self.anchorkeypath}: cannot read the blocks' manifest {path}: {e}")
            return None
        if not lines or not lines[0].startswith('n_blocks='):
            self.log.warning(f"{self.anchorkeypath}: the blocks' manifest {path} is malformed; ignoring it")
            return None
        paths = lines[1:]
        if len(paths) != int(lines[0].removeprefix('n_blocks=')):
            self.log.warning(f"{self.anchorkeypath}: the blocks' manifest {path} is truncated; ignoring it")
            return None
        return paths

    def _record_blocks_manifest_(self, paths: list[str]):
        """Record that every block is valid, and the path each one has: after a full pass over them, only."""
        path = self._blocks_manifest_path_()
        try:
            ensure_path(os.path.dirname(path), storage_options=self.storage_options)
            with self.fs.open(path, 'w') as f:
                f.write(f"n_blocks={len(paths)}\n" + "".join(f"{p}\n" for p in paths))
            self.__dict__['_blocks_cross_checked_cache'] = True
            self.log.verbose(f"{self.anchorkeypath}: recorded the manifest of {len(paths)} valid blocks")
        except Exception as e:
            self.log.warning(f"{self.anchorkeypath}: could not record the blocks' manifest at {path}: {e}")

    def _forget_blocks_manifest_(self):
        """Stop vouching for the blocks: something may have made one of them invalid."""
        self.__dict__['_blocks_cross_checked_cache'] = False
        try:
            path = self._blocks_manifest_path_()
            if self.fs.exists(path):
                self.fs.rm(path)
        except Exception as e:
            self.log.warning(f"{self.anchorkeypath}: could not remove the blocks' manifest: {e}")

    def _blocks_cross_checked_(self) -> bool:
        """Whether the manifest vouches for every block, cross-checked against the blocks as they are now.

        The manifest was recorded after a full pass found every block valid,
        with the path each had. Block 0, and `cross_check_blocks - 1` others
        drawn at random, are formed and their paths compared with it: whatever
        moves blocks to identities of their own -- BLOCK renamed, its TOPICS or
        VERSION changed, blocks reordered -- shows as a mismatch, and the
        manifest vouches for nothing. What it cannot see is data removed
        behind the stack's back: `validation='valid'` asks every block.
        Once per instance.
        """
        if '_blocks_cross_checked_cache' not in self.__dict__:
            self.__dict__['_blocks_cross_checked_cache'] = self._cross_check_blocks_()
        return self.__dict__['_blocks_cross_checked_cache']

    def _cross_check_blocks_(self) -> bool:
        recorded = self._read_blocks_manifest_()
        if recorded is None:
            return False
        n = self.n_blocks
        if len(recorded) != n:
            self.log.warning(f"{self.anchorkeypath}: the manifest records {len(recorded)} blocks, "
                             f"but there are {n} now; it vouches for nothing")
            return False
        if n == 0:
            return True
        k = getattr(self, 'cross_check_blocks', None) or self.CROSS_CHECK_BLOCKS
        seed = getattr(self, 'cross_check_seed', None)
        sample = [0] + sorted(random.Random(seed).sample(range(1, n), min(k - 1, n - 1)))
        self.log.verbose(f"{self.anchorkeypath}: cross-checking blocks {sample} of {n} against the manifest")
        for i in sample:
            current = self.block(i).anchorkeypath
            if current.rstrip('/') != recorded[i].rstrip('/'):
                self.log.warning(
                    f"{self.anchorkeypath}: the manifest records block {i} as {recorded[i]!r}, but it "
                    f"is {current!r} now; the manifest vouches for nothing, and every block is asked"
                )
                return False
        return True

    def _block_class_(self):
        """The class this stack's blocks are: its BLOCK, or None when it declares none."""
        return getattr(self, 'BLOCK', None)

    def _build_tag_(self, n: int) -> str:
        """What the progress of building *n* blocks is labelled: a stack names its stage by overriding it."""
        return f"EXECUTING {n} callables [{self.__class__.__name__}]"

    def _block_specializations_(self):
        """The specializations for this stack's blocks: from instance attributes, or the BLOCK class."""
        specs = getattr(self, 'BLOCK_SPECIALIZATIONS', None) or getattr(self, 'BLOCK_SPECIALIZATION', None)
        if specs is None:
            specs = getattr(self, 'TABLET_SPECIALIZATIONS', None) or getattr(self, 'TABLET_SPECIALIZATION', None)
        if specs is not None:
            block_cls = self._block_class_()
            spec_cls = getattr(block_cls, 'Specialization', Datablock.Specialization) if block_cls else Datablock.Specialization
            if isinstance(specs, str):
                records = self._specialization_records_(specs)
                return [spec_cls.from_record(r) for r in (records or [])]
            if isinstance(specs, (Datablock.Specialization, dict)):
                specs = [specs]
            else:
                specs = list(specs)
            return [spec_cls.from_record(sp) if isinstance(sp, dict) else sp for sp in specs]
        block_cls = self._block_class_()
        return getattr(block_cls, 'SPECIALIZATIONS', None) or []

    def _block_kind_(self) -> str:
        """'TABLET' if this stack or its table declares TABLET, else 'BLOCK'."""
        if getattr(self, 'TABLET', None) is not None:
            return 'TABLET'
        table = getattr(getattr(self, 'var', None), 'partition', None)
        table = getattr(table, 'datatable', None)
        if table is not None and getattr(table, 'TABLET', None) is not None:
            return 'TABLET'
        return 'BLOCK'

    def _blocks_buildjournal_(self, journal=None, **kwargs) -> BuildJournalFrame:
        """The build journal of this stack's blocks' anchor: read once, for all of them, as one frame.

        Its `read_anchor` and `read_datalake` say whose it is: handed to the
        workers forming the blocks, it is what a block of that anchor in that
        datalake resolves against, and any other block -- a tablet's upstream --
        reads its own (`forming_with_journal`). *journal*, given, is used rather
        than read: a frame, or `BY_HASH`, as an empty frame with `by_hash`.

        Read from `BLOCK` when the stack declares one: the class's anchor under
        `_blocks_datalake_()` -- the blocks are taken to share it -- with no block
        formed at all. Otherwise from `block(0)`, formed only to say where its
        journal is: uncached, and with specializations off, since forming it
        normally can install one and record it. Raises FileNotFoundError when
        nothing was ever journalled there.
        """
        block_cls = self._block_class_()
        kind = self._block_kind_()
        if journal is not None:
            if isinstance(journal, (dict, list, tuple)):
                raise TypeError(
                    f"{type(self).__name__}: a stack hands its blocks one journal frame, not a "
                    f"{type(journal).__name__}; give each block its own, or the frame of their anchor")
            anchor = block_cls.anchor if block_cls is not None else None
            if journal is BY_HASH:
                return BuildJournalFrame(None, unnormalized=True, parse_datetimes=False,
                                         read_anchor=anchor, read_datalake=self._blocks_datalake_(), by_hash=True)
            if getattr(journal, 'read_anchor', None) is not None:
                return journal
            frame = (journal if isinstance(journal, BuildJournalFrame) else BuildJournalFrame(journal)).copy(deep=False)
            frame.read_anchor, frame.read_datalake = anchor, self._blocks_datalake_()
            return frame
        if block_cls is not None:
            anchor, lake = block_cls.anchor, self._blocks_datalake_()
            # And every other anchor BLOCK's specializations look in: a renamed
            # class's old journal, read here once rather than by every block.
            block_specs = self._block_specializations_()
            others = [a for a in dict.fromkeys(
                sp.anchor for sp in block_specs
                if sp.anchor is not SAME) if a != anchor]
            frames = []
            for a in [anchor] + others:
                try:
                    read_kwargs = dict(kwargs)
                    read_kwargs.setdefault('desc', f"Reading {a} ({kind}) journal files")
                    # The user waits on this read; it shows, and it reads with the stack's workers.
                    read_kwargs.setdefault('progress', True)
                    read_kwargs.setdefault('n_workers', max(8, getattr(self, 'n_workers', 1) or 1))
                    frames.append(BuildJournal.read(a, datalake=lake, storage_options=self.storage_options,
                                                   log=self.log, **read_kwargs))
                except FileNotFoundError:
                    if a == anchor and not others:
                        raise
            if not frames:
                raise FileNotFoundError(f"no journal under {[anchor] + others!r} in {lake!r}")
            journal = frames[0] if len(frames) == 1 else BuildJournalFrame(
                pd.concat(frames), storage_options=self.storage_options)
            journal = journal.copy(deep=False)
            journal.read_anchor, journal.read_datalake = anchor, lake
            return journal
        first = self._form_block_(0, use_specializations=False)
        journal = first.buildjournal(**kwargs).copy(deep=False)
        journal.read_anchor, journal.read_datalake = first.anchor, first.datalake
        return journal

    def _build_journal_(self):
        """The journal a build hands its callables -- `_blocks_buildjournal_` -- or None.

        Read only when there is something to resolve against it -- a BLOCK that
        declares SPECIALIZATIONS -- and once, here in the parent.

        By default nothing is read: the blocks get `BY_HASH`, and each looks its
        own pasts up by hash, in the workers. With
        `specialization_use_full_journal=True` the whole journal is read here.
        """
        # Read once per build(): the blocks' adoption and the building of the
        # rest are both this build's -- see build() -- and share the one read.
        building = self.__dict__.get('__build_journal__', ABSENT)
        if building is not ABSENT:
            return building
        block_cls = self._block_class_()
        block_specs = self._block_specializations_()
        if block_cls is None or not block_specs:
            return None
        kind = self._block_kind_()
        item_label = 'tablets' if kind == 'TABLET' else 'blocks'
        n_items = getattr(self, 'n_tablets', self.n_blocks)

        anchor = block_cls.anchor
        if not getattr(self, 'specialization_use_full_journal', False):
            self.log.info(f"{self.anchorkeypath}: its {item_label} look up earlier builds of themselves by hash")
            journal = self._blocks_buildjournal_(BY_HASH)
            if self.__dict__.get('__building__'):
                self.__dict__['__build_journal__'] = journal
            return journal
        self.log.info(f"{self.anchorkeypath}: reading the {anchor} journal, to find earlier builds its "
                      f"{item_label} can adopt -- once for the whole build; over many blocks this takes minutes")
        started = time.time()
        try:
            journal = self._blocks_buildjournal_()
        except FileNotFoundError:
            self.log.info(f"{self.anchorkeypath}: no {anchor} journal: nothing to adopt")
            return None
        self.log.info(f"{self.anchorkeypath}: read the {journal.read_anchor} journal, {len(journal)} entries, "
                      f"in {time.time() - started:.0f} s")
        if self.__dict__.get('__building__'):
            self.__dict__['__build_journal__'] = journal
        return journal

    def _with_build_journal_(self, callables, callable_kwargs):
        """*callable_kwargs*, with the build's journal -- when the callables take one.

        A ctx kwarg, so the executor sends it once per worker, not once per
        callable. Only to callables whose `__call__` accepts `journal=`: a
        BlockMaker subclass written before it did would be handed an argument
        it cannot take.
        """
        if not callables or 'journal' in callable_kwargs:
            return callable_kwargs
        try:
            params = inspect.signature(type(callables[0]).__call__).parameters
        except (TypeError, ValueError):
            return callable_kwargs
        takes = 'journal' in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if not takes:
            return callable_kwargs
        journal = self._build_journal_()
        return callable_kwargs if journal is None else {**callable_kwargs, 'journal': journal}

    def _blocks_datalake_(self):
        """Where this stack's blocks are stored: its own datalake -- a MappedDatatable's whole tablets are its table's."""
        return self.datalake

    @contextlib.contextmanager
    def _block_specializations_in_force_(self, use_specializations='stack'):
        """This stack's `use_block_specializations` in force while a block is formed -- see `_form_block_`.

        Wherever a block of it is formed: `_form_block_`, and the makers that
        form and build blocks in the stack's workers, which call `__block__`
        themselves -- and so, without it, formed every block with its own
        setting, whatever the stack's said.
        """
        wanted = (getattr(self, 'use_block_specializations', None)
                  if use_specializations == 'stack' else use_specializations)
        stack = getattr(_BLOCK_SPECIALIZATIONS, 'stack', None)
        if stack is None:
            stack = _BLOCK_SPECIALIZATIONS.stack = []
        stack.append(_OWN_SETTING if wanted is None else wanted)
        try:
            yield
        finally:
            stack.pop()

    def _form_block_(self, idx: int, *, use_specializations='stack'):
        """Block *idx*, formed and adopted -- uncached; `block` caches it.

        Formed with `use_specializations` as this stack's
        `use_block_specializations` says, unless the call names one: forming
        is inside `__block__`, which is the subclass's, so the setting has to
        be in force while it runs, for the block's build to use it later. A
        block's own `use_specializations=` wins over it.
        """
        with self._block_specializations_in_force_(use_specializations):
            try:
                s = self.__block__(idx)
            except NotImplementedError:
                if self.__class__.blocks is not Datastack.blocks:
                    blist = self.blocks()
                    if 0 <= idx < len(blist):
                        s = blist[idx]
                    else:
                        raise IndexError(f"Block index {idx} out of range for {self.__class__.__name__} with {len(blist)} blocks")
                else:
                    raise
            s = self._adopt_(s, keyby=True)
        declared = self._block_class_()
        if declared is not None and not isinstance(s, declared):
            raise TypeError(
                f"{self.__class__.__name__}.block({idx}) is a {type(s).__name__}, "
                f"not the {declared.__name__} its BLOCK declares"
            )
        return s

    def _exec_over_blocks_(self, callables, *, tag, parallelization=None, n_workers=None, journal=None, **kwargs):
        """Run one callable per block under this stack's executor -- chosen as `valid_blocks` chooses it."""
        executor_cls = self._worker_executor_cls_(parallelization, n_workers)
        executor = executor_cls(**self._executor_kwargs_(
            tag=tag, n_workers=n_workers, executor_cls=executor_cls, **kwargs))
        # The journal as a ctx kwarg: sent once per worker, not with each callable.
        ctx = {} if journal is None else {'journal': journal}
        return executor.exec_callables(callables, self, **ctx)


def _redirect_succeeded_(result) -> bool:
    """Whether one block's `UNSAFE_redirect` result counts as a success.

    True is an installed redirection. A `Datablock.Redirection` is a dry
    run's proposal, which counts as resolved. A `(Redirection, Validation)`
    pair is a proposal whose data was looked for as well, and one that was not
    found is not something to count.
    """
    if result is True:
        return True
    if isinstance(result, tuple):
        proposal, validation = result
        return getattr(proposal, 'paths', None) is not None and bool(validation)
    return getattr(result, 'paths', None) is not None


def _UNSAFE_redirect_block_callable_(redirector, block, stack, idx, *, journal: BuildJournalFrame|None = None, validate: bool = False):
    target = redirector(block, stack, idx, journal=journal)
    if not target:
        return None
    kwargs = dict(target)
    if 'validate' not in kwargs:
        kwargs['validate'] = validate
    if 'journal' not in kwargs:
        kwargs['journal'] = journal
    kwargs['OVERRIDE'] = True
    redirected = block.UNSAFE_redirect(**kwargs)
    if validate and redirected:
        validated = stack.validate_block(idx)
        if not validated:
            return False
    return redirected


