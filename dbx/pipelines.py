"""Pipelines: a Datablock tree defined flat, and the journal that finds every pipeline.

`Pipeline` is an abstract Datablock whose one topic, `entrypoint`, is
SYNTHETIC: the root of a tree of datablocks it arranges, parceling its own VAR out
among them, in `__create__`. Every creation is recorded in the
`PipeJournal` (in `journals`) -- when its call's `journal=`, else its class's `JOURNAL`, says so -- under
`{datalake}/.pipelines`, with the `entrypath` it led to; `dbx.pipejournal`
reads them back, one row per pipeline.

`pipeline` makes a Pipeline of a function that arranges a tree and returns
its root -- an entrypoint function -- its arguments the pipeline's VAR: a
`PipelineFromEntrypointFn`.

`Pipeline.runner` runs a call on the pipeline's entrypoint elsewhere -- a Kueue Job (`dbx.kube`) --
journals it, and lists, watches and cancels its runs: a `dbx.clusters.Runner`.
"""
import contextvars
import dataclasses
import functools
import inspect
import os
import sys
import uuid
from typing import Any

from .databits import default_datalake
from .datablocks import ABSENT, SAME, SYNTHETIC, Datablock
from .journals import PipeJournal, Pretty
from . import clusters as _clusters_
from .clusters import Runner


__all__ = ['Pipeline', 'PipelineFromEntrypointFn', 'pipeline', 'entrypoint_tag', 'describe_pipeline']


# The pipeline whose `__create__` is running: what `describe_pipeline` describes. A context variable, so a pipeline
# created within another's tree describes itself and leaves the outer one as it was.
_CREATING_ = contextvars.ContextVar('dbx.pipelines._CREATING_', default=None)


class Pipeline(Datablock):
    """A Datablock tree, defined flat: one datablock whose VAR is parceled out among the datablocks it arranges.

    A subclass declares the VAR of the whole tree and implements
    `__create__`, which builds the tree out of it -- each datablock given the
    part of the VAR that is its -- and returns the root: the ENTRYPOINT.

        class Train(Pipeline):
            @dataclass
            class VAR(Pipeline.VAR):
                n: int = 1000
                lr: float = 1e-3

            def __create__(self):
                data = Dataset(spec={'n': self.var.n})
                return Model(spec={'data': data, 'lr': self.var.lr})

        Train().entrypoint.build_tree()

    The one topic, `entrypoint`, is SYNTHETIC: a pipeline stores nothing
    of its own, and is valid vacuously. `read('entrypoint')`,
    `entrypoint` (or `entry`, for short) and `create` all
    return the one tree `create` arranges, once per instance. A journaled
    pipeline records that creation in the `PipeJournal`, with the
    entrypoint's anchorkeypath as `entrypath` -- which is how the pipelines
    that led to a datablock are found again (`PipeJournal.collect`).

    Whether it is journaled is the operational `journal=`, when given, else
    its class's `JOURNAL`, False by default. So the common case -- asking
    for a tree or a hash -- writes nothing, and a build that should be found
    again asks: `Train(spec=..., journal=True).entry.build_tree()`.
    """

    TOPICS = {'entrypoint': SYNTHETIC}

    # Whether a creation is recorded in the `PipeJournal` when the call does not say, with `journal=`. Off by
    # default: asking for a tree or a hash is far commoner than building one, and an entry is worth writing only
    # for a build one looks for again -- not for a survey, nor for the collators and factories pipelines nest.
    JOURNAL: bool = False

    # 1. Datablock protocol ------------------------------------------------

    def __create__(self) -> Datablock:
        """Arrange this pipeline's tree out of its VAR, and return its root."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement __create__(): arrange the tree of datablocks "
            f"this pipeline's VAR is parceled out among, and return its root"
        )

    def __read__(self, topic='entrypoint'):
        return self.create()

    # 2. Declared API ------------------------------------------------------

    def create(self) -> Datablock:
        """The entrypoint `__create__` returns, arranged once per instance; see `_created_`."""
        return self._created_

    # A pipeline's tree is its entrypoint's, and these are delegated to the entrypoint rather than inherited
    # from Datablock. A pipeline holds no Datablock in its VAR -- its entrypoint is arranged by `__create__`,
    # not kept in a spec key -- so the inherited walk descends into nothing and every tree call over it is a
    # no-op that reports success: `try_specialize_tree` returned ('valid', []) for the pipeline alone and
    # specialized nothing, which left a lake's builds unadopted in silence. `_refuse_undelegated_tree_methods_`
    # keeps this list complete as Datablock gains tree calls.

    def walk_tree(self, *args, **kwargs):
        """Every datablock of this pipeline's tree -- its `entrypoint`'s: `Datablock.walk_tree` of the entrypoint."""
        return self.entrypoint.walk_tree(*args, **kwargs)

    def build_tree(self, *args, **kwargs):
        """Build this pipeline's tree: `Datablock.build_tree` of its `entrypoint`, which is that tree's root."""
        return self.entrypoint.build_tree(*args, **kwargs)

    def try_specialize_tree(self, *args, **kwargs):
        """Specialize what resolves in this pipeline's tree: `Datablock.try_specialize_tree` of its `entrypoint`."""
        return self.entrypoint.try_specialize_tree(*args, **kwargs)

    def valid_tree(self, *args, **kwargs):
        """This pipeline's tree's valid status: `Datablock.valid_tree` of its `entrypoint`.

        Not the pipeline's own `valid`, which is vacuously True: a pipeline stores nothing.
        """
        return self.entrypoint.valid_tree(*args, **kwargs)

    def update_tree(self, *args, **kwargs):
        """`update` every datablock of this pipeline's tree: `Datablock.update_tree` of its `entrypoint`, returned."""
        return self.entrypoint.update_tree(*args, **kwargs)

    def touch_tree(self, *args, **kwargs):
        """`touch` every datablock of this pipeline's tree: `Datablock.touch_tree` of its `entrypoint`, returned."""
        return self.entrypoint.touch_tree(*args, **kwargs)

    # 3. Accessors ---------------------------------------------------------

    @functools.cached_property
    def _created_(self) -> Datablock:
        """The entrypoint `__create__` returns, its creation recorded in the `PipeJournal` as event `'create'` when `JOURNAL`.

        The entrypoint is given this pipeline's `id` as its `pipeline`, which its tree hands down, and
        the `create` entry is written with that `id`: every entry the tree's build writes points to it.
        """
        self._preset_description_ = None
        creating = _CREATING_.set(self)
        try:
            entrypoint = self.__create__()
        finally:
            _CREATING_.reset(creating)
        if not isinstance(entrypoint, Datablock):
            raise TypeError(f"{self.__class__.__name__}.__create__() returned a "
                            f"{type(entrypoint).__name__}, not the Datablock at the root of its tree")
        entrypoint._pipeline_ = self.id
        journal = getattr(self, 'journal', None)  # the call's say, over its class's
        if self.JOURNAL if journal is None else journal:
            PipeJournal.write(self, 'create', entrypath=entrypoint.anchorkeypath, id=self.id)
        return entrypoint

    @property
    def id(self) -> str:
        """This pipeline instance's id: generated once and kept, as `tree` is, and the `id` of its `create` entry.

        Every datablock of the tree it creates records it as `pipeline`. Per instance, not per pipeline:
        two instances of one preset -- the same `hash` -- have different ids, as a Job's instance,
        evaluated from the pipeline's quote, has its own.
        """
        if getattr(self, '_id_', None) is None:
            self._id_ = uuid.uuid4().hex[:16] if getattr(self, '_uuid16_', False) else str(uuid.uuid4())
        return self._id_

    @property
    def pipeline(self) -> str:
        """This pipeline's own `id`: a pipeline's entries -- `create`, `job:*` -- name it as its tree's do."""
        return self.id

    @property
    def entrypoint(self) -> Datablock:
        """`create`: the root of this pipeline's tree."""
        return self.create()

    @property
    def entry(self) -> Datablock:
        """`entrypoint`, for short: the root of this pipeline's tree."""
        return self.entrypoint

    @property
    def entrypath(self) -> str:
        """The entrypoint's anchorkeypath."""
        return self.entrypoint.anchorkeypath

    @property
    def description(self) -> str | None:
        """What this pipeline is, in words: the call's `description=`, else its preset's, which creates the tree.

        A preset's description is said within `__create__`, by `describe_pipeline`, and recorded in the `create`
        entry. It is the pipeline's alone: its entrypoint and the rest of its tree carry descriptions of their own,
        or none.
        """
        if self._description_ is not None:
            return self._description_
        if '_preset_description_' not in self.__dict__:
            self.create()
        return self._preset_description_

    @property
    def operational(self) -> dict:
        """This pipeline's operational keyword arguments: its own, outside its identity.

        What `__create__` hands on to the datablocks that run with them -- `n_workers`, `n_gpus`,
        ... -- as `Datablock(spec=..., **self.operational)`: a keyword a datablock does not declare stays
        out of its hash too. The datalake is not among them: every datablock resolves its own; nor is
        `journal`, the pipeline's own say over its `create` entry.
        """
        explicit = set(self.__explicit_params__())
        return {k: getattr(self, k) for k in self.parameters if k not in explicit and k not in ('log', 'journal')}

    def UNSAFE_copy_from(self,
                         source=None,
                         *,
                         entrypoint: bool = True,
                         entrypoint_tree: bool = True,
                         journal_only: bool = False,
                         OVERRIDE: bool = False,
                         cluster=None,
                         wait: bool = False,
                         **kwargs) -> Datablock:
        """Copy this pipeline from another datalake: its pipeline-journal entries, and its tree's data and journals.

        *source* is that datalake: its url -- `sftp://host/lake`, each path here put under it as it is under this
        datalake -- or a callable taking a path here to its url there (`KubeCluster.url`); *cluster*'s `url` when
        none is given. What is copied:

        - always, this pipeline's own entries in the source's pipeline journal -- its `create`, a run's `job:*` --
          each once, by id, with its `origin` (`Datablock._UNSAFE_copy_journal_from_`), so the pipeline is found here;
        - *entrypoint*, its entry datablock; *entrypoint_tree*, every datablock of the entry's tree (`walk_tree`,
          bottom up). Each one not valid here is copied, data and journal (`Datablock.UNSAFE_copy_from`); each valid
          here, the journal entries it lacks alone (`journal_only=True`), no data moved twice. *journal_only*
          copies no data at all: a datablock not valid here is left as it is.

        A datablock is looked for at the source under its own identity, then under each one its specializations
        reconstruct -- a run there of an older VERSION, or under an old anchor (`_copy_source_`). Copied from an older
        identity, it brings only the topics that specialization grants (its `redirect_topics`; all when it names
        none), journaled `UNSAFE_copy_from:PARTIAL` when that is not all, and no journal: the older identity's
        entries are of another hash. *OVERRIDE*, *cluster* (whose pods' locks are taken), *wait* and *kwargs*
        are each `Datablock.UNSAFE_copy_from`'s. Returns the entrypoint.
        """
        if source is None and cluster is None:
            raise ValueError("Pipeline.UNSAFE_copy_from: name the source datalake, or the cluster it is on")
        where = _copy_where_(source if source is not None else cluster.url, self)
        self._UNSAFE_copy_journal_from_(where(PipeJournal._lake_(self)[2]), journal_cls=PipeJournal)
        tree = ([d for _, d in self.entrypoint.walk_tree()] if entrypoint_tree
                else [self.entrypoint] if entrypoint else [])
        for dblk in tree:
            src, granted, own = _copy_source_(dblk, where)
            if src is None:
                dblk.log.warning(f"Pipeline.UNSAFE_copy_from: {dblk.anchorkeypath} is at the source under no identity")
                continue
            valid = dblk.valid()
            if valid or journal_only:
                if valid and own:
                    dblk.UNSAFE_copy_from(src, journal_only=True, OVERRIDE=OVERRIDE, cluster=cluster, wait=wait)
                continue
            if granted is None:
                dblk.UNSAFE_copy_from(src, OVERRIDE=OVERRIDE, cluster=cluster, wait=wait,
                                      **{'with_journal': own, **kwargs})
                continue
            # Every topic at its own path, but those not granted at one that is not there, so the copy skips them.
            topicpaths = {t: (f"not-copied/{t}" if t not in granted else os.path.relpath(dblk.path(t), dblk.anchorkeypath))
                          for t in dblk.topics()}
            dblk.UNSAFE_copy_from(src, OVERRIDE=OVERRIDE, cluster=cluster, wait=wait, topicpaths=topicpaths,
                                  **{**kwargs, 'validate': False})
        return self.entrypoint

    def runner(self, cluster=None, *, mode: str | None = None, force: bool = False, **options) -> 'Runner':
        """This pipeline's runs on *cluster*: a `dbx.clusters.Runner` of the cluster's kind, which launches, lists, watches and cancels them.

            r = p.runner(LAMBDA, n_gpus=8)
            r.build_tree()                           # a Run -- here a dbx.kube.KubeRun
            r.launch('try_specialize_tree', ...)
            r.runs()                                 # its runs on LAMBDA: prints as their dash
            r.runs()[-1].cancel(), r.cancel()        # cancel the last row; all still pending or running
            p.runner().runs().dash()                 # its runs on every cluster, the whole table

        *cluster* is where (`dbx.clusters`): a value, e.g. a `dbx.kube.KubeCluster`, or the name a
        `dbx.clusters` entry point gives one; with none, the Runner lists runs and launches nothing.
        *mode*, when given, is the kind it must be ('kube'). *options* are the kind's --
        `dbx.kube.KubeCluster.job`'s for 'kube' -- refused here when it does not take them: among them the pod's
        `n_gpus` (by default the pipeline's `n_gpus`, or 0), `n_cpus` and `mem_gib`; `venv`;
        `workdirs={src: target}` (sent, or packed, before the Job); and `env={name: value}`, the
        Job's environment, over the cluster's own `env`, and over the runner's own `DBX_*` (the
        session, the call). The run's `DBX_DATALAKE` is this pipeline's datalake if it was given one,
        else env's, else the cluster's (`dbx.clusters.Runner._run_datalake_`). *force* launches `build`/`build_tree` of an entrypoint
        that is valid here.
        """
        return _clusters_.runner(self, cluster, mode=mode, force=force, **options)


def _copy_where_(source, pipeline):
    """A function taking a path in *pipeline*'s datalake to its url at *source*: *source* itself, a callable, or the
    source datalake's url, each path put under it as it is under this datalake."""
    if callable(source):
        return source
    root = pipeline.fs._strip_protocol(pipeline.datalake).rstrip('/')

    def where(path):
        bare = pipeline.fs._strip_protocol(path)
        if not (bare == root or bare.startswith(root + '/')):
            raise ValueError(f"Pipeline.UNSAFE_copy_from: {path} is not under this datalake, {root}")
        return f"{str(source).rstrip('/')}{bare[len(root):]}"

    return where


def _copy_source_(dblk, where) -> tuple:
    """`(url, granted, own)`: where datablock *dblk* is at the source *where* maps to -- under its own identity, else
    the first identity its specializations reconstruct that is there -- the topics that one grants (its
    `redirect_topics`; None for all, as for its own), and whether it is its own; `(None, None, False)` for none."""
    root = dblk.anchorkeypath[:-len(f"/{dblk.anchor}/{dblk.key}")]
    candidates = [(dblk.anchorkeypath, None)]
    for row in dblk.specializations():
        if not row.get('hash'):
            continue
        sp = row['specialization']
        anchor = dblk.anchor if sp.anchor is SAME else sp.anchor
        version = dblk.version if sp.version is ABSENT else sp.version
        key = Pretty._key_from_(dblk.keyby, row['hash'], sp.tag or dblk.tag, version)
        granted = getattr(sp, 'redirect_topics', None)
        candidates.append((f"{root}/{anchor}/{key}", tuple(granted) if granted else None))
    for path, granted in dict.fromkeys(candidates):
        url = where(path)
        fs, bare = dblk._url_to_fs_(url)
        if fs.isdir(bare):
            return url, granted, path == dblk.anchorkeypath
    return None, None, False


def _refuse_undelegated_tree_methods_():
    """Refuse a `Datablock` tree call that `Pipeline` does not delegate to its entrypoint, on import.

    A tree call inherited by `Pipeline` walks the pipeline's own VAR, which holds no Datablock, so it
    does nothing and says nothing -- the failure that hid `try_specialize_tree` specializing no datablock
    of a pipeline's tree. A new `*_tree` on Datablock has to be delegated as the rest are, or declared
    on Pipeline deliberately; it is an error here rather than a no-op there.
    """
    inherited = {name for name in dir(Datablock) if name.endswith('_tree') and not name.startswith('_')}
    undelegated = sorted(name for name in inherited if name not in Pipeline.__dict__)
    if undelegated:
        raise TypeError(f"Pipeline does not delegate {', '.join(undelegated)} to its entrypoint: a tree call "
                        f"it inherits from Datablock walks the pipeline's own VAR, which holds no Datablock, "
                        f"and so does nothing while reporting success. Delegate it in Pipeline, as walk_tree "
                        f"and build_tree are, or declare it there with what it means for a pipeline.")


_refuse_undelegated_tree_methods_()


class PipelineFromEntrypointFn(Pipeline):
    """A Pipeline whose tree -- its entrypoint the root -- an entrypoint function arranges; see `pipeline`."""

    # The function arranging the tree; set on each subclass by `pipeline`.
    FUNCTION = None
    # The function's leading arguments, passed back positionally.
    LEADING: tuple = ()

    def __create__(self):
        var = self.var
        args = [getattr(var, a) for a in self.LEADING]
        kwargs = {f'var_{f.name}': getattr(var, f.name) for f in dataclasses.fields(var)
                  if f.name not in self.LEADING}
        return type(self).FUNCTION(*args, **kwargs, **self.operational)

    @property
    def operational(self) -> dict:
        """The function's operational keyword arguments: this datablock's own, outside its identity, and its datalake."""
        ops = super().operational
        if 'datalake' in inspect.signature(type(self).FUNCTION).parameters:
            ops['datalake'] = getattr(self, '_datalake_', None)
        return ops


def _cache_key_(value):
    """*value*, hashable and equal wherever *value* is: dicts, lists, sets and datablocks by what they hold."""
    if isinstance(value, Datablock):
        return (type(value), value.quote())
    if isinstance(value, dict):
        return (dict, tuple(sorted(((_cache_key_(k), _cache_key_(v)) for k, v in value.items()), key=repr)))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_cache_key_(v) for v in value))
    if isinstance(value, (set, frozenset)):
        return (frozenset, frozenset(_cache_key_(v) for v in value))
    if isinstance(value, type) or callable(value):
        return value
    try:
        hash(value)
    except TypeError:
        return (type(value), repr(value))
    return (type(value), value)


def _camel_(name: str) -> str:
    return ''.join(part[:1].upper() + part[1:] for part in name.split('_'))


def entrypoint_tag(fn, name: str) -> str:
    """The tag of the root datablock an entrypoint *fn* builds for *name*: `module.qualname:name`.

    *name* selects the preset; the function's qualified name tells apart the pipelines that select by
    the same one. A label to filter journals by -- since dbx keys datablocks by 'version_shorthash', not a
    location, so tagging a datablock that is already built does not move it.

    `pipeline` gives the PIPELINE this same tag when its first argument is *name*; the pipeline does
    not construct the tree, the entrypoint does, so the root's tag is still the entrypoint's to set:

        @pipeline
        def my_clip(name, *, datalake=None):
            return MyClip(tag=entrypoint_tag(my_clip, name), datalake=datalake, spec=...)

    An entrypoint must NOT declare a `tag` parameter of its own: `pipeline` already passes its tag
    to the pipeline class, and a second one arrives in `**ops` -- two values for one keyword.
    """
    return f"{fn.__module__}.{fn.__qualname__}:{name}"


def describe_pipeline(description: str | None) -> None:
    """Describe the pipeline whose tree is being created: called by its entrypoint function, with its preset's description.

        @pipeline
        def juice(name, **ops):
            preset = dict(presets[name])
            describe_pipeline(preset.pop('description'))
            ...

    The description is the pipeline's -- its `description`, recorded in its `create` entry -- and no datablock's
    of its tree. A `description=` the pipeline was called with comes first. Outside a pipeline's creation -- the
    function called undecorated, say -- it does nothing.
    """
    creating = _CREATING_.get()
    if creating is not None:
        creating._preset_description_ = description


def pipeline(fn=None,
             *,
             tag: str | None = None,
             journal: bool = False,
             presets: dict | None = None,
             module: str | None = None):
    """*fn*, returning a `PipelineFromEntrypointFn` rather than the tree it arranges.

    An entrypoint function `f(name, ..., *, var_a=..., var_b=..., n_workers=..., datalake=...)`
    returns the root datablock of a tree. Its leading arguments -- a configuration's name, a datablock -- and
    its `var_*` ones are what the tree IS: each lands in some datablock's VAR. Its other keyword arguments
    say how and where it builds, and land in no identity. `@pipeline` makes it return a pipeline:

        @pipeline
        def deep_feature_clip(name, *, var_cls_token_only=False, n_devices=None, datalake=None):
            ...
            return DeepFeatureClip(...)

        deep_feature_clip('CPTAC_TEST', var_cls_token_only=True).entry.build_tree()

    The pipeline's VAR is the leading arguments, under their names, and the `var_*` ones without the
    prefix; the operational ones are its own keyword arguments, kept out of its identity, as a
    Datastack's `n_workers` is. Its `__create__` calls the function back with all of them -- so the
    function is the one definition of the tree, and the pipeline its name, its configuration, and its
    record in the `PipeJournal`. Within a function, another entrypoint's datablock is held as `g(...).entry`:
    a datablock held directly hashes as its quote does. A `**kwargs` of the function's is operational:
    passed through, never a VAR, and refusing a `var_*`. `datalake=` is every pipeline's -- where
    it is journaled -- and passed to the function only when the function takes one; so are `journal=`,
    the pipeline's own (`journal=True`: its creation is journaled), and `description=`: the function gets neither.

    A preset may carry a `description`, what it is in words: the function takes it out of the preset -- it is no
    VAR -- and says it with `describe_pipeline(description)`. That describes the pipeline, not the root datablock
    or any other of its tree. The pipeline's `description` is the preset's, unless the call gave one of its own,
    and its `create` entry records it.

    `@pipeline` or `@pipeline(tag=...)`: each pipeline is tagged *tag*, by default the function's
    fully qualified name, `module.qualname` -- several projects may write to one journal -- to filter
    the `PipeJournal` by. When the function's first argument is a `name` (a preset's), the call's
    tag is `<tag>:<name>`, as `entrypoint_tag` makes it -- so the pipelines of one function are told
    apart by their presets, and a pipeline and its root carry one tag. A tag filter matches by
    containment, so the function's own name, or the preset's, finds it too.
    A call's `journal=True` journals its creation: `f(name, journal=True).entry.build_tree()`.
    `@pipeline(journal=True)` sets the pipeline's `Pipeline.JOURNAL`, journaling every call that
    does not say otherwise -- every `.entry` and `.entry.hash` too -- so leave it off, and journal the builds.

    This tag is the PIPELINE's. The root datablock the function returns is tagged by the function, with
    `entrypoint_tag` -- the same string -- so an entrypoint takes no `tag` parameter of its own,
    which would reach the pipeline class twice.

    A call is cached by ALL its arguments, as `functools.cache` would cache it, for the life of the
    process: the same arguments return the same pipeline, so a pipeline that several others nest is
    created -- and journaled -- once. Arguments `functools.cache` would refuse -- dicts, lists, sets,
    datablocks -- are keyed by value, a datablock by its quote -- and an omitted `datalake=` by the
    `DBX_DATALAKE` it stands for at the call. `f.cache_clear()` empties it.
    The pipeline class, `<FnInCamelCase>Pipeline`, is put in the function's module under that name,
    so its quote -- the journal's record -- evaluates. `fn(None)`, the datablock class some entrypoints
    answer with, is passed through.

    `presets={name: preset}`, for a function whose first argument is a preset's `name`: a call of a preset
    with operational arguments of its own, `preset['ops']`, gets them under the call's --
    `f(name)` is `f(name, **presets[name]['ops'])`, `f(name, n_gpus=2)` overrides one -- so the pipeline,
    its quote and its runner see them, as if the call had passed them. The function reads the rest of the
    preset itself. `module='pkg.mod'` registers the function as *module*'s rather than the one it is defined
    in: its tag (`pkg.mod.f:<name>`) and its pipeline class, `pkg.mod.FPipeline`, and so its `PipeJournal`
    -- for a function moved from *module* whose pipelines' records must stay where they were. *module*
    must be imported by then.
    """
    if fn is None:
        return functools.partial(pipeline, tag=tag, journal=journal, presets=presets, module=module)
    if module is not None:
        fn.__module__ = module
    tag = f"{fn.__module__}.{fn.__qualname__}" if tag is None else tag
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    leading = tuple(p.name for p in params
                    if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))
    var_params = [p for p in params if p.kind is inspect.Parameter.KEYWORD_ONLY and p.name.startswith('var_')]

    def var_field(p):
        name = p.name[len('var_'):] if p.name.startswith('var_') else p.name
        if p.default is inspect.Parameter.empty:
            return (name, Any)
        if isinstance(p.default, (list, dict, set)):
            default = p.default
            return (name, Any, dataclasses.field(default_factory=lambda: type(default)(default)))
        return (name, Any, dataclasses.field(default=p.default))

    VAR = dataclasses.make_dataclass(
        'VAR', [var_field(p) for p in params if p.name in leading] + [var_field(p) for p in var_params],
        bases=(Pipeline.VAR,), kw_only=True)
    name = _camel_(fn.__name__) + 'Pipeline'
    cls = type(name, (PipelineFromEntrypointFn,), {
        'VAR': VAR, 'FUNCTION': staticmethod(fn), 'LEADING': leading, 'JOURNAL': journal, '__module__': fn.__module__,
        '__qualname__': name, '__doc__': f"The pipeline of `{fn.__name__}`: its tree, configured by its VAR.",
    })
    VAR.__qualname__ = f"{name}.VAR"
    setattr(sys.modules[fn.__module__], name, cls)

    cache = {}

    @functools.wraps(fn)
    def entry(*args, **kwargs):
        if presets is not None and args and isinstance(args[0], str) and args[0] in presets:
            kwargs = {**presets[args[0]].get('ops', {}), **kwargs}
        # An omitted datalake= is DBX_DATALAKE's as of the call, which a datablock resolves as it is constructed.
        key = _cache_key_((args, kwargs, default_datalake()))
        if key not in cache:
            cache[key] = arrange(*args, **kwargs)
        return cache[key]

    def arrange(*args, **kwargs):
        # The pipeline's datalake, where it is journaled, given to fn only when fn takes one; journal= and
        # description=, the pipeline's own, never.
        datalake = None if 'datalake' in sig.parameters else kwargs.pop('datalake', None)
        own = {k: kwargs.pop(k) for k in ('journal', 'description') if k in kwargs and k not in sig.parameters}
        bound = sig.bind(*args, **kwargs)
        if leading and leading[0] == 'name' and bound.arguments.get('name', ...) is None:
            return fn(*args, **kwargs)
        spec, ops = {}, {}
        for k, v in bound.arguments.items():
            if sig.parameters[k].kind is inspect.Parameter.VAR_KEYWORD:
                # A **kwargs passes operational arguments through: a var_* among them would be no field.
                given = sorted(n for n in v if n.startswith('var_'))
                if given:
                    raise TypeError(f"{fn.__name__}: {given} would be identity, and its **{k} is operational only")
                ops.update(v)
            elif k in leading:
                spec[k] = v
            elif k.startswith('var_'):
                spec[k[len('var_'):]] = v
            else:
                ops[k] = v
        datalake = ops.pop('datalake', datalake)
        name = spec.get('name') if leading and leading[0] == 'name' else None
        return cls(spec=spec, datalake=datalake, tag=f"{tag}:{name}" if isinstance(name, str) else tag, **ops, **own)

    entry.Pipeline = cls
    entry.function = fn
    entry.cache_clear = cache.clear
    return entry

