"""Tests for string quoting in `norm()` and the `Datablock.LEGACY_NORM` escape hatch.

`__repr_from_kwargs__` is shared by three callers, two of which are identity:

    norm()      -> signature -> hash -> key -> storage path
    supernorm() -> supersignature -> superhash
    __repr__()  -> display / journal only

so quoting strings there unconditionally would move every existing hash and
orphan every artifact already stored under the old one. The split is:

* `__repr__` always quotes -- it is not an input to `signature`.
* `norm`/`supernorm` quote only when `LEGACY_NORM` is False (the default,
  i.e. every new subclass). Subclasses whose artifacts predate the change set
  it to True and keep the exact bytes their hashes were computed from.

The pinned hash below is the load-bearing test: it was computed with dbx at the
commit BEFORE quoting existed, so it fails if the legacy path ever drifts.
"""
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


PIN_URL = '/tmp/dbx-legacy-norm-pin'


class LegacyDatablock(Datablock):
    """Stands in for a subclass with artifacts already built and keyed."""
    LEGACY_NORM = True
    VERSION = 7
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = 'lbl'
        size: int = 3

    def __build__(self):
        pass


class ModernDatablock(Datablock):
    """No LEGACY_NORM -- inherits the default False, so strings are quoted."""
    VERSION = 7
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = 'lbl'
        size: int = 3

    def __build__(self):
        pass


def _pin(cls):
    return cls(datalake=PIN_URL, spec=dict(label='lbl', size=3)).set(tag='pin')


class TestDefault:

    def test_datablock_default_is_not_legacy(self):
        """New subclasses must get the corrected form without opting in."""
        assert Datablock.LEGACY_NORM is False
        assert ModernDatablock.LEGACY_NORM is False

    def test_legacy_is_opt_in_and_inherited(self):
        class Child(LegacyDatablock):
            pass
        assert Child.LEGACY_NORM is True


class TestLegacyNormIsByteStable:

    def test_pinned_hash(self):
        """Computed with dbx BEFORE string quoting existed. Do not update."""
        assert _pin(LegacyDatablock).hash == (
            '067daa07f7bc70c43d923133b42e018753a77a91d1de949abc199ad4b03f329f'
        )

    def test_url_is_not_quoted(self):
        norm = _pin(LegacyDatablock).normstr()
        assert f"url={PIN_URL}" in norm
        assert f"url={PIN_URL!r}" not in norm

    def test_non_string_spec_value_is_repr_d_twice(self):
        """int 3 renders "'3'" -- the collision the legacy form is stuck with."""
        assert "'size': '3'" in _pin(LegacyDatablock).normstr()


class TestModernNormQuotesStrings:

    def test_url_is_omitted(self):
        norm = _pin(ModernDatablock).normstr()
        assert "datalake=" not in norm

    def test_non_string_spec_value_is_repr_d_once(self):
        assert "'size': 3" in _pin(ModernDatablock).normstr()

    def test_identity_differs_from_legacy(self):
        """Same url, spec, version and topics -- only the flag differs.

        This is why every pre-existing subclass had to be marked: leaving one
        unmarked silently re-keys it.
        """
        assert _pin(ModernDatablock).hash != _pin(LegacyDatablock).hash
        assert _pin(ModernDatablock).subhash != _pin(LegacyDatablock).subhash


class TestOptionalRootkwargs:

    def test_legacy_norm_includes_rootkwargs(self):
        """When LEGACY_NORM is True, _rootkwargs_ (url, etc.) is included in norm/signature."""
        blk = _pin(LegacyDatablock)
        assert "url=" in blk.normstr()

    def test_modern_norm_omits_rootkwargs(self):
        """When LEGACY_NORM is False (default), _rootkwargs_ is omitted from norm/signature."""
        blk = _pin(ModernDatablock)
        assert "url=" not in blk.normstr()

    def test_legacy_override_controls_rootkwargs(self):
        """Passing legacy=True / legacy=False dynamically includes or omits _rootkwargs_."""
        modern = _pin(ModernDatablock)
        legacy = _pin(LegacyDatablock)

        # Forcing legacy=True on modern datablock includes url=
        assert "url=" in modern.normstr(legacy=True)

        # Forcing legacy=False on legacy datablock omits url=
        assert "url=" not in legacy.normstr(legacy=False)


class TestSpecValueCollision:
    """`n=5` vs `n='5'` collided onto one norm under the legacy form."""

    @dataclass
    class _C(Datablock.VAR):
        v: object = None

    def _pair(self, cls):
        return (cls(datalake=PIN_URL, spec=dict(v=5)),
                cls(datalake=PIN_URL, spec=dict(v='5')))

    def test_legacy_collides(self):
        class L(Datablock):
            LEGACY_NORM = True
            TOPICS = {'output': 'output.txt'}
            VAR = TestSpecValueCollision._C
            def __build__(self): pass
        a, b = self._pair(L)
        assert a.normstr() == b.normstr()
        assert a.hash == b.hash

    def test_modern_distinguishes(self):
        class M(Datablock):
            TOPICS = {'output': 'output.txt'}
            VAR = TestSpecValueCollision._C
            def __build__(self): pass
        a, b = self._pair(M)
        assert a.normstr() != b.normstr()
        assert a.hash != b.hash
        assert "'v': 5" in a.normstr()
        assert "'v': '5'" in b.normstr()


class TestReprAlwaysQuotes:
    """__repr__ is not hashed, so it quotes for legacy datablocks too."""

    @pytest.mark.parametrize('cls', [LegacyDatablock, ModernDatablock])
    def test_url_is_quoted(self, cls):
        assert f"datalake={PIN_URL!r}" in repr(_pin(cls))

    @pytest.mark.parametrize('cls', [LegacyDatablock, ModernDatablock])
    def test_string_tailkwarg_is_quoted(self, cls):
        """`tag` is a tailkwarg, and __repr_from_kwargs__ receives those too --
        hence the flag is named quote_strs, not quote_rootkwargs."""
        assert "tag='pin'" in repr(_pin(cls))


class TestQuoteStrsFlagIsOptIn:
    """The helper itself must default to the unquoted form."""

    def test_default_leaves_strings_bare(self):
        b = _pin(LegacyDatablock)
        assert b.__repr_from_kwargs__({'a': 'x'}, anchor=None) == '(a=x)'

    def test_flag_quotes_strings_only(self):
        b = _pin(LegacyDatablock)
        out = b.__repr_from_kwargs__({'a': 'x', 'n': 3}, anchor=None,
                                     quote_strs=True)
        assert out == "(a='x', n=3)"


class TestLegacyOverride:
    """`norm(legacy=...)` renders the other era WITHOUT touching identity.

    `legacy=False` on a legacy datablock answers "what would this be if I dropped
    the marker", which is how typed values are read out of a diff for a class
    that still carries one. The override must NOT leak into `hash`, which
    is built from `norm()` with no override.
    """

    def test_none_is_byte_identical_to_no_argument(self):
        for cls in (LegacyDatablock, ModernDatablock):
            dblk = _pin(cls)
            assert dblk.normstr(legacy=None) == dblk.normstr()

    def test_forcing_the_datablocks_own_setting_is_a_no_op(self):
        assert _pin(LegacyDatablock).normstr(legacy=True) == _pin(LegacyDatablock).normstr()
        assert _pin(ModernDatablock).normstr(legacy=False) == _pin(ModernDatablock).normstr()

    def test_legacy_false_on_a_legacy_datablock_matches_a_modern_datablock(self):
        assert _pin(LegacyDatablock).normstr(legacy=False) == _pin(ModernDatablock).normstr()

    def test_legacy_true_on_a_modern_datablock_matches_a_legacy_datablock(self):
        assert _pin(ModernDatablock).normstr(legacy=True) == _pin(LegacyDatablock).normstr()

    def test_override_does_not_change_hash(self):
        """The load-bearing guard: identity must ignore the override."""
        dblk = _pin(LegacyDatablock)
        before, subbefore = dblk.hash, dblk.subhash
        dblk.normstr(legacy=False)
        assert dblk.hash == before
        assert dblk.subhash == subbefore
        # ... and a freshly built instance still pins the pre-quoting hash.
        assert _pin(LegacyDatablock).hash == (
            '067daa07f7bc70c43d923133b42e018753a77a91d1de949abc199ad4b03f329f'
        )

    def test_signature_never_passes_an_override(self):
        dblk = _pin(LegacyDatablock)
        assert dblk.normstr() in dblk.signaturestr()
        assert dblk.normstr(legacy=False) not in dblk.signaturestr()


class TestLegacyOverridePropagates:
    """A subtree must render one way, or the nested norms stay in the old era."""

    @dataclass
    class _Child(Datablock.VAR):
        n: int = 7

    @dataclass
    class _Parent(Datablock.VAR):
        child: object = None
        ori_extent: float = 15.0

    def _tree(self):
        class Child(Datablock):
            LEGACY_NORM = True
            TOPICS = {'o': 'o.txt'}
            VAR = TestLegacyOverridePropagates._Child
            def __build__(self): pass
        class Parent(Datablock):
            LEGACY_NORM = True
            TOPICS = {'o': 'o.txt'}
            VAR = TestLegacyOverridePropagates._Parent
            def __build__(self): pass
        child = Child(datalake=PIN_URL)
        return Parent(datalake=PIN_URL, spec=dict(child=child, ori_extent=15.0))

    def test_child_is_rendered_modern_too(self):
        norm = self._tree().normstr(legacy=False)
        assert "'n': 7" in norm, norm
        assert "'n': '7'" not in norm

    def test_child_keeps_its_own_setting_by_default(self):
        assert "'n': '7'" in self._tree().normstr()

    def test_the_parents_hash_is_untouched(self):
        parent = self._tree()
        before = parent.hash
        parent.normstr(legacy=False)
        assert parent.hash == before


class TestDiffnormLegacyOverride:

    @dataclass
    class _C(Datablock.VAR):
        ori_extent: float = 15.0

    def _cls(self):
        class L(Datablock):
            LEGACY_NORM = True
            TOPICS = {'o': 'o.txt'}
            VAR = TestDiffnormLegacyOverride._C
            def __build__(self): pass
        return L

    def test_two_live_legacy_datablocks_diff_with_typed_leaves(self):
        """The intended use: render BOTH sides modern to get real types."""
        L = self._cls()
        a = L(datalake=PIN_URL, spec=dict(ori_extent=20.0))
        b = L(datalake=PIN_URL, spec=dict(ori_extent=15.0))
        assert a.diffnorm(b.normstr(legacy=False), legacy=False) == {
            'spec': {'ori_extent': (20.0, 15.0)}}
        # Without the override both sides are legacy, so both are strings.
        assert a.diffnorm(b.normstr()) == {
            'spec': {'ori_extent': ('20.0', '15.0')}}

    def test_override_against_a_legacy_other_side_flags_every_scalar(self):
        """Documented consequence: the other side is recorded text, not re-rendered."""
        L = self._cls()
        a = L(datalake=PIN_URL, spec=dict(ori_extent=15.0))
        b = L(datalake=PIN_URL, spec=dict(ori_extent=15.0))
        assert a.diffnorm(b.normstr()) == {}, "same era, same value -> no diff"
        mismatched = a.diffnorm(b.normstr(), legacy=False)
        assert 'ori_extent' in mismatched['spec']
        assert mismatched['spec']['ori_extent'] == (15.0, '15.0')
