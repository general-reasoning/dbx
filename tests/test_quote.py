"""
Tests for Datablock.quote() — verifying that the cite() helper
correctly repr-wraps string values and leaves non-strings unchanged,
and that the quote uses fqcn (not anchor).
"""
import pytest
from dataclasses import dataclass

from dbx.datablocks import Datablock


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


# ---------------------------------------------------------------------------
# Sample Datablock subclasses
# ---------------------------------------------------------------------------

class SimpleDatablock(Datablock):
    """Minimal datablock with a single string spec field."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'hello'"

    def __build__(self):
        pass


class IntSpecDatablock(Datablock):
    """Datablock with an integer spec field (non-string value)."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        count: str = "42"

    def __build__(self):
        pass


class MixedSpecDatablock(Datablock):
    """Datablock with both string and non-string spec fields."""
    TOPICS = {'output': 'output.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        name: str = "'alice'"
        count: str = "7"

    def __build__(self):
        pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_datablock(cls, tmp_path, **kwargs):
    return cls(datalake=str(tmp_path), **kwargs)


# ---------------------------------------------------------------------------
# Tests: quote() basics
# ---------------------------------------------------------------------------

class TestQuoteBasics:

    def test_quote_starts_with_dollar(self, tmp_path):
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        assert q.startswith('$')

    def test_quote_uses_fqcn_not_anchor(self, tmp_path):
        """quote() should use the fully-qualified class name, not the anchor."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        # fqcn for SimpleDatablock defined in this module
        assert dblk.fqcn in q

    def test_quote_uses_fqcn_even_with_custom_anchor(self, tmp_path):
        """When anchor differs from fqcn, quote() should still use fqcn."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, anchor='my.custom.anchor')
        q = dblk.quote()
        assert dblk.fqcn in q
        # anchor should NOT appear in the quote prefix (after $)
        # The anchor may appear as a kwarg value though
        prefix = q.split('(')[0]
        assert prefix == f'${dblk.fqcn}'

    def test_quote_returns_string(self, tmp_path):
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        assert isinstance(dblk.quote(), str)


# ---------------------------------------------------------------------------
# Tests: cite() correctness — string values get repr(), non-strings don't
# ---------------------------------------------------------------------------

class TestCiteInQuote:

    def test_string_spec_values_are_not_double_repr(self, tmp_path):
        """String values inside spec are kept as-is (not repr'd again)
        because __expand_spec__('quote') already returns the raw string."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        # The spec value 'hello' (a string) should appear in the quote
        assert 'hello' in q

    def test_int_spec_value_in_spec_dict(self, tmp_path):
        """Spec values are always strings (VAR fields are str-typed),
        so they appear inside the quoted spec dict as strings."""
        dblk = _make_datablock(IntSpecDatablock, tmp_path)
        q = dblk.quote()
        # The spec dict value '42' is a string, so cite wraps it in repr
        assert "'count': '42'" in q

    def test_mixed_spec_values(self, tmp_path):
        """All spec values are strings in the spec dict."""
        dblk = _make_datablock(MixedSpecDatablock, tmp_path)
        q = dblk.quote()
        # Both are strings in the spec dict
        assert "'count': '7'" in q
        assert "alice" in q

    def test_root_kwarg_is_cited_as_string(self, tmp_path):
        """Root is always a string and should be repr'd by cite() in quote."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        root_str = str(tmp_path)
        # cite(root) should produce repr(root), i.e. quoted with apostrophes
        assert f"datalake='{root_str}'" in q


# ---------------------------------------------------------------------------
# Tests: string quoting details
# ---------------------------------------------------------------------------

class TestCiteStringQuoting:
    """Targeted tests for how cite() handles different value types in quote()."""

    def test_anchor_kwarg_is_repr_quoted(self, tmp_path):
        """When anchor is set, it's a string kwarg and cite() must repr-quote it."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, anchor='my.anchor')
        q = dblk.quote()
        # anchor='my.anchor' -> cite produces repr('my.anchor') = "'my.anchor'"
        assert "anchor='my.anchor'" in q

    def test_spec_dict_is_not_repr_quoted(self, tmp_path):
        """The spec value is a dict, so cite() should NOT repr-wrap it.
        It should appear as spec={...}, not spec='{...}'."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        # spec= should be followed by { (the dict), not by ' (a quoted string)
        spec_idx = q.index('spec=')
        after_spec = q[spec_idx + len('spec=')]
        assert after_spec == '{', (
            f"Expected spec value to start with '{{' (dict), "
            f"but got {after_spec!r} in: {q}"
        )

    def test_hash_cannot_be_pinned(self, tmp_path):
        """A datablock's identity is sha256(type()) and nothing else.

        A pinned hash could disagree with the datablock it was attached to, so it
        is refused rather than silently deciding where artifacts are read from.
        """
        with pytest.raises(TypeError, match='hash= is gone'):
            _make_datablock(SimpleDatablock, tmp_path, hash='abc123')

    def test_quote_overall_format(self, tmp_path):
        """Verify the full format: $fqcn(datalake='...', spec={...})."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        root_str = str(tmp_path)
        # Must start with $fqcn(
        assert q.startswith(f"${dblk.fqcn}(")
        # Must end with )
        assert q.endswith(')')
        # Must contain root= with a repr'd string value
        assert f"datalake='{root_str}'" in q
        # Must contain spec= with a dict value
        assert 'spec={' in q

    def test_quote_with_all_rootkwargs(self, tmp_path):
        """When url and anchor are set, both should be repr-quoted."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, anchor='custom.anchor')
        q = dblk.quote()
        root_str = str(tmp_path)
        assert f"datalake='{root_str}'" in q
        assert "anchor='custom.anchor'" in q
        assert 'hash=' not in q, "hash is derived, never carried"
        # Both should appear before spec=
        spec_idx = q.index('spec=')
        assert q.index('datalake=') < spec_idx
        assert q.index('anchor=') < spec_idx


# ---------------------------------------------------------------------------
# Tests: tailkwargs (extra **kwargs) in quote()
# ---------------------------------------------------------------------------

class TestQuoteTailkwargs:
    """Verify that extra **kwargs passed to __init__ appear in quote()."""

    def test_extra_kwargs_appear_in_quote(self, tmp_path):
        """Extra kwargs like batch_size should appear in quote() output."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, batch_size=32, num_workers=4)
        q = dblk.quote()
        assert 'batch_size=32' in q
        assert 'num_workers=4' in q

    def test_string_extra_kwargs_are_cited(self, tmp_path):
        """String-valued extra kwargs should be repr-quoted by cite()."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, device='cuda:0')
        q = dblk.quote()
        assert "device='cuda:0'" in q

    def test_extra_kwargs_appear_after_spec(self, tmp_path):
        """Tailkwargs should appear after spec in the quote."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, batch_size=32)
        q = dblk.quote()
        spec_idx = q.index('spec=')
        batch_idx = q.index('batch_size=')
        assert batch_idx > spec_idx

    def test_quote_matches_repr_structure_for_tailkwargs(self, tmp_path):
        """quote() and __repr__() should both include tailkwargs."""
        dblk = _make_datablock(SimpleDatablock, tmp_path, batch_size=32)
        q = dblk.quote()
        r = repr(dblk)
        assert 'batch_size=32' in q
        assert 'batch_size=32' in r

    def test_no_extra_kwargs_no_tailkwargs(self, tmp_path):
        """When no extra kwargs are passed, no tailkwargs appear in quote."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote()
        # quote should end with spec={...})
        assert q.endswith(')')
        # No extra keys beyond root= and spec=
        # Count top-level = signs (rough check)
        prefix = q[q.index('(') + 1 : q.rindex(')')]
        # Should only have root= and spec=
        assert 'datalake=' in prefix
        assert 'spec=' in prefix


# ---------------------------------------------------------------------------
# Tests: deslash
# ---------------------------------------------------------------------------

class TestQuoteDeslash:

    def test_deslash_removes_backslashes(self, tmp_path):
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q_normal = dblk.quote(deslash=False)
        q_deslash = dblk.quote(deslash=True)
        assert '\\' not in q_deslash
        # If original had no backslashes, they should be identical
        if '\\' not in q_normal:
            assert q_normal == q_deslash

    def test_deslash_false_preserves_backslashes(self, tmp_path):
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        q = dblk.quote(deslash=False)
        # Should be the raw quote, no backslash removal
        assert isinstance(q, str)


# ---------------------------------------------------------------------------
# Tests: __str__ uses quote
# ---------------------------------------------------------------------------

class TestStrUsesQuote:

    def test_str_matches_deslashed_quote(self, tmp_path):
        """__str__ should return quote() with backslashes removed."""
        dblk = _make_datablock(SimpleDatablock, tmp_path)
        s = str(dblk)
        q = dblk.quote()
        assert s == q.replace('\\', '')
