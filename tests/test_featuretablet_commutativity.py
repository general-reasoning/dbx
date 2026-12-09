"""A Datatablet reached two ways from a Featuretable must be one datablock.

Every test here is `@pytest.mark.pinned`: each states an invariant rather than
the shape the code currently has. If one fails, the code is wrong -- changing
the test to agree with the new behaviour would erase the only record that the
invariant was ever meant to hold.

A Featuretable holds the Datatable it was built over, and each of its
Featuretablets holds the Datatablet it was built over. So the same upstream
tablet is reachable by two routes::

    table.var.upstream.tablet(i)     # down the table, then to the tablet
    table.tablet(i).var.upstream     # to the tablet, then to what it holds

They are separately constructed objects, and nothing makes them agree except
that both are built from the same configuration. If the two ever diverge, a
feature datablock reads its inputs from one place and the table believes they came
from another -- silently, because both are valid datablocks.

`Featuretable.validate_tablet` checks the signature at build time. These tests
pin the rest of the chain, because signature parity does not imply identity
parity: `type()` adds the version and the topic list, and `hash` is
`sha256(type())`. Two tablets can agree on their spec and still address
different storage.
"""
import pytest
import numpy as np
import torch.nn as nn
from dataclasses import dataclass

from dbx import (
    SLICETOPIC,
    Datatablet,
    Datatable,
    ModelEvaluatorBuilder,
    Featuretable,
)
from dbx.datatables import Datacollator


# A source path assembled at read time from the environment -- the shape the
# real pipelines use, and the reason these tests exist.
def tablet_specline(idx):
    return f"$os.path.join(dbx.getenv('COMMUTATIVITY_LAKE'), 'tab{idx}.tfrecords')"


def sample_collator(**spec):
    return Datacollator(spec=dict(columns={'signals': [("samples", "samples")], 'labels': [("labels", "labels")]}, **spec))


class DummySampleTablet(Datatablet):
    TOPICS = {"samples": SLICETOPIC, "labels": SLICETOPIC}

    @dataclass
    class VAR(Datatablet.VAR):
        n_samples: int = 10
        # Carries a SPECLINE in the real pipelines -- a source path built from
        # the environment. var.source is the resolved value and spec['source']
        # the unexpanded text, so a route that rebuilds from one rather than
        # the other changes the datablock's identity without changing the datablock.
        source: str = None

    def __build__(self):
        specs = {
            "samples": {"samples": "ndarray:float32"},
            "labels": {"labels": "int64"},
        }
        with self.slice_writers(specs) as writers:
            for i in range(self.var.n_samples):
                writers["samples"].write({"samples": np.arange(4, dtype=np.float32) + i})
                writers["labels"].write({"labels": np.int64(i % 2)})
        return self


class DummySampleTable(Datatable):
    TABLET = DummySampleTablet

    @dataclass
    class VAR(Datatable.VAR):
        samples_per_tablet: int = 10

    @property
    def n_tablets(self):
        return 2

    def __tablet__(self, idx: int) -> DummySampleTablet:
        # The tablets differ in SPEC, not only in tag. A tag is not part of the
        # signature, so tablets differing only by tag share one hash -- and a
        # crossed index would then go unnoticed by a parity test.
        return self.TABLET(datalake=self.datalake,
                        spec=dict(n_samples=self.var.samples_per_tablet + idx,
                                  source=tablet_specline(idx)),
                        tag=f"tab_{idx}")


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 8)

    def forward(self, x):
        return self.fc(x)


class DummyModelEvaluatorFactory(ModelEvaluatorBuilder):
    @property
    def model(self):
        return DummyModel()


@pytest.fixture(autouse=True)
def lake(monkeypatch):
    """What the tablets' speclines resolve against."""
    monkeypatch.setenv('COMMUTATIVITY_LAKE', '/lake')


@pytest.fixture
def featuretable(tmp_path):
    url = str(tmp_path)
    return Featuretable(
        datalake=url,
        spec=dict(
            upstream=DummySampleTable(datalake=url,
                                             spec=dict(samples_per_tablet=5),
                                             tag="sample_table"),
            evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=sample_collator(),
        ),
        devices=["cpu"],
        tag="feature_table",
    )


def _both_ways(featuretable, idx=0):
    """The same upstream tablet, reached down each route."""
    return (featuretable.var.upstream.tablet(idx),
            featuretable.tablet(idx).var.upstream)


@pytest.mark.pinned
class TestIdentityCommutes:

    def test_signature_agrees(self, featuretable):
        via_table, via_tab = _both_ways(featuretable)
        assert via_table.signaturestr() == via_tab.signaturestr()

    def test_type_agrees(self, featuretable):
        """The stronger of the two: typestr() carries the version and topics that
        signaturestr() does not, and it is what hash is computed from."""
        via_table, via_tab = _both_ways(featuretable)
        assert via_table.typestr() == via_tab.typestr()

    def test_hash_agrees(self, featuretable):
        via_table, via_tab = _both_ways(featuretable)
        assert via_table.hash == via_tab.hash

    def test_key_and_path_agree(self, featuretable):
        """What identity is FOR: the two must read and write the same place."""
        via_table, via_tab = _both_ways(featuretable)
        assert via_table.key == via_tab.key
        assert via_table.anchorkeypath == via_tab.anchorkeypath

    def test_every_tab_not_only_the_first(self, featuretable):
        for idx in range(featuretable.var.upstream.n_tablets):
            via_table, via_tab = _both_ways(featuretable, idx)
            assert via_table.typestr() == via_tab.typestr(), f"tab {idx}"

    def test_distinct_tabs_stay_distinct(self, featuretable):
        """Parity must not come from every tab collapsing onto one identity."""
        first, second = _both_ways(featuretable, 0)[0], _both_ways(featuretable, 1)[0]
        assert first.hash != second.hash
        assert first.key != second.key
        assert first.anchorkeypath != second.anchorkeypath


@pytest.mark.pinned
class TestTreeIsNotIdentity:

    def test_tree_may_differ_without_disturbing_identity(self, featuretable):
        """Which build tree reached a block is not part of what the block IS.

        The two routes form their tabs independently, so they carry different
        trees -- and must still be the same block.
        """
        via_table, via_tab = _both_ways(featuretable)
        assert via_table.tree != via_tab.tree
        assert via_table.hash == via_tab.hash


@pytest.mark.pinned
class TestSpeclinesCommute:
    """The case most likely to break: a spec value that is not its own value.

    `var.source` is the RESOLVED path and `spec['source']` the unexpanded
    text. A route that rebuilds a tab from the resolved value rather than the
    specline produces a block that is configured identically and identified
    differently -- and every check that compares configuration would pass.
    """

    def test_the_tab_really_carries_one(self, featuretable):
        via_table, via_tab = _both_ways(featuretable)
        for tab in (via_table, via_tab):
            assert tab.spec['source'].startswith('$'), "the fixture lost its specline"
            assert tab.var.source == '/lake/tab0.tfrecords', "specline did not resolve"

    def test_identity_commutes_across_the_specline(self, featuretable):
        via_table, via_tab = _both_ways(featuretable)
        assert via_table.signaturestr() == via_tab.signaturestr()
        assert via_table.typestr() == via_tab.typestr()
        assert via_table.hash == via_tab.hash

    def test_the_specline_is_what_lands_in_the_identity(self, featuretable):
        """Unexpanded, on both routes.

        This is what makes a signature relocatable: the same configuration
        keeps one identity across environments that resolve it differently.
        Rendering the resolved path instead would pin the identity to whatever
        the environment happened to say at build time.
        """
        for tab in _both_ways(featuretable):
            assert "dbx.getenv('COMMUTATIVITY_LAKE')" in tab.signaturestr()
            assert '/lake/tab0.tfrecords' not in tab.signaturestr()

    def test_resolving_it_would_change_the_block(self, featuretable, tmp_path):
        """The guard that gives the tests above their teeth.

        If a resolved source and a specline resolving TO it were the same
        block, none of this could detect a route that resolved too early.
        """
        via_table, _ = _both_ways(featuretable)
        resolved = DummySampleTablet(datalake=str(tmp_path),
                                  spec=dict(n_samples=via_table.var.n_samples,
                                            source='/lake/tab0.tfrecords'),
                                  tag='tab_0')
        assert resolved.var.source == via_table.var.source
        assert resolved.hash != via_table.hash
