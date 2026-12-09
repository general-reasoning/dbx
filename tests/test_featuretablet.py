"""test_featuretablet.py — Unit tests for Featuretablet/Table and BipolarFeaturetablet/Table."""

import pytest
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass

from dbx import (
    SLICETOPIC,
    Datatablet,
    Datatable,
    ModelEvaluator,
    ModelEvaluatorBuilder,
    Featuretablet,
    Featuretable,
    BipolarFeaturetablet,
    BipolarFeaturetable,
)
from dbx.datatables import Datacollator


def sample_collator(**spec):
    """What feeds DummyModel: the 'samples' slice's own column, labelled by 'labels'.

    A feature datablock takes its collator as a required VAR -- which pairs of
    (slice, column) are the signal is a decision about the datablock's identity,
    not something to be defaulted behind the author's back.
    """
    return Datacollator(spec=dict(columns={'signals': [("samples", "samples")], 'labels': [("labels", "labels")]}, **spec))


class DummySampleTablet(Datatablet):
    TOPICS = {"samples": SLICETOPIC, "labels": SLICETOPIC}

    @dataclass
    class VAR(Datatablet.VAR):
        n_samples: int = 10
        index: int = 0     # its place in its table: two tablets alike in all else are two datablocks

    def __build__(self):
        specs = {
            "samples": {"samples": "ndarray:float32"},
            "labels": {"labels": "int64"},
        }
        with self.slice_writers(specs) as writers:
            for i in range(self.var.n_samples):
                # The samples grow with the tablet's index too: the tablets of a table differ.
                vec = np.arange(4, dtype=np.float32) + self.var.index * self.var.n_samples + i
                label = np.int64(i % 2)
                writers["samples"].write({"samples": vec})
                writers["labels"].write({"labels": label})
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
        return self.TABLET(
            datalake=self.datalake,
            spec=dict(n_samples=self.var.samples_per_tablet, index=idx),
            tag=f"tab_{idx}",
        )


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


def test_featuretablet_build_and_slice_inheritance(tmp_path):
    url = str(tmp_path)

    # 1. Build upstream sample tablet
    sampletablet = DummySampleTablet(datalake=url, tag="samples_0").build()
    assert sampletablet.slices() == ("samples", "labels")
    assert sampletablet.valid()

    # 2. Build feature tablet
    eval_factory = DummyModelEvaluatorFactory(spec=dict(capture_final=True))

    featuretab = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=eval_factory,
            collator=sample_collator(),
        ),
        device="cpu",
        tag="features_0",
    ).build()

    assert featuretab.valid()
    assert set(featuretab.slices()) == {"features"}

    # 3. Read data combining feature slice and inherited sample slices
    res = featuretab.data(("features", "final"), "samples", "labels")
    assert "features" in res
    assert "samples" in res
    assert "labels" in res

    assert res["features"]["final"].shape == (10, 8)
    assert res["samples"]["samples"].shape == (10, 4)
    assert len(res["labels"]["labels"]) == 10

    # 4. Map-style dataset zipping feature slice and sample slice
    ds = featuretab.dataset("features", "labels", mode="map")
    sample_0 = ds[0]
    assert "final" in sample_0["features"]
    assert "labels" in sample_0
    assert sample_0["features"]["final"].shape == (8,)


def _stats_probe(url, feature_datablock, tag, *, signals=(("features", "final"),), normalization=None):
    """The calibration a bipolar datablock thresholds against: a stats probe's medians."""
    from dbx.probes import FeatureStatsProbe
    return FeatureStatsProbe(
        datalake=url,
        spec=dict(
            feature_table=feature_datablock,
            collator=Datacollator(spec=dict(columns={'signals': list(signals)})),
            normalization=normalization,
        ),
        tag=tag,
    )


def _feature_table(url, tag, **spec):
    sampletable = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag=f"{tag}_samples").build()
    return Featuretable(
        datalake=url,
        spec=dict(
            upstream=sampletable,
            evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=sample_collator(),
            **spec,
        ),
        devices=["cpu"],
        tag=tag,
    ).build()


def test_bipolar_featuretablet_build_and_slice_inheritance(tmp_path):
    url = str(tmp_path)

    sampletablet = DummySampleTablet(datalake=url, tag="samples_1").build()
    eval_factory = DummyModelEvaluatorFactory(spec=dict(capture_final=True))

    featuretab = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=eval_factory,
            collator=sample_collator(),
        ),
        device="cpu",
        tag="features_1",
    ).build()
    stats = _stats_probe(url, featuretab, "stats_1").build()

    bipolar_tablet = BipolarFeaturetablet(
        datalake=url,
        spec=dict(upstream=featuretab, stats_probe=stats),
        tag="bipolar_1",
    ).build()

    assert bipolar_tablet.valid()
    assert set(bipolar_tablet.slices()) == {"bipolar"}
    assert bipolar_tablet.slice_columns("bipolar") == {"final": "ndarray:int8"}
    assert set(bipolar_tablet.slices(recursive=True)) == {"bipolar", "features", "samples", "labels"}

    # Reading across the encoding, the raw features, and the original labels.
    b_data = bipolar_tablet.data(("bipolar", "final"), ("features", "final"), "labels")
    bipolar = b_data["bipolar"]["final"]
    features = b_data["features"]["final"]
    assert bipolar.shape == (10, 8)
    assert set(np.unique(bipolar)).issubset({-1, 1})
    median = stats.stat("median", ("features", "final"))
    np.testing.assert_array_equal(bipolar, np.where(features >= median, 1, -1))
    assert len(b_data["labels"]["labels"]) == 10


def test_featuretable_and_bipolar_table(tmp_path):
    url = str(tmp_path)
    featuretable = _feature_table(url, "feature_table")

    assert featuretable.n_tablets == 2
    assert set(featuretable.slices()) == {"features"}

    # Test reading combined data across table
    feat_data = featuretable.data(("features", "final"), concat=True)
    assert feat_data["features"]["final"].shape == (10, 8)
    label_data = featuretable.data("labels", concat=True)
    assert len(label_data["labels"]["labels"]) == 10

    stats = _stats_probe(url, featuretable, "stats_table").build()
    bipolar_table = BipolarFeaturetable(
        datalake=url,
        spec=dict(upstream=featuretable, stats_probe=stats),
        devices=["cpu"],
        tag="bipolar_table",
    ).build()

    assert bipolar_table.n_tablets == 2
    assert set(bipolar_table.slices(recursive=True)) == {"bipolar", "features", "samples", "labels"}

    b_tbl_data = bipolar_table.data("bipolar", ("features", "final"), "labels")
    assert b_tbl_data["bipolar"]["final"].shape == (10, 8)
    assert b_tbl_data["features"]["final"].shape == (10, 8)
    assert len(b_tbl_data["labels"]["labels"]) == 10


def test_bipolar_thresholds_against_the_calibration_not_the_tablets_own_median(tmp_path):
    """Every tablet is encoded against the one table-wide median.

    The samples grow with their index, so the table's two tablets sit on either
    side of the table median. Against its own median each tablet would come out
    exactly half +1 in every column -- the difference between the tablets gone.
    """
    url = str(tmp_path)
    featuretable = _feature_table(url, "calib_features")
    stats = _stats_probe(url, featuretable, "calib_stats").build()
    bipolar_table = BipolarFeaturetable(
        datalake=url, spec=dict(upstream=featuretable, stats_probe=stats), tag="calib_bipolar",
    ).build()

    median = stats.stat("median", ("features", "final"))
    tablet_means = []
    for i in range(2):
        tablet = bipolar_table.tablet(i)
        d = tablet.data(("bipolar", "final"), ("features", "final"))
        np.testing.assert_array_equal(d["bipolar"]["final"], np.where(d["features"]["final"] >= median, 1, -1))
        tablet_means.append(d["bipolar"]["final"].mean(axis=0))
    assert not np.allclose(tablet_means[0], tablet_means[1]), "the tablets' encodings still tell them apart"


def test_bipolar_normalizes_as_its_stats_probe_did(tmp_path):
    from dbx.probes import normalize_features
    url = str(tmp_path)
    featuretable = _feature_table(url, "norm_features")
    stats = _stats_probe(url, featuretable, "norm_stats", normalization="l2").build()
    bipolar_table = BipolarFeaturetable(
        datalake=url, spec=dict(upstream=featuretable, stats_probe=stats), tag="norm_bipolar",
    ).build()

    d = bipolar_table.data(("bipolar", "final"), ("features", "final"), concat=True)
    x = normalize_features(d["features"]["final"].astype(np.float64), "l2")
    median = stats.stat("median", ("features", "final"))
    np.testing.assert_array_equal(d["bipolar"]["final"], np.where(x >= median, 1, -1))


def test_bipolar_encodes_every_feature_column_or_the_ones_named(tmp_path):
    url = str(tmp_path)
    featuretable = _feature_table(url, "two_features", feature_for_column={"a": "final", "b": "final"})
    stats = _stats_probe(url, featuretable, "two_stats",
                         signals=(("features", "a"), ("features", "b"))).build()

    every = BipolarFeaturetable(
        datalake=url, spec=dict(upstream=featuretable, stats_probe=stats), tag="every")
    assert every.tablet(0).slice_columns("bipolar") == {"a": "ndarray:int8", "b": "ndarray:int8"}

    only_b = BipolarFeaturetable(
        datalake=url, spec=dict(upstream=featuretable, stats_probe=stats, features=["b"]),
        tag="only_b").build()
    assert only_b.tablet(0).slice_columns("bipolar") == {"b": "ndarray:int8"}
    assert only_b.data(("bipolar", "b"), concat=True)["bipolar"]["b"].shape == (10, 8)
    assert only_b.hash != every.hash

    with pytest.raises(ValueError, match="not columns"):
        BipolarFeaturetable(
            datalake=url, spec=dict(upstream=featuretable, stats_probe=stats, features=["c"]),
            tag="nope").tablet(0)


def test_the_tables_columns_are_their_tablets_declared_slices_before_anything_is_built(tmp_path):
    from dbx.featuretables import TernaryFeaturetable
    url = str(tmp_path)
    featuretable = _feature_table(url, "two_features", feature_for_column={"a": "final", "b": "final"})
    stats = _stats_probe(url, featuretable, "two_stats", signals=(("features", "a"), ("features", "b")))
    for features in (None, ["b"]):
        bipolar = BipolarFeaturetable(datalake=url, spec=dict(upstream=featuretable, stats_probe=stats,
                                                              features=features), tag="bipolar")
        ternary = TernaryFeaturetable(datalake=url, spec=dict(upstream=bipolar), tag="ternary")
        assert not stats.valid() and not bipolar.valid() and not ternary.valid()
        assert bipolar.bipolar_columns == list(bipolar.tablet(0).slice_columns("bipolar")) == (features or ["a", "b"])
        assert ternary.ternary_columns == list(ternary.tablet(0).slice_columns("ternary")) == bipolar.bipolar_columns
    with pytest.raises(ValueError, match="not columns"):
        BipolarFeaturetable(datalake=url, spec=dict(upstream=featuretable, stats_probe=stats, features=["c"]),
                            tag="nope").bipolar_columns


def test_bipolar_refuses_a_stats_probe_without_the_median_it_needs(tmp_path):
    url = str(tmp_path)
    featuretable = _feature_table(url, "short_features")
    stats = _stats_probe(url, featuretable, "short_stats", signals=(("samples", "samples"),))
    with pytest.raises(ValueError, match="has no median for feature column"):
        BipolarFeaturetable(
            datalake=url, spec=dict(upstream=featuretable, stats_probe=stats), tag="short").tablet(0)


def test_bipolar_refuses_to_build_against_an_unbuilt_stats_probe(tmp_path):
    url = str(tmp_path)
    featuretable = _feature_table(url, "unbuilt_features")
    stats = _stats_probe(url, featuretable, "unbuilt_stats")
    tablet = BipolarFeaturetable(
        datalake=url, spec=dict(upstream=featuretable, stats_probe=stats), tag="unbuilt").tablet(0)
    # build() asks its VAR datablocks before building, and names the one that is not.
    with pytest.raises(ValueError, match="'stats_probe': False"):
        tablet.build()


def test_custom_features_mapping(tmp_path):
    url = str(tmp_path)
    sampletablet = DummySampleTablet(datalake=url, tag="samples_cust").build()
    eval_factory = DummyModelEvaluatorFactory(spec=dict(capture_final=True))

    featuretab = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=eval_factory,
            feature_for_column={"custom_output": "final"},
            collator=sample_collator(),
        ),
        device="cpu",
        tag="features_cust",
    ).build()

    assert featuretab.slices() == ("features",)
    res = featuretab.data(("features", "custom_output"))
    assert res["features"]["custom_output"].shape == (10, 8)


def test_signal_selection(tmp_path):
    url = str(tmp_path)
    sampletablet = DummySampleTablet(datalake=url, tag="samples_sig").build()
    eval_factory = DummyModelEvaluatorFactory(spec=dict(capture_final=True))

    featuretab = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=eval_factory,
            collator=sample_collator(),
        ),
        device="cpu",
        tag="features_sig",
    ).build()

    assert featuretab.valid()
    res = featuretab.data(("features", "final"))
    assert res["features"]["final"].shape == (10, 8)


def test_datacollator():
    from dbx.datatables import Datacollator

    collator = Datacollator(
        spec=dict(columns={'signals': [("samples", "samples"), ("extra", "extra")], 'labels': [("labels", "labels")]})
    )

    batch_datapoints = [
        {
            "samples": {"samples": np.ones((5, 4), dtype=np.float32)},
            "extra": {"extra": np.zeros((5, 4), dtype=np.float32)},
            "labels": {"labels": np.int64(1)},
        },
        {
            "samples": {"samples": np.ones((5, 4), dtype=np.float32) * 2},
            "extra": {"extra": np.zeros((5, 4), dtype=np.float32) * 2},
            "labels": {"labels": np.int64(0)},
        },
    ]

    signals, labels = collator(batch_datapoints)
    assert signals.shape == (2, 5, 2, 4)  # batch=2, tokens=5, signals=2, d=4
    assert labels.shape == (2, 1, 1, 1)

    # Test length trimming
    c_len = Datacollator(
        spec=dict(columns={'signals': [("samples", "samples")], 'labels': [("labels", "labels")]}, length=2)
    )
    len_signals, _ = c_len(batch_datapoints)
    assert len_signals.shape == (2, 5, 1, 2)  # last dim trimmed to 2

    # signal_only is how a CALLER wants the output shaped, not part of what the
    # collator is, so it is a call argument rather than spec.
    c_one = Datacollator(
        spec=dict(columns={'signals': [("samples", "samples")], 'labels': [("labels", "labels")]})
    )

    # A tuple, always -- never a dict keyed by names three files had to agree on.
    out = c_one(batch_datapoints)
    assert isinstance(out, tuple) and len(out) == 2

    # signal_only hands back the one array bare, not a tuple of one.
    out_sig = c_one(batch_datapoints, signal_only=True)
    assert isinstance(out_sig, np.ndarray)
    assert out_sig.shape == (2, 5, 1, 4)

    # With no labels declared the tuple is still a tuple, of length one.
    c_nolabel = Datacollator(spec=dict(columns={'signals': [("samples", "samples")], 'labels': []}))
    assert len(c_nolabel(batch_datapoints)) == 1


def test_datacollator_without_labels():
    """No `labels` role, or one that is None: a collator of signals alone reads no label slice."""
    from dbx.datatables import Datacollator

    rows = [{"samples": {"samples": np.ones((5, 4), dtype=np.float32) * i}} for i in range(2)]
    for c in (Datacollator(spec=dict(columns={'signals': [("samples", "samples")]})),
              Datacollator(spec=dict(columns={'signals': [("samples", "samples")], 'labels': None}))):
        assert not c.var.columns.get('labels') and c.label_pairs == ()
        assert c.slices() == ["samples"]
        out = c(rows)
        assert isinstance(out, tuple) and len(out) == 1 and out[0].shape == (2, 5, 1, 4)
        assert c(rows, signal_only=True).shape == (2, 5, 1, 4)
        batch = {"samples": {"samples": np.stack([r["samples"]["samples"] for r in rows])}}
        assert c(batch)[0].shape == (2, 5, 4)


def test_a_labelless_collator_is_refused_by_a_classifier():
    """A probe that fits labels says so, rather than fitting nothing."""
    from dbx.datatables import Datacollator
    from dbx.probes import label_vector

    c = Datacollator(spec=dict(columns={'signals': [("samples", "samples")]}))
    with pytest.raises(ValueError, match="one label column"):
        label_vector(c, {"samples": {"samples": np.zeros((2, 4))}})


def test_datacollator_slices_are_deterministic():
    """`slices` is splatted into dataset()/data(), where position decides the
    zip order, so it must not come from a set: str hashing is seeded per
    process and the order would differ between workers and between reruns."""
    from dbx.datatables import Datacollator

    collator = Datacollator(
        spec=dict(columns={'signals': [("zeta", "a"), ("alpha", "b"), ("zeta", "c")], 'labels': [("mu", "y")]})
    )
    assert collator.slices() == ["zeta", "alpha", "mu"]


def test_datacollator_refuses_a_missing_column():
    """No silent fallback: a wrong column name used to select an arbitrary
    array via next(iter(...)) and the build wrote it as the real feature."""
    from dbx.datatables import Datacollator

    collator = Datacollator(spec=dict(columns={'signals': [("samples", "nope")], 'labels': []}))
    rows = [{"samples": {"samples": np.ones((2, 2), dtype=np.float32)}}]
    with pytest.raises(KeyError, match="has no column 'nope'"):
        collator(rows)


def test_featuretablet_evaluator_use_dataset(tmp_path):
    url = str(tmp_path)
    sampletablet = DummySampleTablet(datalake=url, tag="samples_str").build()

    eval_factory = DummyModelEvaluatorFactory(spec=dict(capture_final=True))

    featuretablet_bulk = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=eval_factory,
            collator=sample_collator(),
        ),
        device="cpu",
        evaluator_use_dataset=False,
        tag="features_bulk",
    ).build()

    featuretablet_stream = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=eval_factory,
            collator=sample_collator(),
        ),
        device="cpu",
        evaluator_use_dataset=True,
        evaluator_dataloader_kwargs={"num_workers": 0},
        tag="features_stream",
    ).build()

    assert featuretablet_stream.evaluator_use_dataset is True
    assert featuretablet_stream.evaluator_dataloader_kwargs == {"num_workers": 0}
    assert featuretablet_stream.valid()

    data_bulk = featuretablet_bulk.data(("features", "final"))["features"]["final"]
    data_stream = featuretablet_stream.data(("features", "final"))["features"]["final"]
    np.testing.assert_allclose(np.squeeze(data_stream), np.squeeze(data_bulk))


def test_featuretable_evaluator_use_dataset(tmp_path):
    url = str(tmp_path)
    sampletable = DummySampleTable(
        datalake=url,
        spec=dict(samples_per_tablet=5),
        tag="sample_table_str",
    ).build()

    eval_factory = DummyModelEvaluatorFactory(spec=dict(capture_final=True))

    featuretable_stream = Featuretable(
        datalake=url,
        spec=dict(
            upstream=sampletable,
            evaluator_factory=eval_factory,
            collator=sample_collator(),
        ),
        devices=["cpu"],
        evaluator_use_dataset=True,
        evaluator_dataloader_kwargs={"num_workers": 0},
        tag="feature_table_str",
    ).build()

    assert featuretable_stream.evaluator_use_dataset is True
    assert featuretable_stream.evaluator_dataloader_kwargs == {"num_workers": 0}
    tablet0 = featuretable_stream.tablet(0)
    assert tablet0.evaluator_use_dataset is True
    assert tablet0.evaluator_dataloader_kwargs == {"num_workers": 0}

    feat_data = featuretable_stream.data(("features", "final"), concat=True)
    assert np.squeeze(feat_data["features"]["final"]).shape == (10, 8)


class FeaturesNamedSampleTablet(DummySampleTablet):
    """A sample tablet whose own slice is called 'features' -- the one name a
    Featuretablet cannot borrow, because it owns that name itself."""

    TOPICS = {"features": SLICETOPIC, "labels": SLICETOPIC}

    def __build__(self):
        specs = {
            "features": {"samples": "ndarray:float32"},
            "labels": {"labels": "int64"},
        }
        with self.slice_writers(specs) as writers:
            for i in range(self.var.n_samples):
                writers["features"].write({"samples": np.arange(4, dtype=np.float32) + i})
                writers["labels"].write({"labels": np.int64(i % 2)})
        return self


def test_an_upstream_slice_named_features_is_refused(tmp_path):
    """A row is keyed by slice name, so the tablet's own 'features' and an
    upstream 'features' have no way to both appear in one.  Silently
    preferring either is how a caller reads features believing it asked for
    samples, so this is an error rather than a precedence rule."""
    url = str(tmp_path)
    sampletablet = FeaturesNamedSampleTablet(datalake=url, tag="clash_samples").build()

    featuretab = Featuretablet(
        datalake=url,
        spec=dict(
            upstream=sampletablet,
            evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=Datacollator(spec=dict(columns={'signals': [("features", "samples")], 'labels': [("labels", "labels")]})),
            feature_for_column={"final": "final"},
        ),
        device="cpu",
        tag="clash_features",
    )

    with pytest.raises(KeyError, match="which this datablock also owns"):
        featuretab.dataset()
    with pytest.raises(KeyError, match="which this datablock also owns"):
        featuretab.data("labels")


if __name__ == "__main__":
    import sys
    dbx.databits.gitwrkreposetup = lambda *a, **k: None
    sys.exit(pytest.main([__file__]))


def test_a_collator_quotes_as_a_datablock_not_as_a_function():
    """`dbx.quote(collator)` asked callable() first, and a Datacollator is callable.

    It then tried to render the INSTANCE as a function, by a __qualname__ it
    does not have -- which is how a pipeline passing `collator=dbx.quote(c)`
    died before building anything.
    """
    import dbx
    from dbx.datatables import Datacollator

    c = Datacollator(spec=dict(columns={'signals': [("features", "feature_final")]}))
    assert callable(c)
    assert dbx.quote(c) == c.quote()
    assert dbx.eval(dbx.quote(c)).hash == c.hash
    # ... and as an argument to a quoted call, which goes through quote() too.
    assert c.quote() in dbx.quotefn("some.pipeline", collator=c).replace('\\"', '"')
    # A CLASS still renders as the call it names.
    assert dbx.quote(Datacollator, spec={}).startswith("$dbx.datatables.Datacollator(")


def test_a_callable_instance_that_cannot_quote_itself_is_refused_by_name():
    """No __qualname__ and no .quote(): nothing could rebuild it, and the error says so."""
    import dbx

    class Evaluator:
        def __call__(self, x):
            return x

    for attempt in (lambda: dbx.quote(Evaluator()),
                    lambda: dbx.quotefn(Evaluator()),
                    lambda: dbx.quotefn("some.fn", Evaluator())):
        with pytest.raises(TypeError, match="cannot quote a Evaluator instance"):
            attempt()
    # A function and a class still render as the calls they name.
    assert dbx.quote(len, 3) == "$builtins.len(3)"
    assert dbx.quote(Evaluator).endswith("Evaluator()")


def _bipolar_table(url):
    featuretable = _feature_table(url, "feature_table")
    stats = _stats_probe(url, featuretable, "stats_table").build()
    return BipolarFeaturetable(datalake=url, spec=dict(upstream=featuretable, stats_probe=stats),
                               devices=["cpu"], tag="bipolar_table").build()


@pytest.mark.parametrize("threshold", [0.2, 0.5, 1.0])
def test_ternary_keeps_rows_that_agree_with_a_decided_bag(tmp_path, threshold):
    from dbx.featuretables import TernaryFeaturetable
    url = str(tmp_path)
    bipolar = _bipolar_table(url)
    ternary = TernaryFeaturetable(datalake=url, spec=dict(upstream=bipolar, bag_threshold=threshold),
                                  devices=["cpu"], tag="ternary_table").build()
    assert ternary.n_tablets == bipolar.n_tablets
    assert "bipolar" in ternary.slices(recursive=True) and set(ternary.slices()) == {"ternary"}
    for i in range(ternary.n_tablets):
        tablet = ternary.tablet(i)
        x = bipolar.tablet(i).data(("bipolar", "final"))["bipolar"]["final"]
        t = tablet.data(("ternary", "final"))["ternary"]["final"]
        bag = tablet.bag("final")
        mean = x.astype(float).mean(axis=0)
        np.testing.assert_allclose(bag["mean"], mean, rtol=1e-6)
        sign = np.where(np.abs(mean) >= threshold, np.sign(mean), 0)
        np.testing.assert_array_equal(bag["sign"], sign)
        assert int(bag["n_rows"]) == len(x)
        np.testing.assert_array_equal(t, np.where((sign != 0) & (x == sign), x, 0))
        assert set(np.unique(t)).issubset({-1, 0, 1})


def test_ternary_refuses_a_threshold_outside_the_unit_interval(tmp_path):
    from dbx.featuretables import TernaryFeaturetablet
    url = str(tmp_path)
    bipolar = _bipolar_table(url)
    with pytest.raises(ValueError, match="bag_threshold"):
        TernaryFeaturetablet(datalake=url, spec=dict(upstream=bipolar.tablet(0), bag_threshold=0.0))


def test_a_feature_table_refuses_devices_it_cannot_see_before_building(tmp_path):
    """devices naming a GPU the process lacks fail at build(), first -- not in a worker, minutes in."""
    url = str(tmp_path)
    samples = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="devices_samples").build()
    table = Featuretable(datalake=url, tag="devices", devices=["cuda:7"], spec=dict(
        upstream=samples, evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
        collator=sample_collator()))
    with pytest.raises((RuntimeError, ValueError), match="devices="):
        table.build()
    assert not table.valid() and not table.valid_tablet(0)


def test_feature_evaluation_queues_off_the_devices_and_the_rest_off_n_workers(tmp_path):
    """The tablets are built one worker per device; n_workers is everything else's."""
    url = str(tmp_path)
    samples = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="queue_samples").build()

    def table(devices, **kw):
        return Featuretable(datalake=url, tag="queue", devices=devices, n_workers=5, spec=dict(
            upstream=samples, evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=sample_collator()), **kw)

    two = table(["cpu", "cpu"], parallelization="multithreading")
    assert two._build_executor_("t").n_workers == 2
    assert two.executor_cls(**two._executor_kwargs_(tag="t")).n_workers == 5
    one = table(["cpu"]).build()      # its checks at n_workers=5, its one device's evaluation inline
    assert one.valid() and all(one.tablet(i).valid() for i in range(one.n_tablets))
    assert one.data(("features", "final"), concat=True)["features"]["final"].shape == (10, 8)


def test_streaming_and_dataloader_kwargs_are_the_old_names_of_the_evaluator_ones(tmp_path):
    """Taken, with a warning, by a table and a tablet alike -- and refused beside the new names."""
    url = str(tmp_path)
    samples = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="old_samples")
    spec = dict(upstream=samples, evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
                collator=sample_collator())
    with pytest.warns(FutureWarning, match="streaming= is now evaluator_use_dataset="):
        old = Featuretable(datalake=url, tag="old", devices=["cpu"], spec=spec,
                           streaming=True, dataloader_kwargs={"num_workers": 0})
    new = Featuretable(datalake=url, tag="old", devices=["cpu"], spec=spec,
                       evaluator_use_dataset=True, evaluator_dataloader_kwargs={"num_workers": 0})
    assert old.hash == new.hash and old.quote() == new.quote()
    assert old.tablet(0).evaluator_use_dataset is True
    assert old.tablet(0).evaluator_dataloader_kwargs == {"num_workers": 0}
    with pytest.raises(TypeError, match="pass evaluator_use_dataset= alone"):
        Featuretable(datalake=url, tag="old", devices=["cpu"], spec=spec, streaming=True, evaluator_use_dataset=True)


def test_device_and_worker_parallelization_each_fall_back_to_parallelization(tmp_path):
    """device_parallelization runs the evaluation, worker_parallelization the rest; parallelization either one not given."""
    from dbx.databits import MultiprocessingCallableExecutor, MultithreadingCallableExecutor
    url = str(tmp_path)
    samples = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="par_samples").build()

    def table(**kw):
        return Featuretable(datalake=url, tag="par", devices=["cpu", "cpu"], n_workers=5, spec=dict(
            upstream=samples, evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=sample_collator()), **kw)

    def build_cls(t):
        return type(t._build_executor_("t"))

    # Neither: several devices are processes, and the rest inline.
    neither = table()
    assert build_cls(neither) is MultiprocessingCallableExecutor and neither.executor_cls.__name__ == "InlineCallableExecutor"
    # parallelization alone names both.
    both = table(parallelization="multithreading")
    assert build_cls(both) is MultithreadingCallableExecutor and both.executor_cls is MultithreadingCallableExecutor
    # Each overrides it for its own passes.
    split = table(parallelization="multiprocessing", device_parallelization="multithreading",
                  worker_parallelization="inline")
    assert build_cls(split) is MultithreadingCallableExecutor and split.executor_cls.__name__ == "InlineCallableExecutor"
    assert split._worker_executor_cls_().__name__ == "InlineCallableExecutor"
    # The passes over the datablocks run on the worker one.
    assert table(device_parallelization="multithreading", worker_parallelization="multithreading").build().valid()
    with pytest.raises(ValueError, match="worker_parallelization"):
        table(worker_parallelization="threads")
    with pytest.raises(ValueError, match="device_parallelization"):
        table(device_parallelization="threads")


def test_device_and_worker_work_stealing_each_fall_back_to_work_stealing(tmp_path):
    url = str(tmp_path)
    samples = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="ws_samples").build()

    def stealing(**kw):
        t = Featuretable(datalake=url, tag="ws", devices=["cpu", "cpu"], parallelization="multithreading", spec=dict(
            upstream=samples, evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=sample_collator()), **kw)
        return t._build_executor_("t").work_stealing, t.executor_cls(**t._executor_kwargs_(tag="t")).work_stealing

    assert stealing() == (False, False)
    assert stealing(work_stealing=True) == (True, True)
    assert stealing(work_stealing=True, device_work_stealing=False) == (False, True)
    assert stealing(work_stealing=True, worker_work_stealing=False) == (True, False)
    assert stealing(device_work_stealing=True) == (True, False)
    assert stealing(worker_work_stealing=True) == (False, True)


def test_the_parallelizations_are_in_the_quote_only_when_given(tmp_path):
    """Operational: in no hash, and in the quote only when set -- every stack's quote is as it was."""
    url = str(tmp_path)
    samples = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="quote_samples")

    def table(**kw):
        return Featuretable(datalake=url, tag="quote", devices=["cpu"], spec=dict(
            upstream=samples, evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=sample_collator()), **kw)

    plain, given = table(), table(worker_parallelization="multithreading", device_parallelization="inline",
                                  worker_work_stealing=False, device_work_stealing=False)
    assert plain.hash == given.hash
    for name in ("worker_parallelization", "device_parallelization", "worker_work_stealing", "device_work_stealing"):
        assert name not in plain.quote() and name in given.quote()


def test_a_built_feature_table_builds_where_its_devices_are_not(tmp_path):
    """Devices are asked for only when features are evaluated: a table already built, or adopted, needs none.

    A deep feature clip computed on GPUs is part of every tree built on it -- a core, a probe -- and
    those are built on machines without GPUs, where its build has nothing to evaluate.
    """
    url = str(tmp_path)
    built = _feature_table(url, "feature_table")
    absent = [f"cuda:{torch.cuda.device_count() + 7}"]
    elsewhere = Featuretable(datalake=url, spec=built.spec, devices=absent, tag="feature_table")
    assert elsewhere.hash == built.hash
    assert elsewhere.build().valid()
    unbuilt = Featuretable(datalake=str(tmp_path / "other"), spec=built.spec, devices=absent, tag="unbuilt")
    with pytest.raises((RuntimeError, ValueError), match="CUDA"):
        unbuilt.build()
