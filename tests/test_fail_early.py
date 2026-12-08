"""
Failing loudly, clearly and early: at the cause, not far from it.

A roll recorded under other identities vouches for nothing; a stack's
validation is its user's to choose; a datablock says why it is not valid; a
probe refuses, before any worker starts, to read tablets that are not valid;
and a VAR field that fails to evaluate says which field of which datablock.
"""
import os
import shutil
import sys
from dataclasses import dataclass

import pytest

sys.path.insert(0, os.path.dirname(__file__))
from test_datablock_specializations import grown, nomarkers, rekeyed  # noqa: E402,F401
from test_specializations import RowTablet  # noqa: E402
from test_probes import DummyModelEvaluatorFactory, DummySampleTable  # noqa: E402
from test_specializations import v1table  # noqa: E402

from dbx import FeatureAffineLogisticProbe  # noqa: E402
from dbx.datablocks import Datablock, InvalidDatablocksError  # noqa: E402
from dbx.datatables import Datacollator  # noqa: E402
from dbx import Featuretable  # noqa: E402


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class TestTheManifest:

    def test_tablets_that_moved_are_not_vouched_for(self, grown):
        # Built, with its roll; then every tablet re-keyed.
        table = v1table(grown, spec={'n': 3})
        assert table._read_roll_() is not None
        assert not table._datablocks_cross_checked_()
        assert not table.valid_tablets(parallelization='inline').any()

    def test_a_roll_under_other_identities_vouches_for_nothing(self, rekeyed):
        table = nomarkers(rekeyed)
        assert os.path.exists(table._roll_path_())
        assert not table._datablocks_cross_checked_()

    def test_clearing_datablocks_forgets_the_roll(self, rekeyed):
        nomarkers(rekeyed).build_datablocks()
        table = nomarkers(rekeyed)
        assert table._datablocks_cross_checked_()
        table.UNSAFE_clear_datablocks(indices=[1], clear_done=False, OVERRIDE=True)
        assert not nomarkers(rekeyed)._datablocks_cross_checked_()
        assert nomarkers(rekeyed).valid_tablets(parallelization='inline').tolist() == [True, False, True]

    def test_the_sample_is_datablock_0_and_the_rest_at_random(self, rekeyed, monkeypatch):
        nomarkers(rekeyed).build_datablocks()
        formed = []
        table = nomarkers(rekeyed, cross_check_datablocks=2, cross_check_seed=7)
        orig = type(table).datablock
        monkeypatch.setattr(type(table), 'datablock', lambda self, i: formed.append(i) or orig(self, i))
        assert table._datablocks_cross_checked_()
        assert formed[0] == 0 and len(formed) == 2 and formed[1] in (1, 2)

    def test_a_mismatch_anywhere_in_the_sample_is_caught(self, rekeyed):
        nomarkers(rekeyed).build_datablocks()
        table = nomarkers(rekeyed, cross_check_datablocks=3)
        path = table._roll_path_()
        lines = open(path).read().splitlines()
        lines[3] = lines[3] + '-moved'          # datablock 2, as the roll records it
        open(path, 'w').write('\n'.join(lines) + '\n')
        assert not table._datablocks_cross_checked_()


class TestValidation:

    def test_it_is_the_stacks_and_not_its_identity(self, rekeyed):
        assert nomarkers(rekeyed, validation='validate').hash == nomarkers(rekeyed).hash
        with pytest.raises(ValueError, match="validation must be one of"):
            nomarkers(rekeyed, validation='thorough')

    def test_valid_asks_every_datablock_behind_the_roll(self, rekeyed):
        nomarkers(rekeyed).build_datablocks()
        os.remove(nomarkers(rekeyed).tablet(1).path('rows'))    # behind the stack's back
        assert nomarkers(rekeyed).valid_tablets(parallelization='inline').all()          # cross_check cannot see it
        assert nomarkers(rekeyed, validation='valid').valid_tablets(parallelization='inline').tolist() == [True, False, True]

    def test_validate_fails_the_build_and_names_the_remedy(self, rekeyed, monkeypatch):
        nomarkers(rekeyed).build_datablocks()
        monkeypatch.setattr(RowTablet, '__validate__', lambda self, **kw: self.var.tablet_idx != 1)
        with pytest.raises(InvalidDatablocksError, match=r"(?s)1 of 3 datablocks.*fails validate\(\).*UNSAFE_clear_datablocks\(indices=\[1\]"):
            nomarkers(rekeyed, validation='validate').build()
        with pytest.raises(InvalidDatablocksError, match="fails validate"):
            nomarkers(rekeyed, validation='validate').specialize_tablets(parallelization='inline')

    def test_validate_undoes_an_adoption_that_fails_it(self, rekeyed, monkeypatch):
        # The tablets owe `extra`, so let them owe nothing: adopted, they are valid -- and then fail validate().
        monkeypatch.setattr(RowTablet, 'TOPICS', {'rows': 'rows.txt'})
        monkeypatch.setattr(RowTablet, 'VERSION', 2)
        monkeypatch.setattr(RowTablet, 'SPECIALIZATIONS', [
            Datablock.Specialization(spec={}, topics={'rows': 'rows.txt'}, version=1, note='v1')])
        monkeypatch.setattr(RowTablet, '__validate__', lambda self, **kw: False)
        with pytest.raises(InvalidDatablocksError,
                           match=r"(?s)resolves to fails validate\(\), and was not adopted.*without their specializations"):
            nomarkers(rekeyed, validation='validate').specialize_tablets(parallelization='inline')
        assert not nomarkers(rekeyed).tablets_redirected(parallelization='inline').any()
        # The remedy it names: built, not adopted -- and so passing validate(), were it not always False.
        monkeypatch.setattr(RowTablet, '__validate__', lambda self, **kw: self.valid())
        nomarkers(rekeyed, use_datablock_specializations=False).build_datablocks([0, 1, 2])
        table = nomarkers(rekeyed)
        assert not table.tablets_redirected(parallelization='inline').any()
        assert table.valid_tablets(parallelization='inline', validation='validate').all()


class TestWhyInvalid:

    def test_an_unadopted_tablet(self, rekeyed):
        why = nomarkers(rekeyed).tablet(0).why_invalid()
        assert "a specialization resolves for it and was never adopted" in why

    def test_an_adopted_tablet_that_owes(self, rekeyed):
        nomarkers(rekeyed).specialize_tablets(parallelization='inline')
        assert "owes ['extra']" in nomarkers(rekeyed).tablet(0).why_invalid()

    def test_a_tablet_never_built(self, tmp_path):
        assert "no specialization resolves" in nomarkers(tmp_path).tablet(0).why_invalid()

    def test_a_valid_tablet(self, rekeyed):
        nomarkers(rekeyed).build_datablocks()
        assert nomarkers(rekeyed).tablet(0).why_invalid() is None


def _probe(url):
    sampletable = DummySampleTable(datalake=url, spec=dict(samples_per_tablet=5), tag="sample_table").build()
    featuretable = Featuretable(
        datalake=url,
        spec=dict(
            upstream=sampletable,
            evaluator_factory=DummyModelEvaluatorFactory(spec=dict(capture_final=True)),
            collator=Datacollator(spec=dict(columns={'signals': [("samples", "samples")], 'labels': [("labels", "labels")]})),
        ),
        devices=["cpu"],
        tag="feature_table",
    ).build()
    from dbx.dataparts import DatatablePartition
    split = DatatablePartition(datalake=url, tag="split", spec=dict(
        datatable=featuretable, fractions=[0.5, 0.5], partition_slice='features', balance='tablets')).build()
    probe = FeatureAffineLogisticProbe(
        datalake=url,
        spec=dict(
            fit_table=split.part(0).pullback().build(),
            eval_table=split.part(1).pullback().build(),
            collator=Datacollator(spec=dict(columns={'signals': [("features", "final")], 'labels': [("labels", "labels")]}, recursive=True)),
        ),
        tag="log_probe",
    )
    return sampletable, probe


class TestAProbeChecksWhatItWillRead:

    def test_before_any_worker_starts(self, tmp_path):
        sampletable, probe = _probe(str(tmp_path))
        sampletable.UNSAFE_clear_datablocks('labels', indices=[1], OVERRIDE=True)
        with pytest.raises(InvalidDatablocksError, match=r"(?s)reading \['labels'\] from its tablets.*1 of \d+ datablocks.*tab_1"):
            probe.build()
        assert not probe.valid()

    def test_a_read_that_misses_says_why(self, tmp_path):
        # Removed behind the stack's back: a pullback's tablets are another table's, so its roll
        # vouches for none of them and every one is asked -- the probe refuses before any worker starts,
        # naming the tablet, rather than a read failing in one.
        sampletable, probe = _probe(str(tmp_path))
        tablet = sampletable.tablet(1)
        shutil.rmtree(tablet.path('labels'))
        with pytest.raises(InvalidDatablocksError, match=r"(?s)reading \['labels'\] from its tablets.*tab_1"):
            probe.build()


class Failing(Datablock):
    TOPICS = {'out': 'out.txt'}

    @dataclass
    class VAR(Datablock.VAR):
        label: str = "'x'"


def unknown_fold(name):
    raise ValueError(f"Unknown fold: {name}")


def test_a_field_that_fails_to_evaluate_says_which(tmp_path):
    # Raised by construction, which computes the identity -- in the traceback that
    # prompted this, from inside a log line's repr() of VAR.
    with pytest.raises(ValueError, match="Unknown fold: X") as info:
        Failing(datalake=str(tmp_path), spec={'label': "@test_fail_early.unknown_fold('X')"})
    assert any("while evaluating Failing.VAR.label = \"@test_fail_early.unknown_fold('X')\"" in n
               for n in getattr(info.value, '__notes__', []))
