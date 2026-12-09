"""`quote`, `repr` and `cite` of a VAR field holding a container -- tuple, list, dict -- of datablocks.

Each datablock element is written as the datablock's own quote, repr or cite,
not as `Datablock.__repr__` (every spec value stringified, every operational
kwarg, one line), and the whole stays evaluable back to the same hash.
"""
from dataclasses import dataclass

import pytest

from dbx import DATAFILE
from dbx.datablocks import Datablock
from dbx.databits import eval as dbx_eval


@pytest.fixture(autouse=True)
def setup_env(monkeypatch, tmp_path):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    monkeypatch.setenv('DBX_DATALAKE', str(tmp_path))


class Leaf(Datablock):
    TOPICS = {'out': DATAFILE('out.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        x: int = 1
        name: str = 'a'
        adapter: object = None


class Many(Datablock):
    TOPICS = {'out': DATAFILE('out.txt')}

    @dataclass
    class VAR(Datablock.VAR):
        evals: tuple = ()
        ones: list = ()
        keyed: dict = None
        one: object = None
        label: str = 'z'


def _many_():
    return Many(
        spec=dict(
            evals=(Leaf(spec=dict(x=2)), Leaf(spec=dict(name='b'))),
            ones=[Leaf(spec=dict(x=3))],
            keyed={'k': Leaf(spec=dict(x=4))},
            one=Leaf(),
            label='lab',
        ),
        tag='t',
    )


def _assert_elements_(dblk, many):
    assert dblk.hash == many.hash
    assert isinstance(dblk.var.evals, tuple)
    assert [type(e) for e in dblk.var.evals] == [Leaf, Leaf]
    assert [e.hash for e in dblk.var.evals] == [e.hash for e in many.var.evals]
    assert isinstance(dblk.var.ones, list) and dblk.var.ones[0].hash == many.var.ones[0].hash
    assert dblk.var.keyed['k'].hash == many.var.keyed['k'].hash
    assert dblk.var.label == 'lab'


@pytest.mark.parametrize('pretty', [False, True])
def test_quote_round_trip(pretty):
    many = _many_()
    quote = many.quote(pretty=pretty)
    assert "'None'" not in quote and "\"'a'\"" not in quote
    _assert_elements_(dbx_eval(quote), many)


def test_repr_round_trip():
    many = _many_()
    _assert_elements_(dbx_eval(many.repr()), many)


@pytest.mark.parametrize('pretty', [False, True])
def test_cite_round_trip(pretty):
    many = _many_()
    _assert_elements_(dbx_eval(many.cite(pretty=pretty)), many)


def test_cite_layout():
    cite = _many_().cite()
    for bad in ('info=', 'storage_options=', "'None'"):
        assert bad not in cite
    lines = cite.splitlines()
    i = lines.index("        'evals': (")
    assert lines[i + 1] == f"            ${Leaf.__module__}.Leaf("
    assert lines[i + 2].startswith('                ')
    assert "        )," in lines[i:]
    assert "        'ones': [" in lines
    assert "        'keyed': {" in lines
    assert f"            'k': ${Leaf.__module__}.Leaf(" in lines


def test_one_tuple_keeps_its_comma():
    many = Many(spec=dict(evals=(Leaf(),)))
    assert dbx_eval(many.quote()).var.evals[0].hash == Leaf().hash
    assert isinstance(dbx_eval(many.quote()).var.evals, tuple)
    assert dbx_eval(many.cite()).hash == many.hash
