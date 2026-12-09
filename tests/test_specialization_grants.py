"""
A topic granted from an older VERSION's builds, but by no specialization for a newer one, is warned of.

Each specialization is checked against the current VERSION, and the install fills a datablock from every past that
resolves, newest first: an older specialization still granting a topic supplies it, whatever the newer ones leave
out. So a bump that re-makes a topic has to drop it from every specialization.
"""
import warnings

import pytest

from dbx.datablocks import DATAFILE, SAME, Datablock, SpecializationGrantWarning

TOPICS = {'summary': DATAFILE('summary.yaml'), 'images': DATAFILE('images.png'), 'config': DATAFILE('config.yaml')}


def _sp(version, *redirect_topics):
    return Datablock.Specialization(spec={}, topics=TOPICS, version=version,
                                    redirect_topics=redirect_topics or None)


def _warnings(*specializations):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')

        class Highlights(Datablock):
            VERSION = '4'
            TOPICS = TOPICS
            SPECIALIZATIONS = list(specializations)
    return [str(w.message) for w in caught if issubclass(w.category, SpecializationGrantWarning)]


def test_an_older_version_granting_what_a_newer_one_leaves_out_is_warned_of_by_topic_and_both_versions():
    caught = _warnings(_sp('3', 'summary', 'config'), _sp('1', 'summary', 'images', 'config'))
    assert len(caught) == 1
    assert "the VERSION 1 specialization grants 'images', which the VERSION 3 one does not" in caught[0]
    assert "'summary'" not in caught[0] and "'config'" not in caught[0]


def test_the_newest_version_leaving_it_out_is_named():
    caught = _warnings(_sp('3', 'summary'), _sp('2', 'summary', 'images'), _sp('1', 'summary', 'images'))
    assert "the VERSION 1 specialization grants 'images', which the VERSION 3 one does not" in caught[0]
    assert "the VERSION 2 specialization grants 'images', which the VERSION 3 one does not" in caught[0]


def test_dropped_from_every_specialization_nothing_is_warned():
    assert _warnings(_sp('3', 'summary', 'config'), _sp('1', 'summary', 'config')) == []


def test_a_newer_version_granting_more_is_no_mistake():
    assert _warnings(_sp('3', 'summary', 'images', 'config'), _sp('1', 'summary')) == []


def test_a_version_is_the_union_of_its_specializations():
    """A second VERSION 3 specialization for partial copies, without the images, hides nothing of the first."""
    assert _warnings(_sp('3', 'summary', 'images', 'config'), _sp('3', 'summary', 'config'),
                     _sp('1', 'summary', 'images', 'config')) == []


def test_no_redirect_topics_grants_its_whole_declaration():
    assert _warnings(_sp('3', 'summary'), _sp('1')) and not _warnings(_sp('3'), _sp('1', 'summary'))


def test_topics_same_grants_todays_topics():
    same = Datablock.Specialization(spec={}, topics=SAME, version='1')
    caught = _warnings(_sp('3', 'summary', 'config'), same)
    assert "the VERSION 1 specialization grants 'images', which the VERSION 3 one does not" in caught[0]


def test_a_topic_no_longer_declared_is_not_compared():
    old = Datablock.Specialization(spec={}, topics={**TOPICS, 'gone': DATAFILE('gone.txt')}, version='1')
    assert _warnings(_sp('3', 'summary', 'images', 'config'), old) == []


def test_without_versions_or_redirecting_everything_nothing_is_compared():
    unversioned = Datablock.Specialization(spec={}, topics=TOPICS)
    everything = Datablock.Specialization(spec={}, topics=TOPICS, version='1', UNSAFE_redirect_all_topics=True)
    assert _warnings(_sp('3', 'summary'), unversioned, everything) == []


def test_a_subclass_inheriting_the_specializations_is_not_warned_again():
    with pytest.warns(SpecializationGrantWarning):
        class Highlights(Datablock):
            TOPICS = TOPICS
            SPECIALIZATIONS = [_sp('3', 'summary'), _sp('1', 'summary', 'images')]
    with warnings.catch_warnings():
        warnings.simplefilter('error', SpecializationGrantWarning)

        class Sub(Highlights):
            pass
