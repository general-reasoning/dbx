"""hyp's `view`: a datablock's DATADICTs found at their recorded paths, laid out as tables and plots, in a window."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import pytest
import yaml

pygame = pytest.importorskip("pygame", reason="hyp is the [hyp] extra")

from dbx.datablocks import DATADICT, DATADIR, Datablock
from hyp import thinkview, topicview

pygame.init()


@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')


class Trained(Datablock):
    TOPICS = {'config': DATADICT('config.yaml', lr='float'),
              'summary': DATADIR(DATADICT('summary.yaml', steps='int', train='dict', table='list'),
                                 DATADICT('curves.npz', train_step='ndarray', train_loss='ndarray'),
                                 doc='the run, summarized')}

    def __build__(self):
        with open(self.path('config', ensure_dirpath=True), 'w') as f:
            yaml.safe_dump({'lr': 1e-4}, f)
        root = self.path('summary', ensure_dirpath=True)
        os.makedirs(root, exist_ok=True)
        with open(os.path.join(root, 'summary.yaml'), 'w') as f:
            yaml.safe_dump({'steps': 3, 'train': {'first_loss': 0.7, 'final_loss': 0.1},
                            'table': [{'agreement': 0.5, 'question': 'lanes'}, {'agreement': 0.9, 'question': 'lights'}]}, f)
        np.savez(os.path.join(root, 'curves.npz'), train_step=np.arange(1, 4), train_loss=np.array([0.7, 0.3, 0.1]),
                 val_step=np.array([2]), val_accuracy_by_question=np.array([[0.5, 0.9]]), questions=np.array(['lanes', 'lights']))


@pytest.fixture
def entry(tmp_path):
    dblk = Trained(datalake=str(tmp_path))
    dblk.build()
    return dblk.buildjournal(event='build:end').get(0)


def test_every_datadict_is_found_at_its_recorded_path_a_directorys_too(entry):
    found = topicview.datadicts(entry)
    assert [name for name, _, _ in found] == ['config', 'summary/summary.yaml', 'summary/curves.npz']
    assert all(os.path.isfile(path) for _, path, _ in found)


def test_keys_are_tabled_in_the_schemas_order_and_arrays_plotted_against_their_step(entry):
    text, images = topicview.document(entry)
    assert '| steps | 3 |' in text and '| train.final_loss | 0.1 |' in text
    assert text.index('steps') < text.index('train.first_loss') < text.index('### table')
    assert '| question | agreement |' in text, "the column naming each row comes first"
    assert set(images) == {'summary/curves.npz:train_loss', 'summary/curves.npz:val_accuracy_by_question'}, \
        "a step is the x of its prefix's arrays, and labels label: neither is plotted of its own"
    assert '![train_loss](summary/curves.npz:train_loss)' in text
    assert all(png.startswith(b'\x89PNG') for png in images.values())


def test_only_the_datadicts_named_are_laid_out(entry):
    text, images = topicview.document(entry, ('config',))
    assert '## config' in text and 'summary' not in text and not images


def test_a_dict_too_large_to_table_is_shown_as_its_yaml_after_the_rest():
    big = {f"q{i}": {'a': i, 'b': {'c': i}} for i in range(topicview.LEAVES_MAX)}
    parts = topicview.lay_out({'questions': big, 'clips': 2}, [], 'summary', {})
    assert parts[0] == '| key | value |\n|---|---|\n| clips | 2 |'
    assert parts[-1].startswith('```yaml\nq0:')


def test_an_image_alone_in_its_paragraph_is_drawn_from_the_documents_images(entry):
    text, images = topicview.document(entry)
    doc = thinkview.MarkdownDoc(text, images=images)
    shown = [b for b in doc.blocks if b.kind == 'image']
    assert [b.text for b in shown] == sorted(images)
    laid = doc.layout(900, 1.0)
    assert laid.height > 200
    missing = thinkview.MarkdownDoc('![a plot](nowhere)')
    assert missing.blocks[0].kind == 'image'
    missing.layout(900, 1.0)  # its caption, in its place


def test_a_doc_viewer_draws_below_the_header_of_the_one_it_was_opened_over(entry):
    text, images = topicview.document(entry)
    surf = pygame.Surface((1200, 800))
    font = thinkview.FONTS.get(15)
    under = thinkview.DocViewer('under')
    under.draw(surf, font, font)
    over = thinkview.DocViewer('view summary')
    over.over, over.inset = under, 28
    over.set_doc(thinkview.MarkdownDoc(text, images=images))
    over.draw(surf, font, font)
    assert over.rect.top == under.header_bottom + 6
    ev = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE, mod=0, unicode='')
    assert over.handle(ev) == 'close'


class PerRecording(Datablock):
    TOPICS = {'gradients': DATADIR(DATADICT('{recording}.npz', saliency='ndarray'), DATADICT('shares.yaml', n='int'))}

    def __build__(self):
        root = self.path('gradients', ensure_dirpath=True)
        os.makedirs(root, exist_ok=True)
        for recording in ('r1', 'r2'):
            np.savez(os.path.join(root, f'{recording}.npz'), saliency=np.arange(3.0))
        with open(os.path.join(root, 'shares.yaml'), 'w') as f:
            yaml.safe_dump({'n': 2}, f)


def test_a_patterns_files_are_each_found_once_listed_and_laid_out_by_the_patterns_name(tmp_path):
    dblk = PerRecording(datalake=str(tmp_path))
    dblk.build()
    entry = dblk.buildjournal(event='build:end').get(0)
    assert [n for n, _, _ in topicview.datadicts(entry)] == ['gradients/{recording}.npz', 'gradients/shares.yaml']
    found = topicview.datadicts(entry, entry.pretty._fs_(entry))
    assert [n for n, _, _ in found] == ['gradients/r1.npz', 'gradients/r2.npz', 'gradients/shares.yaml']
    assert all(os.path.isfile(path) for _, path, _ in found)
    text, _ = topicview.document(entry, ('gradients/{recording}.npz',))
    assert '## gradients/r1.npz' in text and '## gradients/r2.npz' in text and 'shares' not in text


class InSubdirs(Datablock):
    TOPICS = {'grads': DATADIR({'shares': (DATADICT('{r}.npz', g='ndarray'),)})}

    def __build__(self):
        root = os.path.join(self.path('grads', ensure_dirpath=True), 'shares')
        os.makedirs(root, exist_ok=True)
        for r in ('r1', 'r2'):
            np.savez(os.path.join(root, f'{r}.npz'), g=np.arange(20.0))


def test_a_datadict_in_a_subdirectory_of_a_datadir_is_found(tmp_path):
    """A DATADIR keeps a subdirectory as `(name, children)`, not the dict it was declared as."""
    dblk = InSubdirs(datalake=str(tmp_path))
    dblk.build()
    entry = dblk.buildjournal(event='build:end').get(0)
    assert [name for name, _, _ in topicview.datadicts(entry)] == ['grads/shares/{r}.npz']
    text, _ = topicview.document(entry)
    assert 'r1.npz' in text and 'r2.npz' in text and 'Not read' not in text
