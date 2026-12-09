import os
import unittest
import pandas as pd
import fsspec
from dbx.datablocks import Datablock, BuildJournalEntry
from dbx.databits import fs_full_path

class TestAnchorKeyPath(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault('DBX_DIRTY_REPO_OK', '1')

    def test_datablock_anchorkeypath(self):
        class MyDatablock(Datablock):
            pass
        
        dblk = MyDatablock(datalake="/tmp/dbx_test")
        # Default keyby='tag_version_hash'; key includes version + hash components
        self.assertTrue(hasattr(dblk, 'anchorkey'))
        self.assertTrue(hasattr(dblk, 'anchorkeypath'))
        
        expected_anchorkey = os.path.join(dblk.anchor, dblk.key)
        self.assertEqual(dblk.anchorkey, expected_anchorkey)
        
        # anchorkeypath uses fs_full_path: for local fs, returns bare path
        expected_anchorkeypath = fs_full_path(
            dblk.fs, os.path.join(dblk.root, expected_anchorkey)
        )
        self.assertEqual(dblk.anchorkeypath, expected_anchorkeypath)
        # For local filesystem, fs_full_path should return the bare path
        self.assertFalse(dblk.anchorkeypath.startswith('file://'))

    def test_journal_entry_anchorkeypath_with_url(self):
        """BuildJournalEntry.anchorkeypath should derive root from url."""
        data = {
            'url': '/tmp/dbx_test',
            'anchor': 'my.module.MyDatablock',
            'hash': '12345abcde',
            'subhash': 'ab12cd34',
        }
        series = pd.Series(data)
        entry = BuildJournalEntry(series)
        
        # They are Datablock-shaped, so they live on the Datablock view, not on
        # the entry -- which would otherwise fall through to column lookup.
        self.assertFalse(hasattr(entry, 'anchorkey'))
        self.assertTrue(hasattr(entry.pretty, 'anchorkey'))
        self.assertTrue(hasattr(entry.pretty, 'anchorkeypath'))
        
        expected_anchorkey = os.path.join(data['anchor'], data['hash'][:8])
        self.assertEqual(entry.pretty.anchorkey, expected_anchorkey)
        
        fs, root = fsspec.url_to_fs(data['url'])
        expected_anchorkeypath = fs_full_path(fs, os.path.join(root, expected_anchorkey))
        self.assertEqual(entry.pretty.anchorkeypath, expected_anchorkeypath)

    def test_journal_entry_anchorkeypath_legacy_root(self):
        """BuildJournalEntry.anchorkeypath still works with legacy 'root' field."""
        data = {
            'root': '/tmp/dbx_test',
            'anchor': 'my.module.MyDatablock',
            'hash': '12345abcde',
            'subhash': 'ab12cd34',
        }
        series = pd.Series(data)
        entry = BuildJournalEntry(series)
        
        expected_anchorkey = os.path.join(data['anchor'], data['hash'][:8])
        expected_anchorkeypath = os.path.join(data['root'], expected_anchorkey)
        self.assertEqual(entry.pretty.anchorkeypath, expected_anchorkeypath)


if __name__ == "__main__":
    unittest.main()
