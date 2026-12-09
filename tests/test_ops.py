import unittest
import pickle
import os
from dbx.datablocks import Datablock

class MyTestDatablock(Datablock):
    VERSION = "v1"

class TestDatablockOps(unittest.TestCase):
    def test_ops_returns_getstate(self):
        dblk = MyTestDatablock(datalake="/tmp", my_param="hello", extra_val=123, revision="test")
        state = dblk.__getstate__()
        self.assertEqual(dblk.dfn, state)
        self.assertEqual(dblk.ops['my_param'], "hello")
        self.assertEqual(dblk.ops['extra_val'], 123)
        
    def test_defn_returns_all_args(self):
        dblk = MyTestDatablock(datalake="/tmp", my_param="hello", extra_val=123, info=True, revision="test")
        
        # ops drops explicit params like 'root', 'revision' and 'info'
        self.assertEqual(dblk.ops, {'my_param': 'hello', 'extra_val': 123})
        
        # dfn yields state consisting of ALL __init__ + **kwargs parameters
        defn = dblk.dfn
        self.assertEqual(defn['datalake'], "/tmp")
        self.assertEqual(defn['info'], True)
        self.assertEqual(defn['my_param'], "hello")
        self.assertEqual(defn['extra_val'], 123)
        self.assertIsNone(defn['anchor']) # verifying default property fallback

    def test_set_method_updates_ops(self):
        datablock1 = MyTestDatablock(datalake="/tmp/a", a=1, b=2, revision="test")
        datablock2 = datablock1.set(b=3, c=4)
        
        self.assertEqual(datablock2.ops['a'], 1)  # Preserved
        self.assertEqual(datablock2.ops['b'], 3)  # Overwritten
        self.assertEqual(datablock2.ops['c'], 4)  # Added
        self.assertEqual(datablock2.dfn['datalake'], "/tmp/a") # Preserved through definition
        
        # Verify old datablock is unchanged
        self.assertEqual(datablock1.ops['b'], 2)
        self.assertNotIn('c', datablock1.ops)

    def test_serialization(self):
        dblk = MyTestDatablock(datalake="/tmp/serialize", alpha="abc", x=10, revision="test")
        
        # Serialize
        serialized = pickle.dumps(dblk)
        
        # Deserialize
        deserialized = pickle.loads(serialized)
        
        # Assert ops are identical
        self.assertEqual(dblk.ops, deserialized.ops)
        self.assertEqual(deserialized.ops['alpha'], "abc")
        self.assertEqual(deserialized.ops['x'], 10)
        self.assertEqual(deserialized.dfn['datalake'], "/tmp/serialize")

    def test_legacy_kwargs_format_unpickling(self):
        # Manually mimic a state dict from an older version
        # Older version had explicit 'kwargs' and 'state' dicts
        old_state_dict = {
            'url': '/tmp/legacy',
            'kwargs': {'a': 100, 'b': 200},
            'state': {'c': 300},
            'anchor': None,
            'revision': 'test'
        }
        
        dblk = MyTestDatablock.__new__(MyTestDatablock)
        dblk.__setstate__(old_state_dict)
        
        self.assertEqual(dblk.ops['a'], 100)
        self.assertEqual(dblk.ops['b'], 200)
        self.assertEqual(dblk.ops['c'], 300)
        
        self.assertEqual(dblk.dfn['datalake'], '/tmp/legacy')

if __name__ == "__main__":
    unittest.main()
