import os
import pytest
from dbx.datablocks import Datablock
from dbx.journals import Datalog

# Mock Datalog to capture calls. `Datablock.log` makes a new view on each
# access, so the calls are kept on the class, not on any one view.
class MockDatalog(Datalog):
    calls = []

    def verbose(self, msg):
        self.calls.append(('verbose', msg))
        super().verbose(msg)

    def detailed(self, msg):
        self.calls.append(('detailed', msg))
        super().detailed(msg)

# Test Datablock subclass
class MyDatablock(Datablock):
    def __build__(self):
        pass

@pytest.fixture(autouse=True)
def setup_env(monkeypatch):
    monkeypatch.setenv('DBX_DATALAKE', '/tmp/dbx')
    monkeypatch.setenv('DBX_DIRTY_REPO_OK', '1')
    # Patch Datalog in dbx.datablocks module
    monkeypatch.setattr('dbx.datablocks.Datalog', MockDatalog)
    monkeypatch.setattr(MockDatalog, 'calls', [])

def _calls(dblk, level):
    return [msg for lvl, msg in MockDatalog.calls
            if lvl == level and 'Forming var from spec' in msg]

def test_verbose_var_false():
    """Verify that VERBOSE_VAR=False uses log.detailed for var formation."""
    class DatablockFalse(MyDatablock):
        VERBOSE_VAR = False

    b = DatablockFalse()
    # Trigger var formation
    _ = b.var

    # Check if 'detailed' was used for the section's >>>/<<< lines
    detailed_calls = _calls(b, 'detailed')
    assert detailed_calls == [">>>--- Forming var from spec", "<<<--- Forming var from spec"]

    # Check that 'verbose' was NOT used for this specific message
    assert len(_calls(b, 'verbose')) == 0

def test_verbose_var_true():
    """Verify that VERBOSE_VAR=True uses log.verbose for var formation."""
    class DatablockTrue(MyDatablock):
        VERBOSE_VAR = True

    b = DatablockTrue()
    # Trigger var formation
    _ = b.var

    # Check if 'verbose' was used for the section's >>>/<<< lines
    verbose_calls = _calls(b, 'verbose')
    assert verbose_calls == [">>>--- Forming var from spec", "<<<--- Forming var from spec"]

    # Check that 'detailed' was NOT used for this specific message
    assert len(_calls(b, 'detailed')) == 0

def test_verbose_var_missing():
    """Verify that missing VERBOSE_VAR defaults to False (log.detailed)."""
    b = MyDatablock()
    # MyDatablock doesn't define VERBOSE_VAR, so it inherits False from Datablock
    _ = b.var

    assert len(_calls(b, 'detailed')) == 2

def test_legacy_verbose_config_true():
    """The deprecated VERBOSE_CONFIG spelling still selects log.verbose."""
    class LegacyDatablock(MyDatablock):
        VERBOSE_CONFIG = True

    b = LegacyDatablock()
    _ = b.var

    assert len(_calls(b, 'verbose')) == 2
    assert len(_calls(b, 'detailed')) == 0
