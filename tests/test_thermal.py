import subprocess
import sys

from cudaintosh.thermal import STATES, thermal_name, thermal_state


def test_thermal_state_is_a_known_level():
    assert 0 <= thermal_state() < len(STATES)
    assert thermal_name() in STATES


def test_a_new_process_reads_the_same_level():
    # The level comes from a system-wide notification, so a long-lived process and a new one agree (NSProcessInfo,
    # used before, kept a stale value in processes without a run loop). Read twice around the child in case the
    # level changes in between.
    before = thermal_state()
    child = subprocess.run([sys.executable, "-c", "from cudaintosh.thermal import thermal_state; print(thermal_state())"],
                           capture_output=True, text=True, check=True)
    after = thermal_state()
    assert int(child.stdout) in {before, after}
