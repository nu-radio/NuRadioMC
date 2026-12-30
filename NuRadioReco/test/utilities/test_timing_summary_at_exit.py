"""
The module timing summary printed at exit (``NuRadioReco.modules.base.module``) must not raise
logging errors when the handler's stream is already closed, as under pytest's output capture.
"""
import os
import subprocess
import sys
import textwrap

import pytest

RUN_ONE_MODULE = textwrap.dedent("""
    import NuRadioReco.framework.event
    import NuRadioReco.framework.station
    from NuRadioReco.modules.base.module import register_run


    class dummyModule:
        @register_run()
        def run(self, evt, station, det):
            pass


    def run_one_module():
        evt = NuRadioReco.framework.event.Event(1, 1)
        station = NuRadioReco.framework.station.Station(11)
        evt.set_station(station)
        dummyModule().run(evt, station, None)
""")


def _run(args, cwd):
    env = dict(os.environ, NURADIO_TIMING="1")
    return subprocess.run([sys.executable] + args, cwd=cwd, env=env, capture_output=True, text=True, timeout=300)


def test_no_logging_error_under_pytest(tmp_path):
    test_file = tmp_path / "test_dummy.py"
    test_file.write_text(RUN_ONE_MODULE + "\n\ndef test_dummy():\n    run_one_module()\n")

    result = _run(["-m", "pytest", "-q", "-p", "no:cacheprovider", str(test_file)], tmp_path)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "Logging error" not in result.stdout + result.stderr


def test_summary_printed_at_exit(tmp_path):
    script = tmp_path / "script.py"
    script.write_text(RUN_ONE_MODULE + "\nrun_one_module()\n")

    result = _run([str(script)], tmp_path)

    assert result.returncode == 0, result.stderr
    assert "Module timing" in result.stdout + result.stderr
    assert "Logging error" not in result.stdout + result.stderr


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
