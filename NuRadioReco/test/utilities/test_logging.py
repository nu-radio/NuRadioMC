"""
Tests for the log deduplication in ``NuRadioReco.utilities.logging``.
"""
import contextlib
import io
import logging

import pytest

from NuRadioReco.framework.event import Event
from NuRadioReco.framework.station import Station
from NuRadioReco.utilities.logging import (
    DeduplicatingStreamHandler, ErrorRecapHandler, enable_log_deduplication, log_context)


@contextlib.contextmanager
def isolated(logger):
    """Let ``logger`` log at INFO without propagating; restore its handlers, level and propagation afterwards."""
    saved = logger.handlers[:], logger.level, logger.propagate
    logger.propagate = False
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.handlers, logger.level, logger.propagate = saved


@pytest.fixture
def logged():
    """Yield a logger writing through a fresh ``DeduplicatingStreamHandler`` and its output stream."""
    stream = io.StringIO()
    handler = DeduplicatingStreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))

    logger = logging.getLogger("NuRadioReco.test_logging")
    with isolated(logger):
        logger.addHandler(handler)
        yield logger, handler, stream


def context(station=11, run=100, event=None, channel=None):
    return dict(station=station, run=run, event=event, channel=channel)


def test_repeats_are_suppressed_and_summarized(logged):
    logger, handler, stream = logged
    for run in (100, 101):
        for event in range(3):
            for channel in (0, 5):
                logger.warning("Channel %d is saturated", channel, extra=context(run=run, event=event, channel=channel))

    assert stream.getvalue() == "Channel 0 is saturated\n"

    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    handler.emit_summary()
    summary = stream.getvalue().splitlines()[1:]
    assert summary == [
        "NuRadioReco.test_logging: 'Channel %d is saturated' was repeated 11 more time(s):",
        "\tstation 11: 11x, 2 run(s) 100..101, 6 event(s) 0..2, channel(s) [0, 5]",
    ]


def test_optional_and_missing_context(logged):
    logger, handler, stream = logged
    for _ in range(3):
        logger.error("Run without trigger info", extra=dict(station=11, run=100))
        logger.warning("No context at all")

    handler.emit_summary()
    lines = stream.getvalue().splitlines()
    assert "\tstation 11: 2x, 1 run(s) 100..100" in lines
    assert "\tno station given: 2x" in lines


def test_below_dedup_level_is_always_emitted(logged):
    logger, handler, stream = logged
    logger.info("Info message")
    logger.info("Info message")
    handler.emit_summary()

    assert stream.getvalue() == "Info message\nInfo message\n"


def test_summary_resets(logged):
    logger, handler, stream = logged
    logger.warning("Repeated")
    handler.emit_summary()  # nothing repeated yet: no summary
    logger.warning("Repeated")
    logger.warning("Repeated")
    handler.emit_summary()
    logger.warning("Repeated")  # emitted again after the reset

    assert stream.getvalue().splitlines() == [
        "Repeated", "Repeated", "'Repeated' was repeated 1 more time(s):", "\tno station given: 1x", "Repeated"]


def test_close_emits_summary_once(logged):
    logger, handler, stream = logged
    logger.warning("Repeated")
    logger.warning("Repeated")
    handler.close()
    handler.close()

    assert stream.getvalue().count("was repeated") == 1


@pytest.fixture
def recapped():
    """Yield a logger writing through a fresh ``ErrorRecapHandler`` and its output stream."""
    stream = io.StringIO()
    handler = ErrorRecapHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))

    logger = logging.getLogger("NuRadioReco.test_logging_recap")
    with isolated(logger):
        logger.addHandler(handler)
        yield logger, handler, stream


def test_errors_are_recapped_with_counts(recapped):
    logger, handler, stream = recapped
    logger.warning("Only a warning")
    for channel in (3, 4, 5):
        logger.error("Channel %d is broken", channel)
    logger.critical("Giving up")

    assert stream.getvalue() == ""  # nothing is written before the recap

    handler.emit_recap()
    assert stream.getvalue().splitlines() == [
        "2 distinct error(s) occurred:",
        "\t3x NuRadioReco.test_logging_recap - Channel 3 is broken",
        "\t1x NuRadioReco.test_logging_recap - Giving up",
    ]


def test_close_emits_recap_once(recapped):
    logger, handler, stream = recapped
    handler.close()  # no errors: no recap
    assert stream.getvalue() == ""

    logger.error("Broken")
    handler.close()  # already closed once: no recap
    assert stream.getvalue() == ""


def test_recap_after_summary_at_shutdown(capsys):
    logger = logging.getLogger("NuRadioReco")
    old_handlers = list(logger.handlers)

    try:
        enable_log_deduplication(names=("NuRadioReco",), recap_errors=True)
        ours = [h for h in logger.handlers if type(h) in (DeduplicatingStreamHandler, ErrorRecapHandler)]
        assert [type(h) for h in ours] == [ErrorRecapHandler, DeduplicatingStreamHandler]  # creation order

        for _ in range(2):
            logging.getLogger("NuRadioReco.test_logging_shutdown").error("Broken")

        for handler in reversed(ours):  # logging.shutdown closes in reverse order of creation
            handler.close()
    finally:
        logger.handlers = old_handlers

    err = capsys.readouterr().err
    assert err.count("Broken") == 3  # emitted once, in the summary, in the recap
    assert err.index("was repeated") < err.index("distinct error(s) occurred")


def test_enable_again_closes_old_handlers(capsys):
    logger = logging.getLogger("NuRadioReco")
    old_handlers = list(logger.handlers)

    try:
        first = enable_log_deduplication(names=("NuRadioReco",), recap_errors=True)
        for _ in range(2):
            logging.getLogger("NuRadioReco.test_logging_again").error("Broken")

        second = enable_log_deduplication(names=("NuRadioReco",))
        assert first not in logger.handlers and second in logger.handlers
        assert not any(type(h) is ErrorRecapHandler for h in logger.handlers)
    finally:
        logger.handlers = old_handlers

    err = capsys.readouterr().err
    assert "was repeated 1 more time(s)" in err and "1 distinct error(s) occurred" in err


def test_log_context():
    event = Event(100, 7)
    assert log_context(event, Station(11), 3) == dict(station=11, run=100, event=7, channel=3)
    assert log_context() == dict(station=None, run=None, event=None, channel=None)


def test_enable_log_deduplication():
    logger = logging.getLogger("NuRadioReco")
    old_handlers = list(logger.handlers)
    file_handler = logging.FileHandler(__file__, delay=True)  # delay: the file is never opened
    logger.addHandler(file_handler)

    try:
        handler = enable_log_deduplication(names=("NuRadioReco", "NuRadioReco.test_logging_no_handlers"))
        assert handler in logger.handlers and file_handler in logger.handlers
        assert not any(type(h) is logging.StreamHandler for h in logger.handlers)
        assert not logging.getLogger("NuRadioReco.test_logging_no_handlers").handlers
    finally:
        logger.handlers = old_handlers


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
