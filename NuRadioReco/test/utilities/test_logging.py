"""
Tests for the log deduplication in ``NuRadioReco.utilities.logging``.
"""
import io
import logging

import pytest

from NuRadioReco.utilities.logging import DeduplicatingStreamHandler, enable_log_deduplication


@pytest.fixture
def logged():
    """Yield a logger writing through a fresh ``DeduplicatingStreamHandler`` and its output stream."""
    stream = io.StringIO()
    handler = DeduplicatingStreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))

    logger = logging.getLogger("NuRadioReco.test_logging")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)

    yield logger, handler, stream

    logger.removeHandler(handler)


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
        "\tstation 11: 11x, 2 run(s) 100..101, 3 event(s) 0..2, channel(s) [0, 5]",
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
