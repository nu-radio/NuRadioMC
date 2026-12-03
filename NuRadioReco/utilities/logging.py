"""
Logging setup of NuRadioReco and NuRadioMC: formatters, the custom ``STATUS`` level, deprecation helpers
and two opt-in handlers for long runs.

Shortening the log of long runs
-------------------------------
`enable_log_deduplication` replaces the stream handler of the NuRadio loggers:

- `DeduplicatingStreamHandler` prints each distinct warning or error once; at exit, it lists how
  often each was repeated, per station (with runs, events and channels).
- `ErrorRecapHandler` (with ``recap_errors=True``) prints nothing while the program runs; at exit,
  after that summary, it lists all errors once more, each distinct one with its count.

Enable them after importing NuRadioReco/NuRadioMC::

    from NuRadioReco.utilities.logging import enable_log_deduplication, log_context, log_context_scope

    enable_log_deduplication(recap_errors=True)

Repeats are recognized only with deferred formatting (``%``-style arguments, not f-strings). The summary
groups them by the station, run, event and channel of each record: `register_run` attaches event and
station to everything logged during a module's ``run``; add the channel (or context outside modules)
with `log_context_scope` or ``extra``::

    with log_context_scope(channel_id=channel_id):
        logger.warning("Channel %d is saturated", channel_id)

    logger.warning("Channel %d is saturated", channel_id, extra=log_context(event, station, channel_id))

At exit, this prints e.g.::

    'Channel %d is saturated' was repeated 929 more time(s):
        station 11: 929x, 465 run(s) 0..1023, 470 event(s) 0..2, channel(s) [0, 1]
    1 distinct error(s) occurred:
        3x NuRadioReco.someModule - Something broke in run 100
"""
import contextlib
import contextvars
import logging
import warnings
from functools import wraps

LOGGING_STATUS = 25
INFO = logging.INFO
DEBUG = logging.DEBUG
WARNING = logging.WARNING
ERROR = logging.ERROR
CRITICAL = logging.CRITICAL


class NuRadioLogger(logging.Logger):
    """
    Custom logging class for NuRadio modules and applications. It adds a custom log level STATUS,
    which has level=`LOGGING_STATUS` as defined in `logging.py` (as of February 2024, its value is 25).
    The associated `status()` call is also implemented.
    """
    def __init__(self, name):
        super().__init__(name)

        # Add STATUS as the level name, to be used in message formatting
        logging.addLevelName(LOGGING_STATUS, "STATUS")

    def status(self, message, *args, **kwargs):
        if self.isEnabledFor(LOGGING_STATUS):
            self._log(LOGGING_STATUS, message, args, **kwargs)


def addLoggingLevel(levelName, levelNum, methodName=None):
    """
    Comprehensively adds a new logging level to the `logging` module and the
    currently configured logging class.

    `levelName` becomes an attribute of the `logging` module with the value
    `levelNum`. `methodName` becomes a convenience method for both `logging`
    itself and the class returned by `logging.getLoggerClass()` (usually just
    `logging.Logger`). If `methodName` is not specified, `levelName.lower()` is
    used.

    To avoid accidental clobberings of existing attributes, this method will
    raise an `AttributeError` if the level name is already an attribute of the
    `logging` module or if the method name is already present

    Examples
    --------
    >>> addLoggingLevel('TRACE', logging.DEBUG - 5)
    >>> logging.getLogger(__name__).setLevel("TRACE")
    >>> logging.getLogger(__name__).trace('that worked')
    >>> logging.trace('so did this')
    >>> logging.TRACE
    5

    Notes
    -----
    This function was taken from
    `this answer  <https://stackoverflow.com/questions/2183233/how-to-add-a-custom-loglevel-to-pythons-logging-facility/35804945#35804945>`_

    """
    if not methodName:
        methodName = levelName.lower()

    if hasattr(logging, levelName):
        raise AttributeError('{} already defined in logging module'.format(levelName))
    if hasattr(logging, methodName):
        raise AttributeError('{} already defined in logging module'.format(methodName))
    if hasattr(logging.getLoggerClass(), methodName):
        raise AttributeError('{} already defined in logger class'.format(methodName))

    # This method was inspired by the answers to Stack Overflow post
    # http://stackoverflow.com/q/2183233/2988730, especially
    # http://stackoverflow.com/a/13638084/2988730
    def logForLevel(self, message, *args, **kwargs):
        if self.isEnabledFor(levelNum):
            self._log(levelNum, message, args, **kwargs)

    def logToRoot(message, *args, **kwargs):
        logging.log(levelNum, message, *args, **kwargs)

    logging.addLevelName(levelNum, levelName)
    setattr(logging, levelName, levelNum)
    setattr(logging.getLoggerClass(), methodName, logForLevel)
    setattr(logging, methodName, logToRoot)


def _setup_logger(name="NuRadioReco", level=None):
    """
    Set up the parent logger which all module loggers should pass their logs on to. If this one already
    exists, nothing is done and the logger is returned as is. Otherwise, a single new `logging.StreamHandler()`
    with a custom formatter is added.

    Notes
    -----
    This function is only meant to be called once, on import, as part of the `__init__.py` scripts of the base packages
    NuRadioReco and NuRadioMC. It is not meant nor necessary to call this function from a module or user script.

    Parameters
    ----------
    name : str, default="NuRadioReco"
        The name of the base logger
    level : int, default=25
        The logging level to use for the base logger

    """
    logger = logging.getLogger(name)

    if len(logger.handlers) > 0:  # method hasHandlers() also checks parents -> ends up at root logger
        # Don't change the logger if it already exists
        logger.warning(f"Logger {name} already has handlers. Not changing anything, returning the existing logger...")
        return logger
    logger.propagate = False

    # Create a StreamHandler with fancy formatter
    handler = logging.StreamHandler()
    handler.setFormatter(get_fancy_formatter())
    handler.setLevel(1)  # we want the handler to be accepting all records from child loggers

    # Then add our custom handler to the logger
    logger.addHandler(handler)

    # Finally, set the logging level
    if level is not None:
        logger.setLevel(level=level)
    else:
        logger.setLevel(LOGGING_STATUS)

    return logger


def get_fancy_formatter():
    """
    Returns the formatter used in the NuRadio logger.

    Returns
    -------
    formatter : logging.Formatter
    """

    class CustomFormatter(logging.Formatter):

        def __init__(self, format, datefmt):
            super().__init__(datefmt=datefmt)
            grey = "\033[38;1m"
            yellow = "\033[33;1m"
            purple = "\033[35;1m"
            green = "\033[32;1m"
            red = "\033[31;1m"
            reset = "\033[0m"

            # One formatter per level, built once: constructing them in format() would
            # drop `datefmt` and allocate a Formatter per record.
            self.FORMATS = {
                level: logging.Formatter(color + "%(levelname)s - " + reset + format, datefmt=datefmt)
                for level, color in [
                    (logging.DEBUG, grey),
                    (logging.INFO, green),
                    (LOGGING_STATUS, yellow),
                    (logging.WARNING, purple),
                    (logging.ERROR, red),
                    (logging.CRITICAL, red),
                ]
            }
            # Used for levels which have no color assigned
            self.default_format = logging.Formatter(format, datefmt=datefmt)

        def format(self, record):
            return self.FORMATS.get(record.levelno, self.default_format).format(record)


    formatter = CustomFormatter(
        format='\033[33m%(asctime)s - \033[32m%(name)s - \033[0m%(message)s',
        datefmt="%H:%M:%S"
    )

    return formatter


def set_general_log_level(level):
    """
    Set the logging level of the NuRadioMC and NuRadioReco loggers to `level`.

    Parameters
    ----------
    level : int
        The desired logging level
    """
    nrr_logger = logging.getLogger("NuRadioReco")
    nrr_logger.setLevel(level)

    nrmc_logger = logging.getLogger("NuRadioMC")
    nrmc_logger.setLevel(level)


#: Record attributes (passed via ``extra``) by which `DeduplicatingStreamHandler` summarizes repeats
DEDUPLICATION_CONTEXT = ("station", "run", "event", "channel")


#: (event, station, channel id) of the current `log_context_scope`; the ids are looked up only when a
#: repeated record needs them (`_record_context`), not on every module call
_LOG_CONTEXT = contextvars.ContextVar("NuRadio_log_context", default=(None, None, None))


def _set_log_context(event=None, station=None, channel_id=None):
    """ Set the log context (values not given are kept from the enclosing one); returns the token to reset it. """
    outer_event, outer_station, outer_channel_id = _LOG_CONTEXT.get()
    return _LOG_CONTEXT.set((
        outer_event if event is None else event,
        outer_station if station is None else station,
        outer_channel_id if channel_id is None else channel_id))


def _record_context(record):
    """ The `DEDUPLICATION_CONTEXT` of a record: from its ``extra``, else from the current `log_context_scope`. """
    station, run, event, channel = (record.__dict__.get(key) for key in DEDUPLICATION_CONTEXT)
    scope_event, scope_station, scope_channel_id = _LOG_CONTEXT.get()
    if station is None and scope_station is not None:
        station = scope_station.get_id()
    if scope_event is not None:
        run = scope_event.get_run_number() if run is None else run
        event = scope_event.get_id() if event is None else event

    return station, run, event, scope_channel_id if channel is None else channel


def _hashable(value):
    """ The value itself, or its ``repr`` if it cannot be a set element (e.g. a list of channel ids). """
    try:
        hash(value)
    except TypeError:
        return repr(value)

    return value


def _sorted(values):
    """ The values sorted, by their ``repr`` if they cannot be compared (mixed types, e.g. 5 and "5"). """
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=repr)


def _message_key(record):
    """ Identify a record by logger name, level and the *unformatted* message. """
    return record.name, record.levelno, str(record.msg)


class ReportingStreamHandler(logging.StreamHandler):
    """
    Base class: a `logging.StreamHandler` which writes a final report once, when it is closed
    (by `logging.shutdown` at interpreter exit). Subclasses implement ``_report``.
    """

    def __init__(self, stream=None):
        super().__init__(stream)
        self._reported = False

    def _report(self):
        raise NotImplementedError

    def close(self):
        """ Report (once; errors are ignored so they cannot disrupt shutdown) and close. """
        if not self._reported:
            self._reported = True
            try:
                self._report()
            except Exception:
                pass

        super().close()


class DeduplicatingStreamHandler(ReportingStreamHandler):
    """
    A `logging.StreamHandler` which emits each distinct message once and summarizes the repeats.

    Records at or above ``dedup_level`` are identified by logger name, level and the
    *unformatted* message. The first record of each message is emitted, repeats are only
    counted. `emit_summary` reports them per station, with the runs, events and channels
    they occurred in (runs and events as count and range of ids; events are counted as
    distinct (run, event) pairs, since event ids restart in every run; in simulations,
    every event group is a run). It runs automatically when the handler is closed (by `logging.shutdown`
    at interpreter exit). Enable it with `enable_log_deduplication`.

    Repeats are recognized only with deferred formatting. The summary knows the context passed
    as ``extra`` (keys: `DEDUPLICATION_CONTEXT`, all optional; `log_context` builds it from
    framework objects); keys missing there (or ``None``) are taken from the enclosing
    `log_context_scope`, which `register_run` opens for every module call::

        logger.warning("Channel %d is saturated", channel_id, extra=dict(
            station=station_id, run=run_number, event=event_id, channel=channel_id))

    An f-string message is a new message for every value and is never suppressed.

    Parameters
    ----------
    stream : file-like, optional
        Stream to write to; defaults to ``sys.stderr``.
    dedup_level : int, default: logging.WARNING
        Records below this level are always emitted.
    """

    def __init__(self, stream=None, dedup_level=logging.WARNING):
        super().__init__(stream)
        self.dedup_level = dedup_level
        # message key -> {station: [count, runs, (run, event) pairs, channels]} of the suppressed repeats
        # (aggregated on arrival: memory grows with the distinct runs, events and channels, not with
        # the number of repeats)
        self._repeats = {}

    def emit(self, record):
        if record.levelno < self.dedup_level:
            super().emit(record)
            return

        key = _message_key(record)
        groups = self._repeats.get(key)
        if groups is None:
            self._repeats[key] = {}
            super().emit(record)
            return

        try:
            station, run, event, channel = (_hashable(value) for value in _record_context(record))
            group = groups.get(station)
            if group is None:
                group = groups[station] = [0, set(), set(), set()]

            group[0] += 1
            if run is not None:
                group[1].add(run)
            if event is not None:
                group[2].add((run, event))
            if channel is not None:
                group[3].add(channel)
        except Exception:  # never let logging stop the caller
            self.handleError(record)

    def emit_summary(self):
        """
        Emit one summary record per repeated message, then reset the handler.

        Call it at a natural boundary (e.g. after each run) in processes that never close the
        handler; afterwards, each message is emitted once more on its next occurrence.
        """
        with self.lock:  # another thread may log meanwhile
            try:
                for (name, levelno, msg), groups in self._repeats.items():
                    if groups:
                        self._emit_message_summary(name, levelno, msg, groups)
            finally:
                self._repeats.clear()

    def _emit_message_summary(self, name, levelno, msg, groups):
        """ Emit the summary record of one repeated message (an error is reported, not raised). """
        lines = ""
        for station, (count, runs, events, channels) in groups.items():
            label = "no station given" if station is None else f"station {station}"
            lines += f"\n\t{label}: {count}x"

            event_ids = _sorted({event for _, event in events})
            for kind, n, ids in (("run", len(runs), _sorted(runs)), ("event", len(events), event_ids)):
                if n:
                    lines += f", {n} {kind}(s) {ids[0]}..{ids[-1]}"

            if channels:
                lines += f", channel(s) {_sorted(channels)}"

        total = sum(group[0] for group in groups.values())
        record = logging.LogRecord(
            name, levelno, __file__, 0, "%r was repeated %d more time(s):%s", (msg, total, lines), None)
        super().emit(record)  # StreamHandler.emit reports its own errors via handleError

    _report = emit_summary


class ErrorRecapHandler(ReportingStreamHandler):
    """
    A `logging.StreamHandler` which collects errors and lists them once more at the end.

    Records at or above ``level`` are only stored while the program runs. `emit_recap` writes
    one record listing each distinct error (identified as in `DeduplicatingStreamHandler`)
    with its first message and its count. It runs automatically when the handler is closed
    (by `logging.shutdown` at interpreter exit). A logger passes each record to all its
    handlers, so this handler sees every error, also those another handler suppresses.

    Parameters
    ----------
    stream : file-like, optional
        Stream to write to; defaults to ``sys.stderr``.
    level : int, default: logging.ERROR
        Records below this level are ignored.
    """

    def __init__(self, stream=None, level=logging.ERROR):
        super().__init__(stream)
        self.setLevel(level)
        # message key -> [first formatted message, count]; the record itself is not kept,
        # since its args and traceback can hold large objects
        self._errors = {}

    def emit(self, record):
        key = _message_key(record)
        if key in self._errors:
            self._errors[key][1] += 1
            return

        try:
            self._errors[key] = [record.getMessage(), 1]
        except Exception:
            self.handleError(record)

    def emit_recap(self):
        """ Emit one record listing the collected errors (if any), then reset the handler. """
        with self.lock:  # another thread may log meanwhile
            if not self._errors:
                return

            lines = "".join(
                f"\n\t{count}x {name} - {message}" for (name, _, _), (message, count) in self._errors.items())
            levelno = max(levelno for _, levelno, _ in self._errors)
            super().emit(logging.LogRecord(
                "NuRadioReco.logging", levelno, __file__, 0, "%d distinct error(s) occurred:%s",
                (len(self._errors), lines), None))

            self._errors.clear()

    _report = emit_recap


def enable_log_deduplication(dedup_level=logging.WARNING, names=("NuRadioReco", "NuRadioMC"), recap_errors=False):
    """
    Replace the stream handler of the NuRadio loggers by one shared `DeduplicatingStreamHandler`.

    Only loggers already set up (i.e. whose package was imported) are changed. Other handlers,
    e.g. a `logging.FileHandler`, are kept. Handlers of an earlier call are closed, which
    emits their summary and recap.

    Parameters
    ----------
    dedup_level : int, default: logging.WARNING
        Records below this level are always emitted.
    names : sequence of str, default: ("NuRadioReco", "NuRadioMC")
        The loggers to change.
    recap_errors : bool, default: False
        Also add an `ErrorRecapHandler`, which lists all errors once more at interpreter exit,
        after the summary of the repeats (`logging.shutdown` closes handlers in reverse order
        of creation).

    Returns
    -------
    handler : DeduplicatingStreamHandler
        Call its `emit_summary` to report the repeats before interpreter exit. The
        `ErrorRecapHandler` (with ``recap_errors=True``) is in the ``handlers`` of the changed
        loggers, e.g. ``logging.getLogger("NuRadioReco").handlers``; call its `emit_recap` to
        list the errors before exit.
    """
    handlers = []
    if recap_errors:  # created first, so that it is closed (and recaps) last
        handlers.append(ErrorRecapHandler())

    handler = DeduplicatingStreamHandler(dedup_level=dedup_level)
    handler.setLevel(1)
    handlers.append(handler)

    for new in handlers:
        new.setFormatter(get_fancy_formatter())

    replaced = set()
    for name in names:
        logger = logging.getLogger(name)
        if not logger.handlers:
            continue

        for old in list(logger.handlers):
            if type(old) in (logging.StreamHandler, DeduplicatingStreamHandler, ErrorRecapHandler):
                logger.removeHandler(old)
                replaced.add(old)

        for new in handlers:
            logger.addHandler(new)

    # close replaced handlers (else their report is lost when they are garbage collected), but
    # only those no other logger uses any more (e.g. one left out of ``names`` this time)
    loggers = [logging.root] + [logger for logger in logging.Logger.manager.loggerDict.values()
                                if isinstance(logger, logging.Logger)]
    for old in replaced:
        if isinstance(old, ReportingStreamHandler) and not any(old in logger.handlers for logger in loggers):
            old.close()

    return handler


@contextlib.contextmanager
def log_context_scope(event=None, station=None, channel_id=None):
    """
    Attach station, run, event and channel to all records logged within the ``with`` block.

    `DeduplicatingStreamHandler` uses them for records which do not pass them as ``extra``.
    Scopes nest: an inner scope adds to (or replaces values of) the enclosing one. `register_run`
    opens a scope with the event and station of every module call, so modules only add the channel::

        with log_context_scope(channel_id=channel_id):
            fit_something(trace)  # its warnings are summarized per channel

    Parameters
    ----------
    event : `NuRadioReco.framework.event.Event` | None
    station : `NuRadioReco.framework.base_station.BaseStation` | None
    channel_id : int | None
    """
    token = _set_log_context(event, station, channel_id)
    try:
        yield
    finally:
        _LOG_CONTEXT.reset(token)


def log_context(event=None, station=None, channel_id=None):
    """
    Return the ``extra`` dict by which `DeduplicatingStreamHandler` summarizes repeats.

    Parameters
    ----------
    event : `NuRadioReco.framework.event.Event` | None
        Provides the run number and event id.
    station : `NuRadioReco.framework.base_station.BaseStation` | None
        Provides the station id.
    channel_id : int | None

    Returns
    -------
    extra : dict
        Pass it as ``extra`` to a logging call; missing context is ``None``.
    """
    return dict(
        station=station.get_id() if station is not None else None,
        run=event.get_run_number() if event is not None else None,
        event=event.get_id() if event is not None else None,
        channel=channel_id)


try:
    from warnings import deprecated # only available in Python >= 3.13
except ImportError:
    def deprecated(msg, *, category=DeprecationWarning, stacklevel=1):
        """Decorator for deprecated functions/classes

        Parameters
        ----------
        msg : str
            Message that is displayed when the deprecated class / function is called

        Other Parameters
        ----------------
        category : Warning, optional
            Type of warning to emit (default: DeprecationWarning)
        stacklevel : int, optional
            stacklevel passed on to `warnings.warn`. Default is 1.
        """

        def func_decorator(func):

            @wraps(func)
            def deprecated_fn(*args, **kwargs):
                warnings.warn(message=msg, category=category, stacklevel=stacklevel)
                return func(*args, **kwargs)

            return deprecated_fn

        return func_decorator