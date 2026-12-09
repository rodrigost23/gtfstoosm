"""Errors the tool raises on purpose to stop a run."""


class ExpectedError(Exception):
    """
    A failure we raise deliberately to interrupt the run (invalid input, Overpass
    unreachable, ...). It is not a bug, so the CLI reports it as a single error
    line, without a traceback (the traceback is only shown with --verbose).
    """
