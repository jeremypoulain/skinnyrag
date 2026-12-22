"""Run one function over many items in parallel, and stop early when one call fails."""

from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_EXCEPTION, CancelledError, Executor, wait
from functools import partial
from threading import Event
from typing import TypeVar

__all__ = ["map_until_failure"]

Item = TypeVar("Item")
Result = TypeVar("Result")


def map_until_failure(executor: Executor, function: Callable[[Item], Result], items: Iterable[Item]) -> list[Result]:
    """Return ``function(item)`` for every item, in item order.

    When one call fails, the calls that haven't started are cancelled. Without this, a server that is down would
    make every waiting call go through all its retries before the caller sees the error. Calls already running can't
    be stopped: they end first.

    :param executor: Thread pool that runs the calls. It stays open.
    :param function: Function of one item. Its exceptions are passed on unchanged.
    :param items: Items to process.
    :return: One result per item, in item order.
    """
    failed = Event()
    run_item = partial(_run_unless_failed, function, failed)
    futures = [executor.submit(run_item, item) for item in items]
    try:
        wait(futures, return_when=FIRST_EXCEPTION)
    finally:
        # This does nothing to a finished call. After a failure or a Ctrl+C, it removes the calls still waiting.
        for future in futures:
            future.cancel()

    # A pool starts its calls in order, so the failed call comes before every cancelled one and its error is raised.
    return [future.result() for future in futures]


def _run_unless_failed(function: Callable[[Item], Result], failed: Event, item: Item) -> Result:
    """Run one call, or skip it when another call has already failed.

    When a server is down, every worker fails at the same time and takes the next waiting call at once, before the
    caller can cancel it. The event stops them.

    :param function: Function of one item.
    :param failed: Set by the first call that fails.
    :param item: Item to process.
    :return: The result of the call.
    :raises CancelledError: Another call has failed, so this one didn't run.
    """
    if failed.is_set():
        raise CancelledError
    try:
        return function(item)
    except BaseException:
        failed.set()
        raise
