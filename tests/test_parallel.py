"""Parallel calls: a failure is raised without running the calls that still wait."""

import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from skinnyrag.parallel import map_until_failure


@pytest.mark.parametrize("failing_item", [0, 3])
def test_a_failed_call_cancels_the_waiting_calls_and_raises_its_own_error(failing_item):
    # Bug caught: a dead server makes every queued batch go through all its retries before the error is shown.
    started = []

    def call(item: int) -> int:
        started.append(item)
        if item == failing_item:
            raise ConnectionError(f"item {item}")
        time.sleep(0.02)
        return item

    with ThreadPoolExecutor(max_workers=2) as executor, pytest.raises(ConnectionError, match=f"item {failing_item}"):
        map_until_failure(executor, call, range(50))

    # The calls that run at the moment of the failure may end, but the queue is not emptied.
    assert len(started) < 15


def test_calls_that_fail_together_start_no_other_call():
    # Bug caught: every worker fails at the same time and takes one more waiting call before the queue is cancelled,
    # so a dead server costs two full rounds of retries.
    started = []

    def call(item: int) -> int:
        started.append(item)
        time.sleep(0.05)
        raise ConnectionError(f"item {item}")

    with ThreadPoolExecutor(max_workers=4) as executor, pytest.raises(ConnectionError, match="item "):
        map_until_failure(executor, call, range(50))

    assert sorted(started) == [0, 1, 2, 3]
