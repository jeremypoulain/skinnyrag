"""Energy measure: the arithmetic of the summary and the reading of the NVML counters, with no GPU."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT_PATH = Path(__file__).parents[1] / "scripts" / "measure_energy.py"
SCRIPT_SPEC = importlib.util.spec_from_file_location("measure_energy", SCRIPT_PATH)
measure_energy = importlib.util.module_from_spec(SCRIPT_SPEC)
SCRIPT_SPEC.loader.exec_module(measure_energy)


@pytest.mark.parametrize(
    ("total_joules", "duration_sec", "idle_watts", "item_count", "expected_above_idle", "expected_per_item"),
    [
        (1000.0, 10.0, 40.0, 4, 600.0, 150.0),  # the idle share (40 W for 10 s) is removed before dividing
        (1000.0, 10.0, 0.0, 4, 1000.0, 250.0),  # no idle measure: the total is the work
        (300.0, 10.0, 40.0, 4, 0.0, 0.0),  # idle noise above the total never gives negative energy
        (1000.0, 10.0, 40.0, None, 600.0, None),  # no item count: no per-item value
    ],
)
def test_summary_removes_the_idle_share_before_dividing_by_the_items(
    total_joules, duration_sec, idle_watts, item_count, expected_above_idle, expected_per_item
):
    # Bug caught: energy per item counted on the total (idle cards billed to the work), or a negative energy.
    summary = measure_energy.summarize(total_joules, duration_sec, idle_watts, item_count)

    assert summary.joules_above_idle == pytest.approx(expected_above_idle)
    assert summary.joules_per_item == (None if expected_per_item is None else pytest.approx(expected_per_item))
    assert summary.mean_watts == pytest.approx(total_joules / duration_sec)
    assert summary.total_kwh == pytest.approx(total_joules / 3_600_000)


@pytest.mark.parametrize(
    ("duration_sec", "item_count", "message"), [(0.0, 10, "duration must be positive"), (5.0, 0, "--items is 0")]
)
def test_summary_refuses_a_zero_duration_or_item_count(duration_sec, item_count, message):
    # Bug caught: a division by zero, or an infinite energy per item reported as a result.
    with pytest.raises(ValueError, match=message):
        measure_energy.summarize(100.0, duration_sec, 0.0, item_count)


def test_energy_counters_are_summed_over_gpus_and_read_in_joules():
    # Bug caught: millijoules reported as joules (1,000 times too much), or only the first GPU counted.
    millijoules = {"gpu0": 2_500_000, "gpu1": 1_500_000}
    nvml = SimpleNamespace(nvmlDeviceGetTotalEnergyConsumption=lambda handle: millijoules[handle])

    assert measure_energy._energy_joules(nvml, ["gpu0", "gpu1"]) == pytest.approx(4000.0)


@pytest.mark.parametrize(
    "argv",
    [
        ["--items", "0", "--", "true"],
        ["--idle-seconds", "-1", "--", "true"],
        ["--gpu", "0", "--gpu", "0", "--", "true"],
    ],
)
def test_parse_arguments_refuses_bad_values_before_running_the_command(argv):
    # Bug caught: running a long expensive command before rejecting an invalid item count, idle time or GPU list.
    with pytest.raises(SystemExit):
        measure_energy._parse_arguments(argv)
