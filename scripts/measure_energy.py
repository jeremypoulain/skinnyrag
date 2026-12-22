"""Measure the GPU energy of one command: joules in total, above idle, and per item.

The script reads the energy counter of NVML (the NVIDIA driver library) before and after the command. It reports
the total energy, the energy above the idle power of the cards, and the energy per item (question or passage).
Start the model servers first: the idle power is then measured with the models loaded, before the command runs.

    python scripts/measure_energy.py --items 200 -- skinnyrag run indexes/musique --questions ... --out runs/x.jsonl
    python scripts/measure_energy.py --items 46155 --out energy_index.json -- skinnyrag index corpus/ --out idx ...

The counter covers the GPU only, not the CPU or the memory. It needs a Volta GPU or newer and the
``nvidia-ml-py`` package (``pip install nvidia-ml-py``), which is not a SkinnyRAG dependency.
"""

import argparse
import importlib
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

JOULES_PER_KWH = 3_600_000


@dataclass(frozen=True)
class EnergySummary:
    """GPU energy of one command.

    :param duration_sec: Wall-clock time of the command.
    :param total_joules: Energy that the measured GPUs used during the command.
    :param mean_watts: Total energy divided by the duration.
    :param idle_watts: Power of the same GPUs before the command, with the models loaded; 0 when not measured.
    :param joules_above_idle: Total energy minus the idle power over the same time: the energy of the work itself.
    :param total_kwh: Total energy in kilowatt-hours.
    :param item_count: Questions or passages that the command processed; None when not given.
    :param joules_per_item: Energy above idle for one item; None without an item count.
    """

    duration_sec: float
    total_joules: float
    mean_watts: float
    idle_watts: float
    joules_above_idle: float
    total_kwh: float
    item_count: int | None
    joules_per_item: float | None


def summarize(total_joules: float, duration_sec: float, idle_watts: float, item_count: int | None) -> EnergySummary:
    """Turn the raw measures into the reported values.

    :param total_joules: Energy used during the command, summed over the measured GPUs.
    :param duration_sec: Wall-clock time of the command.
    :param idle_watts: Idle power of the same GPUs, or 0 to report the total energy only.
    :param item_count: Questions or passages processed, or None.
    :return: The summary; the energy per item is counted above idle, so idle cards cost nothing.
    :raises ValueError: The duration is not positive, or the item count is not positive.
    """
    if duration_sec <= 0:
        raise ValueError(f"the command took {duration_sec} s: the duration must be positive")
    if item_count is not None and item_count <= 0:
        raise ValueError(f"--items is {item_count}: give the number of questions or passages, at least 1")

    # The idle share is what the cards would have used anyway over the same time.
    joules_above_idle = max(total_joules - idle_watts * duration_sec, 0.0)
    joules_per_item = joules_above_idle / item_count if item_count is not None else None
    return EnergySummary(
        duration_sec=duration_sec,
        total_joules=total_joules,
        mean_watts=total_joules / duration_sec,
        idle_watts=idle_watts,
        joules_above_idle=joules_above_idle,
        total_kwh=total_joules / JOULES_PER_KWH,
        item_count=item_count,
        joules_per_item=joules_per_item,
    )


def _load_nvml() -> Any:
    """Import ``pynvml``, or explain how to install it."""
    try:
        return importlib.import_module("pynvml")
    except ImportError as error:
        raise ImportError("measuring energy needs NVML: pip install nvidia-ml-py") from error


def _energy_joules(nvml: Any, handles: list[Any]) -> float:
    """Read the energy counters of the GPUs, in joules (NVML counts millijoules since the driver loaded)."""
    millijoules: int = sum(nvml.nvmlDeviceGetTotalEnergyConsumption(handle) for handle in handles)
    return millijoules / 1000


def _parse_arguments(argv: list[str]) -> argparse.Namespace:
    """Read the options and the command that follows ``--``."""
    parser = argparse.ArgumentParser(description="Measure the GPU energy of one command.")
    parser.add_argument("--items", type=int, help="number of questions or passages the command processes")
    parser.add_argument("--gpu", type=int, action="append", help="GPU index to measure; repeat it (default: 0)")
    parser.add_argument(
        "--idle-seconds", type=float, default=30.0, help="seconds of idle measure before the command (0: skip it)"
    )
    parser.add_argument("--out", type=Path, help="also write the summary to this JSON file")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the command to measure, after --")
    arguments = parser.parse_args(argv)
    if arguments.command and arguments.command[0] == "--":
        arguments.command = arguments.command[1:]
    if not arguments.command:
        parser.error("give the command to measure after --, for example: -- skinnyrag run ...")
    if arguments.items is not None and arguments.items < 1:
        parser.error(f"--items must be at least 1, got {arguments.items}")
    if arguments.idle_seconds < 0:
        parser.error(f"--idle-seconds must be 0 or more, got {arguments.idle_seconds}")
    gpu_indexes = arguments.gpu or [0]
    if any(index < 0 for index in gpu_indexes):
        parser.error("--gpu indexes must be 0 or more")
    if len(set(gpu_indexes)) != len(gpu_indexes):
        parser.error("--gpu repeats an index: give each GPU at most once")
    return arguments


def main(argv: list[str]) -> int:
    """Measure the idle power, run the command, and print the energy summary.

    :param argv: Command-line arguments, without the program name.
    :return: The exit code of the measured command.
    """
    arguments = _parse_arguments(argv)
    nvml = _load_nvml()

    # Open the GPUs and check that they report energy.
    nvml.nvmlInit()
    try:
        handles = [nvml.nvmlDeviceGetHandleByIndex(index) for index in arguments.gpu or [0]]
        try:
            _energy_joules(nvml, handles)
        except nvml.NVMLError as error:
            message = f"this GPU doesn't report its energy ({error}): NVML needs a Volta GPU or newer"
            raise SystemExit(message) from error

        # Measure the idle power with the models loaded, before the command starts.
        idle_watts = 0.0
        if arguments.idle_seconds > 0:
            idle_start = _energy_joules(nvml, handles)
            time.sleep(arguments.idle_seconds)
            idle_watts = (_energy_joules(nvml, handles) - idle_start) / arguments.idle_seconds

        # Run the command between two counter reads.
        energy_start = _energy_joules(nvml, handles)
        time_start = time.perf_counter()
        exit_code = subprocess.run(arguments.command, check=False).returncode
        duration_sec = time.perf_counter() - time_start
        total_joules = _energy_joules(nvml, handles) - energy_start
    finally:
        nvml.nvmlShutdown()

    # Report the summary, and say when the command failed, because its energy then covers a partial run.
    summary = summarize(total_joules, duration_sec, idle_watts, arguments.items)
    report = json.dumps(asdict(summary), indent=2)
    print(report)
    if arguments.out is not None:
        arguments.out.write_text(report + "\n", encoding="utf-8")
    if exit_code != 0:
        print(f"the command failed with exit code {exit_code}: the energy covers a partial run", file=sys.stderr)
    return exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
