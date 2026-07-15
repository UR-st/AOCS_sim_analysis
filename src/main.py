from __future__ import annotations

import sys
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.Attitude.Attitude import calculate_attitude_in_eci
from src.application.Orbit.cal_RO import calculate_lvlh_relative_orbits
from src.application.Plot.plot import plot_attitude_eci, plot_relative_orbit, plot_y_drift
from src.application.save.save import (
    configure_output_directory,
    prepare_output_directory,
    save_attitude_data_to_csv,
    save_relative_orbit_data_to_csv,
)
from src.driver.convert_out_to_csv import convert_all_out_files_to_csv
from src.driver import import_data


CONFIG_PATH = Path(__file__).resolve().parent / "config.ini"


class ProgressReporter:
    def __init__(self, steps: list[str]) -> None:
        self.steps = steps
        self.current_step = 0
        self.start_time = perf_counter()

    def run_step(self, label: str, action) -> object:
        self.current_step += 1
        step_start_time = perf_counter()
        print(f"[{self.current_step}/{len(self.steps)}] {label}...")
        result = action()
        step_elapsed_time = perf_counter() - step_start_time
        total_elapsed_time = perf_counter() - self.start_time
        print(f"  completed in {step_elapsed_time:.2f}s (total {total_elapsed_time:.2f}s)")
        return result


def _skip_step(message: str) -> None:
    print(f"  {message}")


def _parse_config_value(raw_value: str) -> str:
    return raw_value.strip().rstrip(";").strip().strip("\"'")


def load_config_flags(config_path: Path = CONFIG_PATH) -> dict[str, dict[str, str]]:
    """Parse the project's simple config format."""
    flags: dict[str, dict[str, str]] = {}
    current_section: str | None = None

    with config_path.open("r", encoding="utf-8") as config_file:
        for raw_line in config_file:
            line = raw_line.strip()

            if not line:
                continue

            if line.endswith("{"):
                current_section = line[:-1].strip().rstrip("=").strip()
                flags[current_section] = {}
                continue

            if line == "}":
                current_section = None
                continue

            if current_section is None or "=" not in line:
                continue

            key, value = line.split("=", 1)
            flags[current_section][key.strip()] = _parse_config_value(value)

    return flags


def _is_enabled(flags: dict[str, dict[str, str]], section: str, key: str) -> bool:
    return bool(int(flags.get(section, {}).get(key, "0")))


def _get_config_value(flags: dict[str, dict[str, str]], section: str, key: str, default: str) -> str:
    return flags.get(section, {}).get(key, default)


def run_from_config(
    config_path: Path = CONFIG_PATH,
    input_date_folder: str | None = None,
    output_date_folder: str | None = None,
) -> Path | None:
    flags = load_config_flags(config_path)
    selected_input_date_folder = input_date_folder or _get_config_value(flags, "directory_config", "input_date_folder", "latest")
    selected_output_date_folder = output_date_folder or _get_config_value(
        flags, "directory_config", "output_date_folder", "latest"
    )

    save_relative_orbit_enabled = _is_enabled(flags, "save_flag", "relative_orbit")
    plot_relative_orbit_enabled = _is_enabled(flags, "plot_flag", "relative_orbit")
    save_attitude_enabled = _is_enabled(flags, "save_flag", "attitude")
    plot_attitude_enabled = _is_enabled(flags, "plot_flag", "attitude")

    relative_orbit_required = save_relative_orbit_enabled or plot_relative_orbit_enabled
    attitude_required = save_attitude_enabled or plot_attitude_enabled

    progress_steps = [
        "Configure data directory",
        "Configure output directory",
        "Convert .out files to .csv",
    ]

    if relative_orbit_required:
        progress_steps.append("Calculate LVLH relative orbit")

    if attitude_required:
        progress_steps.append("Calculate attitude in ECI")

    if relative_orbit_required or attitude_required:
        progress_steps.append("Prepare output directory")

    if save_relative_orbit_enabled:
        progress_steps.append("Save relative orbit CSV")

    if save_attitude_enabled:
        progress_steps.append("Save attitude CSV")

    if plot_relative_orbit_enabled:
        progress_steps.append("Plot relative orbit")
        progress_steps.append("Plot y-drift")

    if plot_attitude_enabled:
        progress_steps.append("Plot attitude")

    progress = ProgressReporter(progress_steps)

    active_data_dir = progress.run_step(
        "Configure data directory",
        lambda: import_data.configure_data_directory(selected_input_date_folder),
    )
    progress.run_step(
        "Configure output directory",
        lambda: configure_output_directory(selected_output_date_folder),
    )
    converted_files = progress.run_step(
        "Convert .out files to .csv",
        lambda: convert_all_out_files_to_csv(data_dir=active_data_dir),
    )
    print(f"  converted {len(converted_files)} file(s) in {active_data_dir}")

    output_path: Path | None = None
    attitude_available = bool(import_data.ATTITUDE_DATA)
    output_required = relative_orbit_required or (attitude_required and attitude_available)

    if relative_orbit_required:
        progress.run_step("Calculate LVLH relative orbit", calculate_lvlh_relative_orbits)

    if attitude_required:
        if attitude_available:
            progress.run_step("Calculate attitude in ECI", calculate_attitude_in_eci)
        else:
            progress.run_step(
                "Calculate attitude in ECI",
                lambda: _skip_step("skipped: no attitude files were found in the selected data directory"),
            )

    if output_required:
        output_path = progress.run_step("Prepare output directory", prepare_output_directory)
        print(f"  output directory: {output_path}")
    elif relative_orbit_required or attitude_required:
        progress.run_step("Prepare output directory", lambda: _skip_step("skipped: no output was generated"))

    if save_relative_orbit_enabled:
        progress.run_step("Save relative orbit CSV", lambda: save_relative_orbit_data_to_csv(output_path=output_path))

    if save_attitude_enabled:
        if attitude_available:
            progress.run_step("Save attitude CSV", lambda: save_attitude_data_to_csv(output_path=output_path))
        else:
            progress.run_step("Save attitude CSV", lambda: _skip_step("skipped: no attitude data to save"))

    if plot_relative_orbit_enabled:
        progress.run_step("Plot relative orbit", lambda: plot_relative_orbit(output_path=output_path))
        progress.run_step("Plot y-drift", lambda: plot_y_drift(output_path=output_path))

    if plot_attitude_enabled:
        if attitude_available:
            progress.run_step("Plot attitude", lambda: plot_attitude_eci(output_path=output_path))
        else:
            progress.run_step("Plot attitude", lambda: _skip_step("skipped: no attitude data to plot"))

    print(f"Finished in {perf_counter() - progress.start_time:.2f}s")

    return output_path


if __name__ == "__main__":
    run_from_config()
