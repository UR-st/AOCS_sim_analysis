from __future__ import annotations

from pathlib import Path

import numpy as np

from src.driver.date_directory import resolve_dated_directory

DATA_ROOT_DIR = Path(__file__).resolve().parents[2] / "data"
ACTIVE_DATA_DIR = resolve_dated_directory(DATA_ROOT_DIR)


def _load_orbit_data(file_name: str, data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load time, position, and velocity arrays from an orbit state file."""
    file_path = data_dir / file_name
    raw_data = np.loadtxt(file_path)

    if raw_data.ndim == 1:
        raw_data = raw_data.reshape(1, -1)

    if raw_data.shape[1] < 7:
        raise ValueError(f"{file_path} must have at least 7 columns.")

    time = raw_data[:, 0]
    position = raw_data[:, 1:4]
    velocity = raw_data[:, 4:7]
    return time, position, velocity


def _load_attitude_data(file_name: str, data_dir: Path) -> dict[str, np.ndarray]:
    """Load quaternion-based attitude history from a state file."""
    file_path = data_dir / file_name
    if file_path.suffix == ".csv":
        raw_data = np.loadtxt(file_path, delimiter=",")
    else:
        raw_data = np.loadtxt(file_path)

    if raw_data.ndim == 1:
        raw_data = raw_data.reshape(1, -1)

    if raw_data.shape[1] < 5:
        raise ValueError(f"{file_path} must have at least 5 columns.")

    attitude_data: dict[str, np.ndarray] = {
        "time": raw_data[:, 0],
        "quaternion": raw_data[:, 1:5],
    }

    if raw_data.shape[1] >= 8:
        attitude_data["angular_velocity"] = raw_data[:, 5:8]

    if raw_data.shape[1] > 8:
        attitude_data["extra"] = raw_data[:, 8:]

    return attitude_data


def load_orbit_data(data_dir: Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    target_data_dir = ACTIVE_DATA_DIR if data_dir is None else data_dir

    sat1_time, sat1_position, sat1_velocity = _load_orbit_data("sat1_Orbit_state_vec.out", target_data_dir)
    sat2_time, sat2_position, sat2_velocity = _load_orbit_data("sat2_Orbit_state_vec.out", target_data_dir)

    return {
        "sat1": {
            "time": sat1_time,
            "position": sat1_position,
            "velocity": sat1_velocity,
        },
        "sat2": {
            "time": sat2_time,
            "position": sat2_position,
            "velocity": sat2_velocity,
        },
    }


def load_attitude_data(data_dir: Path | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Load attitude histories for satellites when available."""
    target_data_dir = ACTIVE_DATA_DIR if data_dir is None else data_dir
    attitude_data: dict[str, dict[str, np.ndarray]] = {}

    for satellite_name in ("sat1", "sat2"):
        file_path = target_data_dir / f"{satellite_name}_Attitude_state_vec.csv"
        if not file_path.exists():
            file_path = target_data_dir / f"{satellite_name}_Attitude_state_vec.out"
        if not file_path.exists():
            continue

        attitude_data[satellite_name] = _load_attitude_data(file_path.name, target_data_dir)

    return attitude_data


def configure_data_directory(date_folder: str | None = None) -> Path:
    global ACTIVE_DATA_DIR, ORBIT_DATA, ATTITUDE_DATA
    ACTIVE_DATA_DIR = resolve_dated_directory(DATA_ROOT_DIR, selected_folder=date_folder)
    ORBIT_DATA = load_orbit_data(ACTIVE_DATA_DIR)
    ATTITUDE_DATA = load_attitude_data(ACTIVE_DATA_DIR)
    return ACTIVE_DATA_DIR


ORBIT_DATA = load_orbit_data(ACTIVE_DATA_DIR)
ATTITUDE_DATA = load_attitude_data(ACTIVE_DATA_DIR)
