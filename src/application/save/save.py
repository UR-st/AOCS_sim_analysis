from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np

from src.application.Attitude import Attitude
from src.application.Orbit import cal_RO
from src.driver import import_data
from src.driver.date_directory import resolve_dated_directory


OUTPUT_ROOT_DIR = Path(__file__).resolve().parents[3] / "Output"
ACTIVE_OUTPUT_DATE_DIR = resolve_dated_directory(OUTPUT_ROOT_DIR, create=True)


def _create_output_directory() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = ACTIVE_OUTPUT_DATE_DIR / timestamp
    output_path.mkdir(parents=True, exist_ok=False)
    return output_path


def configure_output_directory(date_folder: str | None = None) -> Path:
    global ACTIVE_OUTPUT_DATE_DIR
    ACTIVE_OUTPUT_DATE_DIR = resolve_dated_directory(OUTPUT_ROOT_DIR, selected_folder=date_folder, create=True)
    return ACTIVE_OUTPUT_DATE_DIR


def prepare_output_directory() -> Path:
    return _create_output_directory()


def _save_state_history_csv(
    output_path: Path, 
    file_name: str, 
    time: np.ndarray, 
    position: np.ndarray, 
    velocity: np.ndarray, 
    y_drift: np.ndarray | None = None
) -> None:
    if position.shape != velocity.shape:
        raise ValueError(f"Position and velocity shapes do not match for {file_name}.")

    if time.shape[0] != position.shape[0]:
        raise ValueError(f"Time and state history lengths do not match for {file_name}.")

    # 基本のデータとヘッダー
    header = "time,pos_x,pos_y,pos_z,vel_x,vel_y,vel_z"
    arrays = (time, position, velocity)

    # y_driftが存在する場合は列として追加する
    if y_drift is not None:
        if time.shape[0] != y_drift.shape[0]:
            raise ValueError(f"Time and y_drift lengths do not match for {file_name}.")
        header += ",y_drift"
        arrays += (y_drift,)

    csv_data = np.column_stack(arrays)
    np.savetxt(output_path / file_name, csv_data, delimiter=",", header=header, comments="")


def save_absolute_orbit_data_to_csv(output_path: Path | None = None) -> Path:
    if output_path is None:
        output_path = _create_output_directory()

    for satellite_name, satellite_data in import_data.ORBIT_DATA.items():
        _save_state_history_csv(
            output_path=output_path,
            file_name=f"{satellite_name}_absolute_orbit.csv",
            time=satellite_data["time"],
            position=satellite_data["position"],
            velocity=satellite_data["velocity"],
        )

    return output_path


def save_relative_orbit_data_to_csv(output_path: Path | None = None) -> Path:
    if output_path is None:
        output_path = _create_output_directory()

    for child_satellite, relative_data in cal_RO.RELATIVE_ORBIT_DATA.items():
        _save_state_history_csv(
            output_path=output_path,
            file_name=f"{child_satellite}_relative_orbit_lvlh.csv",
            time=relative_data["time"],
            position=relative_data["position"],
            velocity=relative_data["velocity"],
            y_drift=relative_data.get("y_drift"),  # 追加：y_driftを渡す
        )

    return output_path


def save_attitude_data_to_csv(output_path: Path | None = None) -> Path:
    if output_path is None:
        output_path = _create_output_directory()

    for satellite_name, attitude_data in Attitude.ATTITUDE_ECI_DATA.items():
        time = attitude_data["time"]
        quaternion = attitude_data["quaternion"]
        body_axes_eci = attitude_data["body_axes_eci"].reshape(time.shape[0], 9)

        arrays = [time, quaternion[:, 0], quaternion[:, 1], quaternion[:, 2], quaternion[:, 3]]
        header = "time,qx,qy,qz,qw,body_x_x,body_x_y,body_x_z,body_y_x,body_y_y,body_y_z,body_z_x,body_z_y,body_z_z"
        arrays.extend(body_axes_eci[:, idx] for idx in range(body_axes_eci.shape[1]))

        if "angular_velocity" in attitude_data:
            angular_velocity = attitude_data["angular_velocity"]
            header += ",omega_x,omega_y,omega_z"
            arrays.extend((angular_velocity[:, 0], angular_velocity[:, 1], angular_velocity[:, 2]))

        csv_data = np.column_stack(arrays)
        np.savetxt(
            output_path / f"{satellite_name}_attitude_eci.csv",
            csv_data,
            delimiter=",",
            header=header,
            comments="",
        )

    return output_path


def save_global_orbit_data_to_csv(output_path: Path | None = None) -> Path:
    """
    Save loaded absolute orbit data and calculated relative orbit data to CSV files.

    Returns the output directory path.
    """
    if output_path is None:
        output_path = _create_output_directory()

    save_absolute_orbit_data_to_csv(output_path=output_path)
    save_relative_orbit_data_to_csv(output_path=output_path)
    return output_path
