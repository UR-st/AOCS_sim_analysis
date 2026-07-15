from __future__ import annotations

import numpy as np

from src.driver import import_data


RELATIVE_ORBIT_DATA: dict[str, dict[str, np.ndarray]] = {}
DEFAULT_PARENT_SATELLITE = "sat1"
DEFAULT_CHILD_SATELLITE = "sat2"
RELATIVE_TIME: np.ndarray | None = None
RELATIVE_POSITION: np.ndarray | None = None
RELATIVE_VELOCITY: np.ndarray | None = None
RELATIVE_Y_DRIFT: np.ndarray | None = None  # 追加: y方向のドリフト成分用

# 地球の標準重力パラメータ [m^3/s^2]
MU_EARTH = 3.986004418e14


def _build_lvlh_rotation(reference_position: np.ndarray, reference_velocity: np.ndarray) -> np.ndarray:
    """Create the ECI-to-LVLH rotation matrix for one state."""
    radial_axis = reference_position / np.linalg.norm(reference_position)

    angular_momentum = np.cross(reference_position, reference_velocity)
    cross_track_axis = angular_momentum / np.linalg.norm(angular_momentum)

    along_track_axis = np.cross(cross_track_axis, radial_axis)

    return np.vstack((radial_axis, along_track_axis, cross_track_axis))


def _calculate_pair_relative_orbit(
    parent_position: np.ndarray,
    parent_velocity: np.ndarray,
    child_position: np.ndarray,
    child_velocity: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert one parent-child ECI state history into LVLH relative position and velocity."""
    sample_count = parent_position.shape[0]
    relative_position_lvlh = np.zeros_like(parent_position)
    relative_velocity_lvlh = np.zeros_like(parent_velocity)

    for idx in range(sample_count):
        rotation_eci_to_lvlh = _build_lvlh_rotation(parent_position[idx], parent_velocity[idx])

        relative_position_eci = child_position[idx] - parent_position[idx]
        relative_velocity_eci = child_velocity[idx] - parent_velocity[idx]

        angular_momentum = np.cross(parent_position[idx], parent_velocity[idx])
        angular_rate_eci = angular_momentum / np.dot(parent_position[idx], parent_position[idx])

        relative_position_lvlh[idx] = rotation_eci_to_lvlh @ relative_position_eci
        relative_velocity_lvlh[idx] = rotation_eci_to_lvlh @ (
            relative_velocity_eci - np.cross(angular_rate_eci, relative_position_eci)
        )

    return relative_position_lvlh, relative_velocity_lvlh


def _calculate_y_drift(
    relative_position: np.ndarray,
    relative_velocity: np.ndarray,
    parent_position: np.ndarray,
    parent_velocity: np.ndarray,
) -> np.ndarray:
    """Calculate the along-track (y-direction) drift component based on CW equations."""
    # 親衛星のノルムを計算
    r_norm = np.linalg.norm(parent_position, axis=1)
    v_norm = np.linalg.norm(parent_velocity, axis=1)
    
    # 軌道長半径(a)と平均運動(n)を力学的エネルギーから逆算
    # E = v^2/2 - mu/r = -mu/(2a)  =>  a = 1 / (2/r - v^2/mu)
    a = 1.0 / (2.0 / r_norm - (v_norm**2) / MU_EARTH)
    n = np.sqrt(MU_EARTH / (a**3))
    
    y = relative_position[:, 1]
    x_dot = relative_velocity[:, 0]
    
    # y方向のドリフト（楕円の中心のオフセット）を計算
    y_drift = y - (2.0 * x_dot) / n
    return y_drift


def calculate_lvlh_relative_orbits(
    parent_satellite: str = DEFAULT_PARENT_SATELLITE,
    orbit_data: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Calculate LVLH relative position, velocity, and y-drift for every child satellite.
    """
    if orbit_data is None:
        orbit_data = import_data.ORBIT_DATA

    if parent_satellite not in orbit_data:
        raise KeyError(f"Parent satellite '{parent_satellite}' was not found.")

    parent = orbit_data[parent_satellite]
    parent_time = parent["time"]
    parent_position = parent["position"]
    parent_velocity = parent["velocity"]

    relative_orbits: dict[str, dict[str, np.ndarray]] = {}

    for satellite_name, satellite_data in orbit_data.items():
        if satellite_name == parent_satellite:
            continue

        if not np.array_equal(parent_time, satellite_data["time"]):
            raise ValueError(f"Time history does not match between {parent_satellite} and {satellite_name}.")

        relative_position, relative_velocity = _calculate_pair_relative_orbit(
            parent_position=parent_position,
            parent_velocity=parent_velocity,
            child_position=satellite_data["position"],
            child_velocity=satellite_data["velocity"],
        )

        y_drift = _calculate_y_drift(
            relative_position=relative_position,
            relative_velocity=relative_velocity,
            parent_position=parent_position,
            parent_velocity=parent_velocity,
        )

        relative_orbits[satellite_name] = {
            "time": parent_time,
            "position": relative_position,
            "velocity": relative_velocity,
            "y_drift": y_drift,  # ← ここに追加
        }

    global RELATIVE_ORBIT_DATA, RELATIVE_TIME, RELATIVE_POSITION, RELATIVE_VELOCITY, RELATIVE_Y_DRIFT

    RELATIVE_ORBIT_DATA = relative_orbits

    if DEFAULT_CHILD_SATELLITE in relative_orbits:
        RELATIVE_TIME = relative_orbits[DEFAULT_CHILD_SATELLITE]["time"]
        RELATIVE_POSITION = relative_orbits[DEFAULT_CHILD_SATELLITE]["position"]
        RELATIVE_VELOCITY = relative_orbits[DEFAULT_CHILD_SATELLITE]["velocity"]
        RELATIVE_Y_DRIFT = relative_orbits[DEFAULT_CHILD_SATELLITE]["y_drift"]
    else:
        RELATIVE_TIME = None
        RELATIVE_POSITION = None
        RELATIVE_VELOCITY = None