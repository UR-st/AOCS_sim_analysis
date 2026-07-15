from __future__ import annotations

import numpy as np

from src.driver import import_data


ATTITUDE_ECI_DATA: dict[str, dict[str, np.ndarray]] = {}
BODY_MODEL_VERTICES = np.array(
    [
        [-0.6, -0.4, -0.3],
        [0.6, -0.4, -0.3],
        [0.6, 0.4, -0.3],
        [-0.6, 0.4, -0.3],
        [-0.6, -0.4, 0.3],
        [0.6, -0.4, 0.3],
        [0.6, 0.4, 0.3],
        [-0.6, 0.4, 0.3],
        [-1.6, -0.08, 0.0],
        [-0.6, -0.08, 0.0],
        [-0.6, 0.08, 0.0],
        [-1.6, 0.08, 0.0],
        [0.6, -0.08, 0.0],
        [1.6, -0.08, 0.0],
        [1.6, 0.08, 0.0],
        [0.6, 0.08, 0.0],
    ],
    dtype=float,
)
BODY_MODEL_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
    (8, 9), (9, 10), (10, 11), (11, 8),
    (12, 13), (13, 14), (14, 15), (15, 12),
)


def normalize_quaternions(quaternions: np.ndarray) -> np.ndarray:
    """Normalize scalar-last quaternions [qx, qy, qz, qw]."""
    quaternion_norms = np.linalg.norm(quaternions, axis=1, keepdims=True)
    if np.any(quaternion_norms == 0.0):
        raise ValueError("Quaternion history contains a zero-norm sample.")
    return quaternions / quaternion_norms


def quaternion_to_rotation_matrices(quaternions: np.ndarray, body_to_eci: bool = True) -> np.ndarray:
    """
    Convert scalar-last quaternions [qx, qy, qz, qw] to rotation matrices.

    The default assumption is that the quaternion rotates body-frame vectors into ECI.
    """
    normalized_quaternions = normalize_quaternions(quaternions)
    qx = normalized_quaternions[:, 0]
    qy = normalized_quaternions[:, 1]
    qz = normalized_quaternions[:, 2]
    qw = normalized_quaternions[:, 3]

    rotation_matrices = np.empty((normalized_quaternions.shape[0], 3, 3), dtype=float)

    rotation_matrices[:, 0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    rotation_matrices[:, 0, 1] = 2.0 * (qx * qy - qz * qw)
    rotation_matrices[:, 0, 2] = 2.0 * (qx * qz + qy * qw)
    rotation_matrices[:, 1, 0] = 2.0 * (qx * qy + qz * qw)
    rotation_matrices[:, 1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    rotation_matrices[:, 1, 2] = 2.0 * (qy * qz - qx * qw)
    rotation_matrices[:, 2, 0] = 2.0 * (qx * qz - qy * qw)
    rotation_matrices[:, 2, 1] = 2.0 * (qy * qz + qx * qw)
    rotation_matrices[:, 2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)

    if body_to_eci:
        return rotation_matrices

    return np.transpose(rotation_matrices, (0, 2, 1))


def calculate_attitude_in_eci(
    attitude_data: dict[str, dict[str, np.ndarray]] | None = None,
    body_to_eci: bool = True,
) -> dict[str, dict[str, np.ndarray]]:
    """Convert quaternion time histories into ECI attitude representations."""
    source_data = import_data.ATTITUDE_DATA if attitude_data is None else attitude_data
    attitude_eci_data: dict[str, dict[str, np.ndarray]] = {}

    for satellite_name, satellite_data in source_data.items():
        time = satellite_data["time"]
        quaternions = satellite_data["quaternion"]
        normalized_quaternions = normalize_quaternions(quaternions)
        rotation_matrices = quaternion_to_rotation_matrices(normalized_quaternions, body_to_eci=body_to_eci)

        body_axes_eci = np.transpose(rotation_matrices, (0, 2, 1))
        body_vertices_eci = np.einsum("nij,vj->nvi", rotation_matrices, BODY_MODEL_VERTICES)

        converted_data: dict[str, np.ndarray] = {
            "time": time,
            "quaternion": normalized_quaternions,
            "rotation_matrices": rotation_matrices,
            "body_axes_eci": body_axes_eci,
            "body_vertices_eci": body_vertices_eci,
        }

        if "angular_velocity" in satellite_data:
            converted_data["angular_velocity"] = satellite_data["angular_velocity"]

        if "extra" in satellite_data:
            converted_data["extra"] = satellite_data["extra"]

        attitude_eci_data[satellite_name] = converted_data

    global ATTITUDE_ECI_DATA
    ATTITUDE_ECI_DATA = attitude_eci_data
    return attitude_eci_data
