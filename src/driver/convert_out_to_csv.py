from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from src.driver.date_directory import resolve_dated_directory


DATA_ROOT_DIR = Path(__file__).resolve().parents[2] / "data"
DEFAULT_DATA_DIR = resolve_dated_directory(DATA_ROOT_DIR)


def convert_out_file_to_csv(out_file_path: Path, overwrite: bool = False) -> Path:
    """Convert a whitespace-delimited .out file to a same-name .csv file."""
    raw_data = np.loadtxt(out_file_path)

    if raw_data.ndim == 1:
        raw_data = raw_data.reshape(1, -1)

    csv_file_path = out_file_path.with_suffix(".csv")

    if (
        not overwrite
        and csv_file_path.exists()
        and csv_file_path.stat().st_mtime >= out_file_path.stat().st_mtime
    ):
        return csv_file_path

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        suffix=".csv",
        dir=csv_file_path.parent,
        delete=False,
    ) as temporary_file:
        temp_path = Path(temporary_file.name)
        np.savetxt(temporary_file, raw_data, delimiter=",", fmt="%.10e")

    try:
        temp_path.replace(csv_file_path)
    except PermissionError as exc:
        temp_path.unlink(missing_ok=True)
        raise PermissionError(
            f"Failed to update {csv_file_path}. The file may be open in another application."
        ) from exc

    return csv_file_path


def convert_all_out_files_to_csv(data_dir: Path = DEFAULT_DATA_DIR, overwrite: bool = False) -> list[Path]:
    """Convert every .out file in data_dir into a .csv file in the same folder."""
    converted_files: list[Path] = []

    for out_file_path in sorted(data_dir.glob("*.out")):
        converted_files.append(convert_out_file_to_csv(out_file_path, overwrite=overwrite))

    return converted_files
