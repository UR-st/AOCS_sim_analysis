from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re


DATE_DIRECTORY_PATTERN = re.compile(r"^\d{6}$")


def resolve_dated_directory(base_dir: Path, selected_folder: str | None = None, create: bool = False) -> Path:
    """Resolve a YYMMDD-style directory by manual name or by choosing the latest one."""
    folder_name = (selected_folder or "latest").strip()

    if folder_name.lower() != "latest":
        resolved_dir = base_dir / folder_name
        if not resolved_dir.exists():
            if not create:
                raise FileNotFoundError(f"Directory '{resolved_dir}' was not found.")
            resolved_dir.mkdir(parents=True, exist_ok=True)
        return resolved_dir

    if not base_dir.exists():
        if not create:
            raise FileNotFoundError(f"Directory '{base_dir}' was not found.")
        base_dir.mkdir(parents=True, exist_ok=True)

    dated_directories = sorted(
        directory for directory in base_dir.iterdir() if directory.is_dir() and DATE_DIRECTORY_PATTERN.fullmatch(directory.name)
    )

    if dated_directories:
        return dated_directories[-1]

    if not create:
        raise FileNotFoundError(f"No YYMMDD directories were found under '{base_dir}'.")

    resolved_dir = base_dir / datetime.now().strftime("%y%m%d")
    resolved_dir.mkdir(parents=True, exist_ok=True)
    return resolved_dir
