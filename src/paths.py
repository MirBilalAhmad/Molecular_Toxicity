"""Locate the dataset folder wherever the user happened to put it."""
from __future__ import annotations
from pathlib import Path


def find_data_root(here: Path, explicit: str | None = None,
                   needs: str = "Tox21") -> Path:
    """
    Return the folder that CONTAINS `needs` (default 'Tox21').

    Searches, in order: an explicit --src, then every plausible place someone
    might have dropped the data relative to the scripts. Raises SystemExit with
    a readable message listing everything it tried.
    """
    if explicit:
        p = Path(explicit)
        if (p / needs).is_dir():
            return p
        if p.name.lower() == needs.lower() and p.is_dir():
            return p.parent          # user pointed at Tox21 itself
    candidates = [
        here / "data",
        here / "src" / "data",
        here / "data" / "raw",
        here.parent / "data",
        here / "Dataset",
        here.parent / "Dataset",
        here / "dataset",
    ]
    for c in candidates:
        if (c / needs).is_dir():
            return c
    # last resort: anywhere under the project tree
    for c in sorted(here.rglob(needs)):
        if c.is_dir():
            return c.parent
    tried = "\n    ".join(str(c) for c in ([Path(explicit)] if explicit else []) + candidates)
    raise SystemExit(
        f"\nERROR: could not find a '{needs}' folder.\nLooked in:\n    {tried}\n\n"
        f"Put your data so that this path exists:\n    {here / 'data' / needs}\n")
