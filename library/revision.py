"""Source revision shared by training and ModelSpec metadata."""

import os
import re
import subprocess
from pathlib import Path


def get_source_revision() -> str | None:
    """Prefer a supplied full commit ID, falling back to the local checkout."""
    revision = os.environ.get("SD_SCRIPTS_COMMIT_HASH", "").strip()
    if len(revision) in (40, 64) and re.fullmatch(r"[0-9a-fA-F]+", revision):
        return revision.lower()

    # An archive extracted inside another repository must not inherit its HEAD.
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "--git-dir=.git", "rev-parse", "--verify", "HEAD"],
            cwd=root, stderr=subprocess.DEVNULL, text=True, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
