"""Checkpoint revision metadata for archives and Git checkouts."""

import subprocess
from unittest.mock import patch

import pytest

from library import model_io, revision, sai_model_spec


def check_metadata(commit):
    assert model_io.get_git_revision_hash() == (commit or "(unknown)")
    spec = sai_model_spec.build_metadata_dataclass(
        None, v2=False, v_parameterization=False, sdxl=True, lora=True, textual_inversion=False, timestamp=1000000000
    )
    assert spec.to_metadata_dict()["modelspec.implementation_version"] == f"sd-scripts/{commit or 'unknown'}"


@pytest.mark.parametrize("length", [40, 64])
def test_archive_revision_needs_no_git(monkeypatch, length):
    commit = "ab" * (length // 2)
    monkeypatch.setenv("SD_SCRIPTS_COMMIT_HASH", commit.upper())
    with patch("subprocess.check_output") as git:
        check_metadata(commit)
        git.assert_not_called()


def test_local_checkout_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(revision, "__file__", str(tmp_path / "library" / "revision.py"))
    (tmp_path / ".git").mkdir()
    monkeypatch.delenv("SD_SCRIPTS_COMMIT_HASH", raising=False)
    commit = "cd" * 20
    with patch("subprocess.check_output", return_value=commit + "\n") as git:
        check_metadata(commit)
        assert git.call_args.kwargs["cwd"] == tmp_path.resolve()
        monkeypatch.setenv("SD_SCRIPTS_COMMIT_HASH", "invalid")
        check_metadata(commit)
    for error in (FileNotFoundError(), subprocess.TimeoutExpired("git", 5)):
        with patch("subprocess.check_output", side_effect=error):
            check_metadata(None)


def test_archive_without_revision_ignores_parent_checkout(monkeypatch, tmp_path):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(revision, "__file__", str(tmp_path / "archive" / "library" / "revision.py"))
    monkeypatch.delenv("SD_SCRIPTS_COMMIT_HASH", raising=False)
    with patch("subprocess.check_output") as git:
        check_metadata(None)
        git.assert_not_called()
