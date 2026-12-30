"""No company, client, store or person name may be in this repo."""

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]


def names_found(folder, deny_list):
    """Return every tracked file name and line in the folder that holds a name from the list."""
    git = ["git", "-C", str(folder)]
    lines = subprocess.run(
        [*git, "grep", "-n", "-i", "-F", "-f", str(deny_list)],
        check=False,  # exit code 1 means nothing was found
        capture_output=True,
        text=True,
    )
    assert lines.returncode in (0, 1), lines.stderr
    files = subprocess.run([*git, "ls-files"], capture_output=True, text=True, check=True)
    names = deny_list.read_text().lower().split("\n")
    bad_files = [f for f in files.stdout.splitlines() if any(n and n in f.lower() for n in names)]
    return bad_files + lines.stdout.splitlines()


def test_a_denied_name_is_found_in_text_and_in_file_names(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    deny_list = tmp_path / ".git" / "deny.txt"
    deny_list.write_text("acme\n")
    (tmp_path / "notes.txt").write_text("made for ACME001\n")
    (tmp_path / "acme.py").write_text("")
    subprocess.run(["git", "-C", str(tmp_path), "add", "acme.py", "notes.txt"], check=True)
    assert names_found(tmp_path, deny_list) == ["acme.py", "notes.txt:1:made for ACME001"]


def test_repo_holds_no_denied_name():
    if "DENY_LIST" not in os.environ:
        pytest.skip("DENY_LIST does not name a list file")
    assert names_found(REPO, Path(os.environ["DENY_LIST"])) == []
