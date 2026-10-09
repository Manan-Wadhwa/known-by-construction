"""Where scripts/sync_to_sandbox.sh and scripts/launch_env03.sh may write on a box.

Both scripts send this file's source to the box and call `dest_refusal` there,
so symlinks resolve on the box, not on the laptop. On the leased boxes
/marimo/repo holds the maze repo's checkout. Stdlib only.
"""

import os

REPO_DEST = "/marimo/repo"


def dest_refusal(dest, allow_repo=False, repo=REPO_DEST):
    """Why `dest` may not be written, or None if it may.
    dest: the destination path; allow_repo: the explicit opt-in to write the
    repo; repo: the protected checkout. Refuses, unless allow_repo, a dest whose
    realpath equals repo's realpath or lies inside it. Returns a str or None."""
    real, prot = os.path.realpath(dest), os.path.realpath(repo)
    if not allow_repo and os.path.commonpath([real, prot]) == prot:
        return f"{dest} resolves to {real}, inside {repo} (realpath {prot})"
    return None
