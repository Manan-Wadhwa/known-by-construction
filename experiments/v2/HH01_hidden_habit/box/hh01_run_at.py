"""Run scripts/hh01_driver.py with its repo root set to $HH01_REPO, not /marimo/repo.

The tag's driver hard-codes REPO = "/marimo/repo", which holds another
checkout on the shared boxes. This wrapper swaps that one line in memory and
runs the driver unchanged otherwise. Input: HH01_REPO (required) and the
driver's own HH01_* environment. Output: the driver's rows, status file and
adapters, all under $HH01_REPO.
"""
import os
import sys

repo = os.environ["HH01_REPO"]
assert os.path.realpath(repo) != "/marimo/repo", "HH01_REPO must not be /marimo/repo"
path = os.path.join(repo, "scripts", "hh01_driver.py")
src = open(path).read()
old = 'REPO = "/marimo/repo"'
assert src.count(old) == 1, "driver's REPO line not found exactly once"
sys.argv = [path] + sys.argv[1:]
exec(compile(src.replace(old, f"REPO = {repo!r}"), path, "exec"),
     {"__name__": "__main__", "__file__": path})
