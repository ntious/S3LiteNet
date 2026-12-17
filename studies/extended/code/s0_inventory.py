"""Stage 0: read-only inventory of the repository (revision, status, software, SHA-256 of every file).

Usage: s0_inventory.py <tag>    (tag = before | after)
Writes audit/inventory_<tag>_<runid>.csv and audit/inventory_<tag>_<runid>.json. Excludes .git internals
(git may refresh its index when status is queried); records HEAD and porcelain status instead.
"""
import subprocess
import sys

import pandas as pd

from common import REPO, WORK, environment, cpu_model, new_run_id, script_record, sha256_bytes, sha256_file, write_json, safe_csv

tag = sys.argv[1]
rid = new_run_id(f"inventory_{tag}")
rows = []
for p in sorted(REPO.rglob("*")):
    rel = p.relative_to(REPO).as_posix()
    if rel == ".git" or rel.startswith(".git/") or not p.is_file():
        continue
    rows.append({"relpath": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
df = pd.DataFrame(rows)
digest = sha256_bytes("\n".join(f"{r.relpath}\t{r.sha256}" for r in df.itertuples()).encode())


def git(*a):
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()


meta = {"run_id": rid, "tag": tag, "files": len(df), "total_bytes": int(df.bytes.sum()),
        "sorted_relpath_hash_digest": digest, "head": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "porcelain_tracked_changes": git("status", "--porcelain", "--untracked-files=no"),
        "untracked_not_ignored": git("ls-files", "--others", "--exclude-standard"),
        "environment": environment(), "cpu_model": cpu_model(), "scripts": script_record(__file__)}
safe_csv(df, WORK / "audit" / f"{rid}.csv")
write_json(WORK / "audit" / f"{rid}.json", meta)
print(rid, len(df), digest, meta["head"], repr(meta["porcelain_tracked_changes"]))
