# SPDX-License-Identifier: Apache-2.0
"""Run cost from the guarded runs' per-item status (post-mortem reruns of the run-3 code on set 3): seconds per item by
block, peak memory per worker. Each status file has one row per item: id, worker, status, seconds, peak_rss_bytes.

    python cost.py         (reads the two .status.jsonl files in data/reruns/)"""

import statistics as st

import paths

for name, f in (
    ("run-3 code, R1", paths.R1_SET3_STATUS),
    ("run-3 code + ladder fixes, LIT", paths.LADDERFIX_SET3_STATUS),
):
    rows = list(paths.jsonl(f))
    sec = [r["seconds"] for r in rows if r.get("seconds") is not None]
    rss = {r["worker"]: r["peak_rss_bytes"] for r in rows if r.get("peak_rss_bytes")}
    print(
        f"{name}: {len(rows)} items, statuses {sorted({r['status'] for r in rows})}; seconds per item median {st.median(sec):.1f}, "
        f"p90 {sorted(sec)[int(0.9 * len(sec))]:.1f}, max {max(sec):.1f}, sum {sum(sec) / 3600:.2f} h; "
        f"peak RSS per worker median {st.median(rss.values()) / 2**30:.2f} GiB, max {max(rss.values()) / 2**30:.2f} GiB ({len(rss)} workers)"
    )
    for b in range(5):
        s = [r["seconds"] for r in rows if (int(r["id"][-4:]) - 1) // 200 == b and r.get("seconds") is not None]
        print(f"   block {b * 200 + 1}-{b * 200 + 200}: median {st.median(s):.1f} s, sum {sum(s) / 60:.0f} min")
