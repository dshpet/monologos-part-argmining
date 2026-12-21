# SPDX-License-Identifier: Apache-2.0
"""The release CLI with its pure name-comparison helpers memoised (post-deadline ablation runs only).

identity.candidates compares every pair of an item's entities, and each comparison folds both names again through
people.normalise; on set 3 that is about 100,000 folds per item and a third of the decode time. identity.fold and
identity.kind depend only on their arguments (module switches are fixed for a run), so caching them changes no answer
(checked byte for byte on answers and traces against the uncached CLI on 20 items). The release tree itself is not modified.

    python memo_cli.py predict DATA ...      (same arguments as python -m monologos.cli)"""

import functools
import os

from monologos import cli

for k, v in cli.RUN_DEFAULTS.items():  # as cli.main does, before any module reads its switches at import
    os.environ.setdefault(k, v)

from monologos import identity  # noqa: E402

identity.fold = functools.lru_cache(maxsize=1 << 20)(identity.fold)
identity.kind = functools.lru_cache(maxsize=1 << 20)(identity.kind)

if __name__ == "__main__":
    cli.main()
