"""Hypothesis profiles for the PART tests: `--hypothesis-profile=crosshair` explores the property tests symbolically
(CrossHair, an SMT-backed backend) instead of by random sampling; `fuzz` runs many more examples."""

from hypothesis import HealthCheck, settings
from hypothesis.errors import InvalidArgument

try:  # newer Hypothesis checks the backend when the profile is registered
    settings.register_profile(
        "crosshair", backend="crosshair", deadline=None, max_examples=200, suppress_health_check=list(HealthCheck)
    )
except InvalidArgument:  # hypothesis-crosshair is not installed
    pass
settings.register_profile("fuzz", deadline=None, max_examples=5000, suppress_health_check=list(HealthCheck))


import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
from paths import FIX, SRC  # noqa: E402

os.environ.setdefault("MONOLOGOS_RUNS", str(FIX / "runs"))  # generator inputs built by earlier runs (lexvar, slurs)

_LARGE = Path(__file__).parent / "fixtures-large.tar.gz"  # fixtures over 1 MB, unpacked once into fixtures/
_DONE = FIX / ".fixtures-large.done"  # written after a complete unpack: the archive's SHA-256
if _LARGE.is_file():
    import fcntl
    import hashlib
    import tarfile

    stamp = hashlib.sha256(_LARGE.read_bytes()).hexdigest()
    if not (_DONE.is_file() and _DONE.read_text() == stamp):
        with open(FIX / ".fixtures-large.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # parallel workers: one unpacks, the others wait and find it done
            if not (_DONE.is_file() and _DONE.read_text() == stamp):
                with tarfile.open(_LARGE) as tar:
                    tar.extractall(FIX, filter="data")
                _DONE.write_text(stamp)

collect_ignore_glob = ["fixtures/*"]  # fixture code and old test sources are not tests

# the identity calibration of the submitted runs (cli.RUN_DEFAULTS), so the tests read names as `predict` does
os.environ.setdefault("PART_IDENTITY_CALIB", str(SRC / "assets/calib-m4.json"))
sys.path.insert(0, str(SRC.parent))
# helper modules the tests import from their fixtures (earlier generators, checks and other scripts), not part of src
sys.path += [str(FIX / d) for d in (".", "spec", "runs/run2/ladder", "runs/run2/x")]
from monologos import (
    claim_nli,  # noqa: E402
    pipeline,  # noqa: E402
)

_V3 = dict(pipeline.__dict__)  # the module as first imported


@pytest.fixture(autouse=True)
def _no_claim_judge():
    """driver.main configures the claim judge globally; each test starts without it (test_claim_nli sets a stub)."""
    claim_nli.JUDGE = None
    yield
    claim_nli.JUDGE = None


@pytest.fixture(autouse=True)
def _v3_stays_as_imported():
    """test_exact_router reloads pipeline (new classes); later tests that were parametrised with the old ones would fail."""
    yield
    if pipeline.Scorer is not _V3["Scorer"]:
        pipeline.__dict__.clear()
        pipeline.__dict__.update(_V3)


def _known_failures():
    rows = []
    for line in (Path(__file__).parent / "known-failures.tsv").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            nodeid, kind, reason = line.split("\t")
            rows.append((nodeid, kind, reason))
    return rows


def pytest_collection_modifyitems(config, items):
    """Marks the tests listed in known-failures.tsv (xfail or skip, with the reason given there)."""
    known = _known_failures()
    for item in items:
        nid = item.nodeid.removeprefix("tests/")
        for prefix, kind, reason in known:
            if nid == prefix:
                item.add_marker(
                    pytest.mark.skip(reason=reason)
                    if kind == "skip"
                    else pytest.mark.xfail(reason=reason, strict=kind == "xfail")
                )
                break
