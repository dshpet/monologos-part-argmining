"""`monologos` command line.

    monologos predict TEST.jsonl --tagger DIR_OR_HF_ID --out RUN.jsonl [--device cuda|cpu] [--trace TRACE.jsonl]
    monologos eval DATA.jsonl --tagger DIR_OR_HF_ID [--device cuda|cpu] [--policy LIT]
    monologos pipeline ARGS...     the driver itself, with its own defaults
    monologos --version            the installed version

`predict` and `eval` use the configuration of the submitted runs (RUN_DEFAULTS and RUN_ARGS below: the certified
router, witness-list and roster handling, hearsay and natural-phrase parsing, strict identity, the literal attack
policy LIT). Any other option of the driver (`monologos pipeline --help`) is passed on, and an option given on the
command line replaces the run's value. Each switch in RUN_DEFAULTS is an environment variable; a value already set in
the environment wins. The switches are read when the pipeline is imported, so they are set before the import.

`monologos pipeline` runs the driver without the run configuration: its defaults are the research ones (oracle
scorer, policy R1, CPU) and no switch is set."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"

RUN_DEFAULTS = {
    "PART_IDENTITY_CALIB": str(ASSETS / "calib-m4.json"),  # look-alike name calibration of the submitted runs
    "PART_ROUTER": "1",  # certified exact router for prompts its gate admits
    "PART_ROUTERGATE": str(ASSETS / "routergate"),
    "PART_FAIL_ANSWERS": "1",  # failure ladder: router, retry with twice the budget, then a default answer
    "PART_SELFPAIR_SECOND": "1",
    "PART_ROSTER_APART": "1",
    "PART_SPEAKERS_APART": "1",
    "PART_NO_FUZZY": "1",
    "PART_ID_STRICT": "1",
    "PART_HEARSAY": "1",
    "PART_NATPARSE": "1",
    "PART_VERB_FORMS": "0",
    "PART_ID_STRICT_SURFACE": "1",
}

RUN_ARGS = ["--policy", "LIT", "--ref-fb", "off", "--roster", "out", "--witnesses-field", "--no-fuzzy"]

USAGE = __doc__.split("\n\n")[1]


def _given(options: list[str]) -> set[str]:
    """The option names on a command line, with `--name=value` counted as `--name`."""
    return {a.split("=", 1)[0] for a in options if a.startswith("--")}


def _run_parser(cmd: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=f"monologos {cmd}",
        allow_abbrev=False,  # an abbreviated option would pass on to the driver and lose to the run's own
        description=(
            "Answer PART puzzles with the configuration of the submitted runs."
            if cmd == "predict"
            else "Score the system against the gold answers of a labelled PART file."
        ),
        epilog="Every other option of the driver is passed on: see `monologos pipeline --help`.",
    )
    gold = "" if cmd == "predict" else ", binary, multi_label"
    ap.add_argument("data", help=f"PART JSONL (id, binary_prompt, multi_label_prompt{gold})")
    ap.add_argument("--tagger", required=True, help="the trained pair tagger: a folder or a Hugging Face id")
    ap.add_argument("--device", help="cuda or cpu (default: cuda when torch sees a GPU, else cpu)")
    if cmd == "predict":
        ap.add_argument("--out", required=True, help="answers, one JSON line per item")
        ap.add_argument("--trace", help="each item's reading and graph (default: OUT with .trace.jsonl)")
    return ap


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return
    if argv[0] in ("-V", "--version"):
        from importlib.metadata import PackageNotFoundError, version

        try:
            print(f"monologos {version('monologos')}")
        except PackageNotFoundError:  # run from a source tree without installing
            print("monologos (not installed)")
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "pipeline":
        from monologos import driver

        driver.main(rest)
        return
    if cmd not in ("predict", "eval"):
        sys.exit(f"unknown command {cmd!r}\n{USAGE}")
    ap = _run_parser(cmd)
    a, extra = ap.parse_known_args(rest)
    if not Path(a.tagger).is_dir() and (a.tagger.startswith(("/", ".")) or a.tagger.count("/") != 1):
        ap.error(f"--tagger {a.tagger}: no such folder (a Hugging Face id has the form owner/name)")
    if a.device is not None and not re.fullmatch(r"cpu|cuda(:\d+)?", a.device):
        ap.error(f"--device {a.device}: use cuda, cuda:N or cpu (cuda also on ROCm)")
    if a.device is None:
        import torch

        a.device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.device == "cpu":
            print("no GPU visible to torch: running on the CPU, several times slower", file=sys.stderr)
    given = _given(extra)
    if "--scorer" in given:  # the run's scorer is the tagger named by --tagger
        ap.error("--scorer: use --tagger here, or `monologos pipeline` for another scorer")
    args = [a.data, *extra, "--scorer", f"tagger:{a.tagger}", "--device", a.device]
    for j, opt in enumerate(RUN_ARGS):
        if opt.startswith("--") and opt not in given:
            args.append(opt)
            if j + 1 < len(RUN_ARGS) and not RUN_ARGS[j + 1].startswith("--"):
                args.append(RUN_ARGS[j + 1])
    if cmd == "predict":
        trace = a.trace or ",".join(str(Path(p).with_name(Path(p).stem + ".trace.jsonl")) for p in a.out.split(","))
        args += ["--out", a.out, "--trace", trace]
    for k, v in RUN_DEFAULTS.items():
        os.environ.setdefault(k, v)
    from monologos import driver

    driver.main([cmd, *args])


if __name__ == "__main__":
    main()
