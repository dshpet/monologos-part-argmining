"""Monologos: PART witness-testimony puzzles read into an attack graph and answered by its grounded extension.

The supported entry point is the command line (`monologos predict|eval|pipeline`, module `cli`). From Python, run the
same configuration in-process with

    from monologos import cli
    cli.main(["predict", "puzzles.jsonl", "--tagger", "dshpet/monologos-part-tagger", "--out", "run.jsonl"])

before anything has imported `monologos.pipeline`: the method switches (`PART_*`, docs/architecture.md#switches) are
environment variables that each module reads once, when it is imported, and `cli` sets the submitted runs' values
first. The parts can be used on their own: `rules_reader.parse` (a puzzle's layout), `people` (who is who),
`pipeline.Scorer` (the pair tagger), `pipeline.read` (one prompt to an answer and its graph) and `ladder` (labelled
puzzle generators). docs/architecture.md maps every module; CONTRIBUTING.md says where to change what.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("monologos")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0+unknown"
