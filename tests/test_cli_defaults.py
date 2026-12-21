"""The command line: every switch `monologos predict` and `eval` set (cli.RUN_DEFAULTS) is read by the package (a
renamed switch must not leave the command line setting a name nothing reads), and the checks, defaults and progress
output a run starts and ends with."""

import os
import re

import pytest
from paths import SRC

from monologos import (
    cli,
    driver,  # noqa: E402
)

SOURCES = {p: p.read_text(encoding="utf-8") for p in SRC.rglob("*.py") if p.name != "cli.py"}


@pytest.mark.parametrize("name", sorted(cli.RUN_DEFAULTS))
def test_run_default_is_read(name):
    assert any(re.search(rf"[\"']{name}[\"']", s) for s in SOURCES.values()), f"{name} is set but never read"


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag_prints_one_line(capsys, flag):
    cli.main([flag])
    out = capsys.readouterr().out
    assert re.fullmatch(r"monologos \S.*\n", out), out


def test_missing_training_file_stops_the_run(monkeypatch, tmp_path):
    """The reader takes its placeholder names from the training file: without it a run must stop with a message,
    not answer every item with a fallback."""
    from monologos import paths

    monkeypatch.setattr(paths, "TRAIN", tmp_path / "part/train.jsonl")
    monkeypatch.setattr("sys.argv", ["monologos pipeline", "predict", str(tmp_path / "in.jsonl")])
    with pytest.raises(SystemExit, match="MONOLOGOS_DATA"):
        driver.main()


def test_missing_input_stops_the_run(monkeypatch, tmp_path):

    monkeypatch.setattr("sys.argv", ["monologos pipeline", "predict", str(tmp_path / "in.jsonl")])
    with pytest.raises(SystemExit, match="no such file"):
        driver.main()


def test_a_tagger_path_that_is_no_folder_stops_the_run(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cli.main(["predict", "in.jsonl", "--tagger", str(tmp_path / "missing"), "--out", str(tmp_path / "o.jsonl")])
    assert "no such folder" in capsys.readouterr().err


def test_progress_goes_to_stderr_every_hundred_items_in_a_log(capsys):

    for i in range(1, 251):
        driver.progress("LIT", i, 250, 0.0)
    out = capsys.readouterr()
    assert out.out == "" and [x.split(",")[0] for x in out.err.splitlines()] == [
        "LIT: 100/250 items",
        "LIT: 200/250 items",
    ]


def test_device_defaults_to_what_torch_sees(monkeypatch):
    import torch

    for k, v in cli.RUN_DEFAULTS.items():  # restored after the test: main sets them for the process
        monkeypatch.setenv(k, os.environ.get(k, v))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = []
    monkeypatch.setattr(driver, "main", lambda argv: seen.append(argv))
    cli.main(["eval", "in.jsonl", "--tagger", "owner/name"])
    assert seen and seen[0][seen[0].index("--device") + 1] == "cpu"


def test_an_unknown_device_stops_the_run(capsys):
    with pytest.raises(SystemExit):
        cli.main(["predict", "in.jsonl", "--tagger", "owner/name", "--out", "o.jsonl", "--device", "gpu"])
    assert "cuda, cuda:N or cpu" in capsys.readouterr().err


def test_an_output_folder_stops_the_run(monkeypatch, tmp_path):

    (tmp_path / "in.jsonl").write_text("")
    argv = ["monologos pipeline", "predict", str(tmp_path / "in.jsonl"), "--out", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit, match="is a folder"):
        driver.main()


def test_an_input_without_items_stops_the_run(monkeypatch, tmp_path):

    (tmp_path / "in.jsonl").write_text("\n")
    monkeypatch.setattr("sys.argv", ["monologos pipeline", "eval", str(tmp_path / "in.jsonl")])
    with pytest.raises(SystemExit, match="no items"):
        driver.main()


def test_a_scorer_option_stops_the_run(capsys):
    with pytest.raises(SystemExit):
        cli.main(["eval", "in.jsonl", "--tagger", "owner/name", "--scorer", "oracle"])
    assert "use --tagger here" in capsys.readouterr().err


def test_a_relative_tagger_path_that_is_no_folder_stops_the_run(capsys):
    with pytest.raises(SystemExit):
        cli.main(["eval", "in.jsonl", "--tagger", "models/sub/tagger"])
    assert "no such folder" in capsys.readouterr().err
