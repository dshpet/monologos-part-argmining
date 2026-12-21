# Router gate

This folder holds the admission gate of the certified exact router (`monologos.exact_router`): the check that decides
which prompts match the organisers' template closely enough to be answered by rule. `gate.py` and `check_pc.py` are byte for byte the files the
submitted runs loaded.

`template.json` differs from the submitted file (SHA-256 `757a1580…a9d76`) in two ways. The development paths in its
`sources` block are replaced by descriptions, and 72 banned claim phrases are left out (the gate turns away a prompt
whose claim contains a banned phrase). Those 72 came from the ICTY transcripts, whose terms of use do not allow
redistribution: 54 share a 40-character stretch with the transcripts, and 18 shorter ones were harvested from them
alone. None of the 6,000 training and 6,000 test prompts contains one of the 72, so the gate admits the same prompts.

`exact_router.GATE_SHA256` pins the SHA-256 of the three shipped files, and a file with any other content does not
load. Each run records the digests in its `*.trace.jsonl.gate.json` receipt. The text of the files is therefore left as
it was written during development, and a few names in it refer to that work:

- **P0-4**: the plan item that introduced the gate.
- **proof-c**: the independent puzzle checker; `check_pc.py` is its bundled copy.
- **derive.py**: the offline script that built `template.json` from the organisers' training file (the same bytes as
  `data/part/train.jsonl`) and the attack lexicon of the lexicon harvest. It is not shipped, since it reads that harvest's
  development files. `template.json` keeps what it derived and, under `sources`, a description and the SHA-256 of each
  input.

A changed gate needs new digests in `exact_router.GATE_SHA256`, and its receipt then no longer matches the submitted
run's.
