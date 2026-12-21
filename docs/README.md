# Site

Static pages for GitHub Pages (serve `docs/`): `index.html` walks one puzzle through the system, `problem-space.html`
shows the two layers of the task and the difficulty ladder, `explorer.html` shows real ladder puzzles as Monologos
read them. The pages need no build step and make no external requests; `assets/graph.js` draws attack graphs and runs
the grounded semantics in the browser.

`data/ladder.json` and `data/explorer.json` come from a ladder sample and its predictions:

    python scripts/site/build_data.py SAMPLE.jsonl PRED.jsonl --out docs/data

PRED is `monologos predict` on SAMPLE, with its trace `PRED.trace.jsonl` beside it. Puzzles marked offensive are never
shown.
