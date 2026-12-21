"""The difficulty ladder: renderers of labelled PART puzzles from level L0 (organiser-like) to L7 (ill-formed input).

levels   the level grammar and renderer (one wording family, one level)
sets     the ladder sets: every family, level and covering spec; exhaustive small graphs; hell (L6)
inferno  L7: ill-formed inputs without gold, and a robustness run of the systems over them
graphs   uniform random DAGs and graph-class counts (nauty)
covering covering arrays over the realisation factors
rowcheck, realised, hygiene   checks of rendered rows (gold, realised factors, data defects)
lexvar, nuance, splits        lexical variants, nuance variants, train/dev/eval split manifest
"""
