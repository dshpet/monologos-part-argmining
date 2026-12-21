"""Feature dimensions of the run-2 ladder (SPACE.md as data) and annotate(): tag ANY puzzle
(ladder-generated or from an existing set) with its feature vector.

Levels: baseline < mild < hard < extreme. annotate() prefers construction metadata (row["features"]),
then falls back to rules over the row's own fields (axes/level/tier/layout/shape/handwritten/...).

    from features import DIMENSIONS, LEVELS, annotate, level_index
"""

from __future__ import annotations

LEVELS = ("baseline", "mild", "hard", "extreme")

# dim -> (capability, short name)
DIMENSIONS: dict[str, tuple[str, str]] = {
    "D01": ("C1", "line splitting"),
    "D02": ("C2", "speaker frame"),
    "D03": ("C3", "target form"),
    "D04": ("C4", "relation surface"),
    "D05": ("C5", "name form"),
    "D06": ("C6", "rule position/phrasing"),
    "D07": ("C7", "question form"),
    "D08": ("C8", "roster"),
    "D09": ("C9", "distractor density"),
    "D10": ("C10", "graph size"),
    "D11": ("C10", "graph shape"),
    "D12": ("C11", "line order"),
    "D13": ("C12", "layout"),
    "D14": ("C13", "answer format"),
}

CAPABILITIES: dict[str, str] = {
    "C1": "segmentation", "C2": "speaker identification", "C3": "target identification",
    "C4": "relation reading under the literal rule", "C5": "names and identity", "C6": "rule reading",
    "C7": "claim and question reading", "C8": "witness set", "C9": "irrelevant material",
    "C10": "graph solving at scale", "C11": "order", "C12": "formatting and noise",
    "C13": "answer conventions",
}

BASELINE: dict[str, str] = {d: "baseline" for d in DIMENSIONS}


def level_index(level: str) -> int:
    return LEVELS.index(level) if level in LEVELS else 0


def capabilities_of(vec: dict[str, str]) -> list[str]:
    """Capability ids touched by a feature vector (every dim maps to its capability)."""
    return sorted({DIMENSIONS[d][0] for d in vec})


def tier_of(vec: dict[str, str]) -> str:
    """T0..T4 from the strongest level present (extreme on 2+ dims or a wild set -> T4)."""
    idx = max((level_index(v) for v in vec.values()), default=0)
    n_extreme = sum(1 for v in vec.values() if v == "extreme")
    if idx == 3 and n_extreme >= 2:
        return "T4"
    return f"T{idx}"


# rules over an existing set's own fields (runs/taggers2/r5/eval, runs/v3/sets rows carry
# axes/level/tier/layout/shape/head_len/handwritten/...); unknown dimensions stay baseline.
_AXIS_MAP = {
    "segmentation": "D01", "speaker": "D02", "speaker-frame": "D02", "target": "D03",
    "relation": "D04", "attack-word": "D04", "names": "D05", "identity": "D05",
    "rule": "D06", "question": "D07", "witnesses": "D08", "roster": "D08",
    "irrelevant": "D09", "noise": "D09", "size": "D10", "scale": "D10",
    "shape": "D11", "order": "D12", "layout": "D13", "format": "D13", "answer": "D14",
}
_LEVEL_WORDS = {
    "baseline": "baseline", "L0": "baseline", "control": "baseline",
    "mild": "mild", "L1": "mild",
    "hard": "hard", "L2": "hard", "L3": "hard",
    "extreme": "extreme", "L4": "extreme",
}


def annotate(row: dict) -> dict[str, str]:
    """The row's feature vector: construction metadata wins; else rules over its fields."""
    if isinstance(row.get("features"), dict) and row["features"] and all(
            k in DIMENSIONS and v in LEVELS for k, v in row["features"].items()):
        vec = dict(BASELINE)
        for d, v in row["features"].items():
            vec[d] = v
        return vec
    if "axes" in row or "level" in row or "layout" in row:  # our gen2/gen3/gen4 rows: rules over their metadata
        return annotate_gen3(row)
    vec = dict(BASELINE)
    axes = row.get("axes")
    if isinstance(axes, dict):
        for k, v in axes.items():
            d = _AXIS_MAP.get(str(k).lower())
            lvl = _LEVEL_WORDS.get(str(v).lower())
            if d and lvl:
                vec[d] = lvl
            elif d and str(v).lower() in LEVELS:
                vec[d] = str(v).lower()
    elif isinstance(axes, list):
        for a in axes:
            parts = str(a).lower().replace("-", ":").split(":")
            d = _AXIS_MAP.get(parts[0])
            lvl = next((p for p in parts[1:] if p in LEVELS or p in _LEVEL_WORDS), None)
            if d and lvl:
                vec[d] = _LEVEL_WORDS.get(lvl, lvl) if lvl in _LEVEL_WORDS else lvl
    lvl = str(row.get("level", "")).lower()
    if lvl in _LEVEL_WORDS:  # a single-level set: the generator's headline axis rises to it
        for d in ("D04", "D05", "D09", "D10"):
            if row.get("axes") is None:
                vec[d] = _LEVEL_WORDS[lvl]
    if str(row.get("layout", "")).lower() in ("markdown", "json", "bullets", "numbered"):
        vec["D13"] = "hard"
    if row.get("handwritten") or row.get("nuance"):
        vec["D04"] = max(vec["D04"], "hard", key=level_index)
    if isinstance(row.get("head_len"), (int, float)) and row["head_len"] >= 60:
        vec["D10"] = max(vec["D10"], "hard", key=level_index)
    if row.get("has_cycle"):
        vec["D11"] = "extreme"
    return vec


_SIZE_BANDS = ((10, "baseline"), (30, "mild"), (80, "hard"), (10**9, "extreme"))


def _size_level(n: int) -> str:
    return next(lvl for cap, lvl in _SIZE_BANDS if n <= cap)


def annotate_gen3(row: dict) -> dict[str, str]:
    """Rules over our existing generator rows (gen2/gen3/gen4: fields axes, level, layout, shape,
    edges, witnesses, silent, has_cycle). Approximate by construction: the old generators name
    their axes with assumption codes and short names, not with this space's levels."""
    vec = dict(BASELINE)
    ax = {str(a).lower() for a in (row.get("axes") or [])}
    lvl = row.get("level")
    lvl = int(lvl) if isinstance(lvl, (int, float)) else -1
    layout = str(row.get("layout") or "").lower()
    shape = str(row.get("shape") or "").lower()
    labs = {e[2] for e in row.get("edges", []) if len(e) > 2}
    # D01 segmentation / D13 layout
    d1 = d13 = "baseline"
    if layout in ("numbered", "bullet"):
        d1 = d13 = "mild"
    if layout in ("prose", "joined", "paren", "statement", "md_numbered", "md_bullets"):
        d1 = d13 = "hard"
    if layout in ("markdown", "mixed", "json") or "garble" in ax:
        d1 = d13 = "extreme" if layout in ("json", "mixed") or "garble" in ax else "hard"
    vec["D01"], vec["D13"] = d1, d13
    # D02 speaker frame
    d2 = "baseline" if lvl <= 0 else "mild" if lvl <= 2 else "hard"
    if ax & {"coref", "joint", "quote", "passive", "dialogue"}:
        d2 = "hard"
    if any(a.startswith("coref_hard") for a in ax) or "garble" in ax or lvl >= 4:
        d2 = "extreme"
    vec["D02"] = d2
    # D03 target
    d3 = "baseline"
    if ax & {"coref", "refs", "ref"} or "coref_hard_target" in ax:
        d3 = "mild"
    if "many" in ax or "allothers" in ax or "all_others" in ax or "coref_hard_target" in ax:
        d3 = "hard"
    vec["D03"] = d3
    # D04 relation surface: which labels the puzzle's edges carry
    d4 = "baseline"
    if labs - {"PRED"}:
        d4 = "mild"
    if labs & {"SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK"}:
        d4 = "hard"
    if row.get("handwritten") or row.get("nuance") or "quote" in ax or "beyond" in ax or lvl >= 4:
        d4 = "extreme"
    vec["D04"] = d4
    # D05 names
    d5 = "baseline"
    if row.get("aliases") or ax & {"aliases", "nick", "nickname", "titles", "names_mild"}:
        d5 = "mild"
    if "names" in ax:
        d5 = "hard"
    if lvl >= 4 and "names" in ax:
        d5 = "extreme"
    vec["D05"] = d5
    # D06 rule / D07 question / D14 answer format
    d6 = d7 = d14 = "baseline"
    if ax & {"prompt", "question", "rule", "rulepos", "claim"} or lvl >= 3:
        d6 = d7 = "hard"
    if ax & {"prompt", "question", "rule", "rulepos"}:
        d14 = "mild"
    vec["D06"], vec["D07"], vec["D14"] = d6, d7, d14
    # D08 witness set
    d8 = "baseline"
    if row.get("witnesses"):
        d8 = "mild"
    if row.get("silent"):
        d8 = "hard"
    vec["D08"] = d8
    # D09 irrelevant material
    d9 = "baseline"
    if ax & {"garble", "offensive", "noise", "distractor", "filler", "unrel", "irrelevant"} or lvl >= 3:
        d9 = "hard"
    if "offensive" in ax or "garble" in ax or lvl >= 4:
        d9 = "extreme"
    vec["D09"] = d9
    # D10 size
    vec["D10"] = _size_level(len(row.get("gold_speakers") or [s for s in row.get("statements", []) if s.get("speaker")]))
    # D11 shape
    d11 = "baseline"
    if shape in ("dag", "diamond", "mixed", "mutual_pair_in_dag") or "struct" in ax:
        d11 = "mild"
    if shape.startswith("scale") or shape.startswith("cycle") or shape in ("components", "forest", "deep500"):
        d11 = "hard"
    if row.get("has_cycle"):
        d11 = "extreme"
    vec["D11"] = d11
    # D12 order: same statement order in both prompts?
    vec["D12"] = "baseline" if _same_order(row) else "mild"
    return vec


def _same_order(row: dict) -> bool:
    b, m = row.get("binary_prompt") or "", row.get("multi_label_prompt") or ""
    pos_b, pos_m = [], []
    for st in (row.get("statements") or [])[:6]:
        t = (st.get("text") or "")[:40]
        if len(t) < 8:
            continue
        pos_b.append(b.find(t))
        pos_m.append(m.find(t))
    pos_b = [p for p in pos_b if p >= 0]
    pos_m = [p for p in pos_m if p >= 0]
    return len(pos_b) < 2 or pos_b == pos_m
