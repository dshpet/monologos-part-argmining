"""Independent, fail-closed checker for prompt-grounded PART answer certificates.

Only the standard library is imported. Neither v3, its parser/solver, nor the
certificate producer is trusted or imported. Offsets count Unicode characters;
line indices are zero-based in prompt.splitlines(). Unsupported language is a
rejection, not a claim that the answer is false.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import TypedDict


class Rejected(ValueError):
    """A stable reason code followed by optional diagnostic context."""


class Verdict(TypedDict):
    accepted: bool
    reasons: list[str]


def require(condition: object, reason: str) -> None:
    if not condition:
        raise Rejected(reason)


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


# Deliberately small grammar: a certificate is allowed to abstain. No fallback
# guesses, lexicon-based relation substitutions, coreference, or learned assets.
RULE = re.compile(
    r"Witnesses should always be believed\s+unless there is believable testimony "
    r"that they are\s+(?P<relation>[^.\n]+)\.",
    re.I,
)
HEADER = re.compile(r"Now consider the\s+following facts:\s*", re.I)
QUESTION = re.compile(r"Final question:\s*(?P<question>.*?)\nEnd your answer with:", re.I | re.S)
SPEECH = (
    r"says|said|claims|claimed|states|stated|testifies|testified|reports|reported|"
    r"asserts|asserted|insists|insisted|argues|argued|declares|declared|alleges|alleged|"
    r"maintains|maintained|contends|contended|notes|noted|affirms|affirmed|swears|swore"
)
FRAMES = (
    re.compile(r"^(?:Witness |The witness )?(?P<speaker>.+?) (?:" + SPEECH + r")\s+that\s+(?P<body>.+)$"),
    re.compile(r"^According to (?P<speaker>[^,]+),\s*(?P<body>.+)$"),
    re.compile(r"^(?P<speaker>[^:]+):\s*(?P<body>.+)$"),
)
NAME_TOKEN = re.compile(r"[^\W\d_][\w'’.-]*\Z", re.UNICODE)
PARTICLES = frozenset(
    "van von de der den da di du del della la le bin ibn al el ten ter dos das zu bint abu ben".split()
)
NON_NAMES = frozenset(
    "he she they it this that the witness someone somebody nobody everyone counsel prosecutor defence defense".split()
)


def name_ok(name: str) -> bool:
    parts = name.split()
    return (
        bool(parts)
        and norm(name) not in NON_NAMES
        and parts[0].casefold() not in NON_NAMES
        and all(NAME_TOKEN.fullmatch(p) and (p[0].isupper() or p in PARTICLES or not p[0].islower()) for p in parts)
    )


def unquote(text: str) -> str:
    text = text.strip()
    for left, right in (('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")):
        if text.startswith(left) and text.endswith(right):
            return text[1:-1].strip()
    return text


def parse_prompt(prompt: str, multi: bool) -> dict:
    """Reconstruct all supported testimony, speakers and literal edges from text."""
    require(isinstance(prompt, str) and bool(prompt), "prompt_type")
    rules = list(RULE.finditer(prompt))
    require(len(rules) == 1, "rule_unsupported_or_ambiguous")
    rule = rules[0]
    header = HEADER.search(prompt, rule.end())
    question = QUESTION.search(prompt)
    require(header is not None and question is not None, "layout_unsupported")
    assert header is not None and question is not None
    require(rule.end() <= header.start() < header.end() < question.start(), "layout_order")
    # Extra instructions in these regions would need their own semantics.
    require(not prompt[rule.end() : header.start()].strip(), "extra_rule_instruction")
    prefix = norm(prompt[: rule.start()])
    require(prefix in ("", "the following is a reasoning puzzle."), "preamble_unsupported")
    q = norm(question.group("question"))
    trailer = prompt[question.end() :]
    if multi:
        require(q == "which witnesses can be believed?", "multi_question_unsupported")
        require(
            re.fullmatch(
                r'\s*"Answer: list of names that can be believed"\.\s*'
                r"(?:E\.g\. Answer: \['[^'\n]+', '[^'\n]+'\]\.?)?\s*",
                trailer,
            ),
            "trailer_unsupported",
        )
        claim = None
    else:
        match = re.fullmatch(r"can we believe that\s+(.+)\?", q)
        require(match is not None, "binary_question_unsupported")
        assert match is not None
        claim = match.group(1)
        require(re.fullmatch(r'\s*"Answer: yes or no"\.\s*', trailer), "trailer_unsupported")
    relation = rule.group("relation").strip()
    statements, edges, claimers = [], [], set()
    edge_spans = {}
    cursor = 0
    for li, raw in enumerate(prompt.splitlines(keepends=True)):
        line = raw.rstrip("\r\n")
        start, end = cursor, cursor + len(line)
        cursor += len(raw)
        if end <= header.end() or start >= question.start() or not line.strip():
            continue
        # A wrapped physical line or a joined sentence is rejected; no silent
        # discarding of a testimony the independent parser does not understand.
        require(start >= header.end() and end <= question.start(), "testimony_boundary")
        match = next((m for pattern in FRAMES if (m := pattern.fullmatch(line.strip()))), None)
        require(match is not None, "statement_frame_unsupported")
        assert match is not None
        speaker, body = match.group("speaker").strip(), match.group("body").strip()
        require(name_ok(speaker), "speaker_name_unsupported")
        indent = len(line) - len(line.lstrip())
        speaker_start = indent + match.start("speaker")
        source_span = [speaker_start, speaker_start + len(speaker)]
        statement = {"line_index": li, "text": line, "speaker": speaker, "body": body}
        statements.append(statement)
        core = unquote(body).rstrip(".").strip()
        require(not re.search(r"[!?;\n]|(?<!\d)[.:]|[.:](?!\d)", core), "statement_compound_unsupported")
        require(not re.search(r"\b(?:" + SPEECH + r")\b", core, re.I), "statement_nested_speech")
        require(
            not re.search(r"\b(?:and|or|if|unless|whether|because|but)\b", core, re.I), "statement_scope_unsupported"
        )
        # A literal edge must be the whole unqualified assertion. Occurrence of
        # the rule phrase inside a denial, quotation, hedge, or larger clause is
        # insufficient. Refuse rather than deciding those scopes heuristically.
        attack = re.fullmatch(
            r"(?P<target>.+?)\s+(?:is|was|are|were)\s+(?P<relation>" + re.escape(relation) + ")", core, re.I
        )
        if attack:
            target = attack.group("target").strip()
            require(name_ok(target), "attack_target_unsupported")
            edges.append((speaker, target, li))
            body_start = indent + match.start("body")
            core_start = line.index(core, body_start)
            target_start = core_start + attack.start("target")
            edge_spans[(speaker, target, li)] = {
                "source_span": source_span,
                "target_span": [target_start, target_start + len(target)],
                "relation_span": [core_start + attack.start("relation"), core_start + attack.end("relation")],
            }
        elif re.search(r"(?<!\w)" + re.escape(relation) + r"(?!\w)", body, re.I):
            raise Rejected("relation_scope_unsupported")
        if not multi:
            assert isinstance(claim, str)
            if norm(core) == claim:
                claimers.add(speaker)
            elif claim in norm(core):
                raise Rejected("claim_scope_unsupported")
    require(bool(statements), "no_testimony")
    spellings = {s["speaker"] for s in statements} | {b for _, b, _ in edges}
    require(len(spellings) == len({s.casefold() for s in spellings}), "identity_case_collision")
    return {
        "rule": relation,
        "rule_span": list(rule.span("relation")),
        "statements": statements,
        "speakers": {s["speaker"] for s in statements},
        "edges": edges,
        "claimers": claimers,
        "edge_spans": edge_spans,
    }


def grounded(nodes: set[str], edges: set[tuple[str, str]]) -> dict[str, tuple[str, int]]:
    """Iterate from unattacked arguments; never accept an arbitrary fixed point."""
    incoming = {n: {a for a, b in edges if b == n} for n in nodes}
    labels: dict[str, tuple[str, int]] = {}
    for step in range(len(nodes) + 1):
        fresh_in = {n for n in nodes - labels.keys() if all(labels.get(a, (None,))[0] == "OUT" for a in incoming[n])}
        if not fresh_in:
            break
        labels.update({n: ("IN", step) for n in fresh_in})
        fresh_out = {b for a, b in edges if a in fresh_in and b not in labels}
        labels.update({n: ("OUT", step) for n in fresh_out})
    require(labels.keys() == nodes, "grounded_undecided")
    return labels


def span_text(line: str, span: object, reason: str) -> str:
    require(isinstance(span, list) and len(span) == 2, reason)
    assert isinstance(span, list)
    a, b = span
    require(type(a) is int and type(b) is int and 0 <= a < b <= len(line), reason)
    return line[a:b]


def check_prompt(prompt: str, certificate: dict, multi: bool) -> None:
    require(isinstance(certificate, dict), "certificate_type")
    require(certificate.get("prompt_sha256") == hashlib.sha256(prompt.encode()).hexdigest(), "prompt_digest")
    independent = parse_prompt(prompt, multi)
    require(
        certificate.get("rule") == {"relation": independent["rule"], "span": independent["rule_span"]}, "rule_evidence"
    )
    nodes = certificate.get("nodes")
    require(isinstance(nodes, list) and all(isinstance(n, str) for n in nodes), "nodes_type")
    assert isinstance(nodes, list)
    require(len(nodes) == len(set(nodes)) and set(nodes) == independent["speakers"], "speaker_coverage")
    require(all(n in prompt for n in nodes), "node_not_verbatim")
    by_line = {s["line_index"]: s for s in independent["statements"]}
    cited = certificate.get("statements")
    require(isinstance(cited, list), "statements_type")
    assert isinstance(cited, list)
    seen = set()
    for statement in cited:
        li = statement.get("line_index")
        require(type(li) is int and li in by_line and li not in seen, "statement_line")
        seen.add(li)
        expected = by_line[li]
        require(statement.get("text") == expected["text"], "statement_text")
        require(statement.get("speaker") == expected["speaker"] and not statement.get("also"), "statement_speaker")
    require(seen == by_line.keys(), "testimony_coverage")
    actual = set()
    prompt_lines = prompt.splitlines()
    evidence = certificate.get("attacks")
    require(isinstance(evidence, list), "attacks_type")
    assert isinstance(evidence, list)
    for edge in evidence:
        source, target, li = edge.get("source"), edge.get("target"), edge.get("line_index")
        require(type(li) is int and li in by_line, "edge_line")
        require(isinstance(source, str) and isinstance(target, str), "edge_names")
        require(source == by_line[li]["speaker"], "edge_source")
        line = prompt_lines[li]
        require(span_text(line, edge.get("source_span"), "edge_source_span") == source, "edge_source_span")
        require(span_text(line, edge.get("target_span"), "edge_target_span") == target, "edge_target_span")
        require(
            norm(span_text(line, edge.get("relation_span"), "edge_relation_span")) == norm(independent["rule"]),
            "edge_relation_span",
        )
        key = (source, target, li)
        require(key in set(independent["edges"]) and key not in actual, "edge_not_asserted_or_duplicate")
        require(all(edge.get(k) == value for k, value in independent["edge_spans"][key].items()), "edge_span_binding")
        actual.add(key)
    # Graph-level completeness, preserving one cited line for each decoded edge.
    expected_pairs = {(a, b) for a, b, _ in independent["edges"]}
    require({(a, b) for a, b, _ in actual} == expected_pairs, "edge_coverage")
    graph = {(a, b) for a, b in expected_pairs if b in nodes}
    projection = certificate.get("speaker_edges")
    require(isinstance(projection, list), "speaker_edge_projection")
    assert isinstance(projection, list)
    require(
        all(isinstance(e, list) and len(e) == 2 and all(isinstance(n, str) for n in e) for e in projection),
        "speaker_edge_projection",
    )
    projected_pairs = [tuple(e) for e in projection]
    require(
        len(projected_pairs) == len(set(projected_pairs)) and set(projected_pairs) == graph, "speaker_edge_projection"
    )
    decoded = grounded(set(nodes), graph)
    supplied = certificate.get("labelling")
    require(isinstance(supplied, dict) and supplied.keys() == decoded.keys(), "labelling_coverage")
    assert isinstance(supplied, dict)
    for node, (status, step) in decoded.items():
        entry = supplied[node]
        require(isinstance(entry, dict) and entry.get("status") == status, "grounded_label")
        require(type(entry.get("round")) is int and entry["round"] == step, "grounded_round")
        if status == "OUT":
            attacker = entry.get("attacker")
            require((attacker, node) in graph and decoded[attacker][0] == "IN", "out_attacker")
            require(decoded[attacker][1] <= step, "out_attacker_round")
        else:
            require(entry.get("attacker") is None, "in_attacker")
            require(all(decoded[a][0] == "OUT" for a, b in graph if b == node), "in_attackers")
    claimers = certificate.get("claimers")
    require(isinstance(claimers, list) and len(claimers) == len(set(claimers)), "claimers_type")
    assert isinstance(claimers, list)
    # The multi prompt has no binary claim. Its field is intentionally empty;
    # binary claimers have independent, complete line evidence in that prompt.
    require(set(claimers) == independent["claimers"], "claimer_coverage")
    believed = {n for n, (status, _) in decoded.items() if status == "IN"}
    answer = certificate.get("answer")
    if multi:
        require(isinstance(answer, list) and all(isinstance(n, str) for n in answer), "answer_type")
        assert isinstance(answer, list)
        require(len(answer) == len({n.casefold() for n in answer}), "answer_duplicates")
        require(all(n in prompt for n in answer), "answer_not_verbatim")
        require({n.casefold() for n in answer} == {n.casefold() for n in believed}, "answer_multi")
    else:
        require(answer == ("yes" if believed & independent["claimers"] else "no"), "answer_binary")


def check(row: dict, certificate: dict) -> Verdict:
    """Return structured rejection reasons; malformed input must never pass."""
    errors = []
    if (
        not isinstance(certificate, dict)
        or type(certificate.get("schema")) is not int
        or certificate.get("schema") != 1
        or certificate.get("id") != row.get("id")
    ):
        return {"accepted": False, "reasons": ["envelope"]}
    for key, field, multi in (("binary", "binary_prompt", False), ("multi", "multi_label_prompt", True)):
        try:
            check_prompt(row[field], certificate[key], multi)
        except Rejected as error:
            errors.append(f"{key}:{error}")
        except KeyError, TypeError, ValueError, IndexError, AttributeError, RecursionError:
            errors.append(f"{key}:malformed_certificate")
    return {"accepted": not errors, "reasons": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("certificates", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = {}
    for row in map(json.loads, args.data.open()):
        if row["id"] in rows:
            raise SystemExit("data_id_duplicate")
        rows[row["id"]] = row
    multiplicity = Counter()
    for certificate in map(json.loads, args.certificates.open()):
        multiplicity[certificate.get("id")] += 1
    reasons, seen = Counter(), set()
    accepted, extra_rejected = 0, 0
    with args.out.open("w") as out:
        for certificate in map(json.loads, args.certificates.open()):
            identifier = certificate.get("id")
            verdict: Verdict
            if identifier not in rows or multiplicity[identifier] != 1:
                verdict = {"accepted": False, "reasons": ["id_unknown_or_duplicate"]}
            else:
                verdict = check(rows[identifier], certificate)
            seen.add(identifier)
            accepted += verdict["accepted"]
            extra_rejected += identifier not in rows
            reasons.update(verdict["reasons"])
            out.write(json.dumps({"id": identifier, **verdict}) + "\n")
        for identifier in rows.keys() - seen:
            reasons.update(["certificate_missing"])
            out.write(json.dumps({"id": identifier, "accepted": False, "reasons": ["certificate_missing"]}) + "\n")
    print(
        json.dumps(
            {
                "rows": len(rows),
                "certified": accepted,
                "rejected": len(rows) - accepted,
                "extra_rejected_records": extra_rejected,
                "reasons": dict(reasons),
            }
        )
    )
    if accepted != len(rows) or extra_rejected:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
