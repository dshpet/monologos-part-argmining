# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Harvesters on small fixtures, source configuration, and the stage glue with a fake model (no model is called)."""

from __future__ import annotations

import json
import time
import zipfile

import pytest
from conftest import use, wl

from part_lexicon import lexicon, sources


@pytest.fixture
def wikt(tmp_path):
    rows = [
        {
            "word": "hammered",
            "lang_code": "en",
            "pos": "adj",
            "senses": [
                {"glosses": ["Intoxicated as a result of drugs or alcohol."], "tags": ["slang"]},
                {"glosses": ["Struck with a hammer."]},
            ],
        },
        {"word": "teapot", "lang_code": "en", "pos": "noun", "senses": [{"glosses": ["A vessel for tea."]}]},
        {
            "word": "liar",
            "lang_code": "en",
            "pos": "noun",
            "senses": [
                {"glosses": ["One who tells lies."], "examples": [{"text": "He is a liar."}]},
                {"glosses": ["An old sense."], "tags": ["obsolete"]},
            ],
            "synonyms": [{"word": "fibber"}],
        },
        {"word": "sober", "lang_code": "en", "pos": "adj", "senses": [{"glosses": ["Not drunk."]}]},
        {"word": "spot on", "lang_code": "en", "pos": "adj", "senses": [{"glosses": ["Exactly accurate."]}]},
        {"word": "lügner", "lang_code": "de", "pos": "noun", "senses": [{"glosses": ["liar"]}]},
        {
            "word": "the truth will out",
            "lang_code": "en",
            "pos": "proverb",
            "senses": [{"glosses": ["Lies are eventually exposed."]}],
        },
    ]
    p = wl(tmp_path / "wikt.jsonl", rows)
    use(wiktionary=p)
    return p


# ---------------------------------------------------------------- sources


def test_sources_file_and_cli_pairs(tmp_path, capsys):
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "sources.json").write_text(
        json.dumps(
            {
                "_comment": "ignored",
                "moby": {"path": "data/mthesaur.txt", "title": "x"},
                "cldr": "/abs/annotations-en.xml",
                "collins": {"path": ""},
                "no-such-source": "x",
            }
        )
    )
    got = sources.load_sources(str(cfg / "sources.json"), ["hurtlex=lists/hurtlex_EN.tsv"])
    assert got["moby"] == cfg / "data/mthesaur.txt"  # relative to the file's folder
    assert str(got["cldr"]) == "/abs/annotations-en.xml"
    assert "collins" not in got and "_comment" not in got
    assert str(got["hurtlex"]) == "lists/hurtlex_EN.tsv"  # relative to the working folder
    assert "no-such-source" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        sources.load_sources(None, ["moby"])


def test_every_source_key_is_documented_in_the_example():
    from pathlib import Path

    example = json.loads((Path(__file__).resolve().parents[1] / "sources.example.json").read_text())
    assert {k for k in example if not k.startswith("_")} == set(sources.KEYS)
    assert all(v["path"] == "" for k, v in example.items() if not k.startswith("_"))


def test_missing_sources_are_skipped_with_one_notice(tmp_path, capsys):
    use(moby=tmp_path / "absent.txt")
    for h in (
        "moby",
        "wiktionary",
        "collins",
        "holder",
        "prose",
        "transcripts",
        "ppdb",
        "cap",
        "court2",
        "verbnet",
        "slang",
        "idioms2",
        "verbs",
        "lexvar",
        "cldr",
        "framenet",
        "spears",
        "proverbs",
        "wikt-ext",
    ):
        assert list(lexicon.HARVESTERS[h]()) == [], h
    err = capsys.readouterr().err
    assert err.count("skip moby:") == 1 and "absent.txt" in err
    assert err.count("skip wiktionary:") == 1  # asked by three harvesters, told once
    assert "--source collins=PATH" in err


def test_wordnet_without_data_is_skipped(capsys):
    assert list(lexicon.h_wordnet()) == [] and list(lexicon.h_wn_comp()) == []
    assert "skip wordnet:" in capsys.readouterr().err


def test_brainstorm_reads_the_run_folder(tmp_path):
    lexicon.RUN_DIR.mkdir(parents=True)
    wl(
        lexicon.RUN_DIR / "brainstorm.m.jsonl",
        [{"expr": "two-faced", "gloss": "deceitful", "model": "m", "aspect": "honesty", "facet": "slang"}],
    )
    assert [r["src"] for r in lexicon.h_brainstorm()] == ["brainstorm-m"]


# ---------------------------------------------------------------- harvesters


def test_hint_maps_aspects():
    assert lexicon.hint("Intoxicated as a result of alcohol") == "competence"
    assert lexicon.hint("Not accurate; containing errors") == "truth_of_statement"
    assert lexicon.hint("Uncorroborated by other evidence") == "corroboration"
    assert lexicon.hint("Of good character; dependable") == "vouching"
    assert lexicon.hint("One who tells lies") == "attack"
    assert lexicon.hint("A vessel for tea") == ""


def test_moby_rows_for_seeds(tmp_path):
    use(moby=wl(tmp_path / "m.txt", []))
    (tmp_path / "m.txt").write_text("liar,fibber,storyteller\nteapot,kettle\n", encoding="latin-1")
    assert [(r["expr"], r["seed"]) for r in lexicon.h_moby()] == [("fibber", "liar"), ("storyteller", "liar")]


def test_wiktionary_keeps_seed_senses_and_synonyms(wikt):
    rows = list(lexicon.h_wiktionary())
    assert ("liar", "One who tells lies.") in {(r["expr"], r["gloss"]) for r in rows}
    assert all(r["gloss"] != "An old sense." for r in rows)  # obsolete
    assert {
        "expr": "fibber",
        "pos": "noun",
        "gloss": "synonym of liar",
        "examples": [],
        "src": "wiktionary-syn",
        "seed": "liar",
    } in rows
    assert all(r["expr"] != "lügner" for r in rows)


def test_proverbs(wikt):
    assert [r["expr"] for r in lexicon.h_proverbs()] == ["the truth will out"]


def test_verbnet_keeps_class_frames_and_does_not_invent_commitment(tmp_path):
    vn = tmp_path / "verbnet3"
    vn.mkdir(parents=True)
    (vn / "say-37.7.xml").write_text("""<VNCLASS ID="say-37.7">
      <MEMBERS><MEMBER name="say"/></MEMBERS>
      <FRAMES><FRAME><DESCRIPTION primary="NP V S-Quote"/>
      <EXAMPLES><EXAMPLE>He said hello.</EXAMPLE></EXAMPLES></FRAME></FRAMES>
      <SUBCLASSES><VNSUBCLASS ID="say-37.7-1">
      <MEMBERS><MEMBER name="let_slip"/></MEMBERS>
      <FRAMES><FRAME><DESCRIPTION primary="NP V that S"/></FRAME></FRAMES>
      </VNSUBCLASS></SUBCLASSES></VNCLASS>""")
    (vn / "run-51.3.xml").write_text('<VNCLASS><MEMBERS><MEMBER name="run"/></MEMBERS></VNCLASS>')
    use(verbnet=vn)
    rows = list(lexicon.h_verbnet())
    assert {r["expr"] for r in rows} == {"say", "let slip"}
    slip = next(r for r in rows if r["expr"] == "let slip")
    assert slip["src"] == "verbnet:say-37.7-1"
    assert slip["frames"] == ["NP V S-Quote", "NP V that S"]
    assert slip["examples"] == ["He said hello."]
    assert slip["hint"] == ""


def test_joined_uses_matching_senses_and_hint_for_unknown_words(wikt):
    rows = list(lexicon._joined([("hammered", "slang", "s"), ("teapot", "x", "s"), ("zonkified", "slang word", "s")]))
    by = {(r["expr"], r["gloss"]) for r in rows}
    assert ("hammered", "Intoxicated as a result of drugs or alcohol.") in by
    assert all(r["expr"] != "teapot" for r in rows)
    assert ("zonkified", "slang word") in by
    assert next(r for r in rows if r["expr"] == "hammered")["hint"] == "competence"


def test_joined_without_wiktionary_keeps_the_source_gloss():
    rows = list(lexicon._joined([("hammered", "slang word", "s")]))
    assert rows == [{"expr": "hammered", "pos": "", "gloss": "slang word", "examples": [], "src": "s", "hint": ""}]


def test_wikt_index_skips_obsolete_and_other_languages(wikt):
    idx = lexicon._wikt_index({"liar", "lügner"})
    assert [s["gloss"] for s in idx["liar"]] == ["One who tells lies."]
    assert idx["liar"][0]["examples"] == ["He is a liar."]
    assert "lügner" not in idx


def test_wikt_ext_reaches_new_aspects(wikt):
    exprs = {r["expr"] for r in lexicon.h_wikt_ext()}
    assert {"hammered", "sober", "spot on"} <= exprs
    assert "teapot" not in exprs and "lügner" not in exprs


def test_ppdb_and_conceptnet_rows():
    lines = [
        "[JJ] ||| drunk ||| hammered ||| PPDB2.0Score=3.6 PPDB1.0Score=1 ||| 0-0 ||| Equivalence\n",
        "[JJ] ||| drunk ||| sober ||| PPDB2.0Score=3.1 ||| 0-0 ||| Exclusion\n",
        "[JJ] ||| drunk ||| drinking ||| PPDB2.0Score=2.1 ||| 0-0 ||| Equivalence\n",
        "[JJ] ||| drunk ||| tipsy ||| PPDB2.0Score=3.5 ||| 0-0 ||| Independent\n",
    ]
    assert list(lexicon.ppdb_rows(lines, {"drunk"})) == [
        ("drunk", "hammered", "Equivalence", 3.6),
        ("drunk", "sober", "Exclusion", 3.1),
    ]
    lines = [
        '/a/x\t/r/Antonym\t/c/en/reliable/a\t/c/en/unreliable\t{"weight": 1.0}\n',
        '/a/x\t/r/RelatedTo\t/c/en/liar\t/c/en/pants_on_fire\t{"weight": 2.5}\n',
        '/a/x\t/r/RelatedTo\t/c/en/liar\t/c/en/politician\t{"weight": 1.0}\n',
        '/a/x\t/r/Synonym\t/c/fr/menteur\t/c/en/liar\t{"weight": 1.0}\n',
    ]
    assert list(lexicon.conceptnet_rows(lines, {"reliable", "liar"})) == [
        ("reliable", "unreliable", "antonym"),
        ("liar", "pants on fire", "related to"),
    ]


def test_ppdb_and_conceptnet_harvesters_read_gzip(tmp_path, wikt):
    import gzip

    pp = tmp_path / "ppdb.gz"
    with gzip.open(pp, "wt") as f:
        f.write("[JJ] ||| drunk ||| hammered ||| PPDB2.0Score=3.6 ||| 0-0 ||| Equivalence\n")
    cn = tmp_path / "cn.csv.gz"
    with gzip.open(cn, "wt") as f:
        f.write('/a/x\t/r/Synonym\t/c/en/liar\t/c/en/fibber\t{"weight": 1.0}\n')
    use(wiktionary=wikt, ppdb=pp, conceptnet=cn)
    assert [(r["expr"], r["src"]) for r in lexicon.h_ppdb()] == [("hammered", "ppdb")]
    assert [(r["expr"], r["gloss"]) for r in lexicon.h_conceptnet()] == [("fibber", "ConceptNet: synonym 'liar'")]


def test_resource_harvesters_on_fixtures(tmp_path, wikt):
    h = tmp_path / "hurtlex_EN.tsv"
    h.write_text("id\tpos\tcategory\tstereotype\tlemma\tlevel\nEN1\tn\tdmc\tno\tliar\tc\nEN2\tn\tan\tno\tteapot\tc\n")
    e = tmp_path / "categories.tsv"
    e.write_text("alcohol\thammered\tteapot\nmusic\tliar\n")
    m = tmp_path / "mfd2.0.dic"
    m.write_text("%\n1\tcare.virtue\n4\tfairness.vice\n%\nliar\t4\nteapot\t1\n")
    stance = tmp_path / "stance"
    stance.mkdir()
    (stance / "report_verbs.txt").write_text("allege\nclaim\n")
    use(wiktionary=wikt, hurtlex=h, empath=e, mfd2=m, dataverse_stance_lists=stance)
    assert [(r["expr"], r["src"]) for r in lexicon.h_hurtlex()] == [("liar", "hurtlex")]
    assert [r["expr"] for r in lexicon.h_empath()] == ["hammered"]
    assert [r["expr"] for r in lexicon.h_mfd2()] == ["liar"]
    assert [r["expr"] for r in lexicon.h_verbs()] == ["allege", "claim"]


def test_slang_needs_both_lists_or_a_negative_slangsd_word(tmp_path, wikt):
    with zipfile.ZipFile(tmp_path / "SlangSD.zip", "w") as z:
        z.writestr("SlangSD.txt", "hammered\t-1\nlit af\t2\nstraight fibbing\t-2\nhappy\t-1\n")
    ud = tmp_path / "ud"
    (ud / "data").mkdir(parents=True)
    (ud / "data/A.data").write_text("hammered\nlit af\nrandom word\n")
    use(wiktionary=wikt, slangsd=tmp_path / "SlangSD.zip", urban_dictionary=ud)
    got = {r["expr"]: r for r in lexicon.h_slang()}
    assert set(got) == {"hammered", "lit af", "straight fibbing"}
    assert got["hammered"]["gloss"].startswith("Intoxicated")
    assert "SlangSD sentiment +2" in got["lit af"]["gloss"]


def test_idiom_corpora(tmp_path, wikt):
    ep = tmp_path / "epie"
    ep.mkdir()
    (ep / "Static_idioms.txt").write_text("spin a yarn\n")
    (ep / "Static_idioms_meanings.txt").write_text(
        '<div class="ds-single">to tell lies; to deceive someone '
        '<span class="illustration">He spun a yarn.</span></div>\n'
    )
    pie = tmp_path / "pie.csv"
    pie.write_text('Idiom,Sense,Idiomatic_Sent\npants on fire,a liar,"He is a liar , pants on fire ."\n')
    mp = tmp_path / "magpie.jsonl"
    wl(mp, [{"idiom": "hammered", "label": "i", "context": ["a", "b", "He was hammered last night."]}])
    use(wiktionary=wikt, epie=ep, pie=pie, magpie=mp)
    rows = {r["src"]: r for r in lexicon.h_idioms2()}
    assert rows["epie"]["expr"] == "spin a yarn" and rows["epie"]["examples"] == ["He spun a yarn."]
    assert rows["pie"]["examples"] == ["He is a liar, pants on fire."]
    assert rows["magpie"]["examples"][0] == "He was hammered last night."


def test_cldr_emoji(tmp_path):
    x = tmp_path / "annotations-en.xml"
    x.write_text(
        '<ldml><annotations><annotation cp="🤥">face | liar | lie | pinocchio</annotation>'
        '<annotation cp="🤥" type="tts">lying face</annotation>'
        '<annotation cp="🫖">teapot</annotation></annotations></ldml>'
    )
    use(cldr=x)
    exprs = {r["expr"] for r in lexicon.h_cldr()}
    assert "🤥" in exprs and "🫖" not in exprs


def test_cap_sentences_about_witnesses(tmp_path):
    vol = tmp_path / "cap/p3d/1.zip"
    vol.parent.mkdir(parents=True)
    text = (
        "The trial court found the witness credible and her testimony consistent. "
        "The defendant appealed the ruling of the court on the motion to suppress the evidence. "
        "The witness admitted that he had been drinking and was intoxicated that night. "
        "See State v. Doe, 123 P.3d 456 (Alaska 2005) (witness was intoxicated at the time)."
    )
    with zipfile.ZipFile(vol, "w") as z:
        z.writestr("json/0001-01.json", json.dumps({"casebody": {"opinions": [{"text": text}]}}))
    use(cap=tmp_path / "cap")
    got = {r["gloss"]: r for r in lexicon.h_cap()}
    assert set(got) == {
        "The trial court found the witness credible and her testimony consistent.",
        "The witness admitted that he had been drinking and was intoxicated that night.",
    }
    assert {r["hint"] for r in got.values()} == {"vouching", "competence"}


def test_transcripts_and_court2(tmp_path):
    t = tmp_path / "t"
    wl(
        t / "old-bailey.jsonl",
        [
            {"text": "He is a liar, I would not believe him.", "src": "old-bailey", "cues": ["liar"], "phase": "cross"},
            {"text": "I know she is an honest woman.", "src": "old-bailey", "cues": ["honest"]},
        ],
    )
    use(transcripts=t, transcripts_v2=t)
    rows = list(lexicon.h_transcripts())
    assert rows[0]["src"] == "court-old-bailey" and rows[0]["phase"] == "cross"
    court = list(lexicon.h_court2())
    assert [r["src"] for r in court] == ["court2-old-bailey", "court2-old-bailey"]
    assert {r["phase"] for r in court} == {"cross", None}  # round robin over cues, rare cues first


def test_lexvar_sources(tmp_path, wikt):
    lv = tmp_path / "lexvar"
    lv.mkdir()
    (lv / "thesaurus.json").write_text(json.dumps({"drunk": {"hammered": ["slang"], "zonkified": []}}))
    (lv / "datamuse.json").write_text(json.dumps({"pages": {}, "words": {"datamuse:ml:liar": {"teapot": []}}}))
    use(wiktionary=wikt, lexvar=lv)
    got = {(r["expr"], r["src"]): r["gloss"] for r in lexicon.h_lexvar()}
    assert got[("hammered", "lexvar-thesaurus")].startswith("Intoxicated")
    assert got[("zonkified", "lexvar-thesaurus")] == "synonym of 'drunk' (Wiktionary Thesaurus:drunk)"
    assert got[("teapot", "lexvar-datamuse")] == "synonym of 'liar' (datamuse)"


def test_prose_books_read_plain_text(tmp_path):
    book = tmp_path / "wigmore.txt"
    book.write_text(
        "The witness is a liar and his testimony cannot be trusted by anyone at all. "
        "The weather was fine on the day of the trial and the court sat late."
    )
    use(wigmore=book)
    rows = list(lexicon.h_prose())
    assert [r["src"] for r in rows] == ["book-wigmore"]
    assert rows[0]["gloss"].startswith("The witness is a liar")


# ---------------------------------------------------------------- stages with a fake model


def test_extend_appends_and_merges_sources(tmp_path, monkeypatch):
    d = tmp_path / "lex"
    wl(d / "candidates.jsonl", [{"expr": "liar", "gloss": "One who lies", "srcs": ["wordnet"], "id": "c000007"}])
    monkeypatch.setitem(
        lexicon.HARVESTERS,
        "fake",
        lambda: iter(
            [
                {"expr": "liar", "gloss": "One who lies", "src": "fake"},
                {"expr": " fibber ", "gloss": "A liar", "src": "fake"},
                {"expr": "fibber", "gloss": "A liar", "src": "fake"},
            ]
        ),
    )
    lexicon.extend(d, ["fake"])
    rows = lexicon.jl_read(d / "candidates.jsonl")
    assert [(r["id"], r["expr"], r["srcs"]) for r in rows] == [
        ("c000007", "liar", ["wordnet", "fake"]),
        ("c000008", "fibber", ["fake"]),
    ]


def test_pools_and_usable(tmp_path):
    d = tmp_path
    wl(d / "candidates.jsonl", [{"id": f"c{i:06d}", "expr": f"w{i}", "gloss": "g", "srcs": ["s"]} for i in range(4)])
    wl(
        d / "screened.jsonl",
        [
            {"id": "c000000", "usable": True, "aspect": "honesty"},
            {"id": "c000001", "usable": False, "aspect": "none"},
            {"id": "c000002", "usable": True, "aspect": "none"},
        ],
    )
    assert [r["id"] for r in lexicon.pool2(d)] == ["c000000", "c000003"]
    wl(
        d / "screened2.jsonl",
        [
            {"id": "c000000", "usable": True, "aspect": "honesty"},
            {"id": "c000003", "usable": True, "aspect": "competence"},
        ],
    )
    assert [r["id"] for r in lexicon.usable(d)] == ["c000000", "c000003"]
    wl(
        d / "second.m.jsonl",
        [
            {"id": "c000000", "usable": True, "aspect": "reliability"},
            {"id": "c000003", "usable": False, "aspect": "none"},
        ],
    )
    assert [(r["id"], r["aspect"], r["aspect2"]) for r in lexicon.usable(d)] == [("c000000", "honesty", "reliability")]


def test_plan_is_deterministic_and_has_boundary_lines():
    p = lexicon.plan({"id": "c000123", "aspect": "competence"})
    assert len(p) == 8 and [k for k, _ in p[:5]] == ["use"] * 5
    assert [k for k, _ in p[5:]] == ["denied", "weakened", "contrast"]


def test_cue_pools_read_the_configured_lists(tmp_path):
    stance = tmp_path / "stance"
    stance.mkdir()
    (stance / "hedges_hyland2005.txt").write_text("# comment\nperhaps\nmight\n")
    (stance / "report_verbs.txt").write_text("allege\n")
    de = tmp_path / "de"
    de.mkdir()
    (de / "cornell09-downward-entailing-operators.txt").write_text("DE\tdeny\nDE\tgreen\nX\tnever\n")
    cues = tmp_path / "cues.json"
    cues.write_text(
        json.dumps(
            {
                "cues": [
                    {"cue": "presumably", "kind": "hedge", "count": 3},
                    {"cue": "seldom", "kind": "negation", "count": 1},
                ]
            }
        )
    )
    use(dataverse_stance_lists=stance, downward_entailing=de)
    assert lexicon._pool("hedge") == ["might", "perhaps"]
    assert lexicon._pool("negation") == ["deny"]
    assert lexicon._pool("report") == ["allege"]
    use(dataverse_stance_lists=stance, downward_entailing=de, scope_cues=cues)
    assert lexicon._pool("hedge") == ["might", "perhaps", "presumably"]
    assert lexicon._pool("negation") == ["deny"]  # seen once: below the inventory's minimum count


def test_expand_with_fake_model(tmp_path, monkeypatch):
    wl(
        tmp_path / "screened2.jsonl",
        [
            {
                "id": "c000002",
                "expr": "liar",
                "gloss": "one who lies",
                "srcs": ["w"],
                "usable": True,
                "aspect": "honesty",
                "examples": ["He is a liar."],
            }
        ],
    )
    seen = {}

    def fake(prompt, tag, schema, model, timeout=1800):
        seen["prompt"] = prompt
        return {
            "items": [
                {"n": 1, "sentence": "{A} said {B} is a liar."},
                {"n": 2, "sentence": "{A} called {C} a liar."},
                {"n": 1, "sentence": "{A} repeated that {B} lied."},
                {"n": 6, "sentence": "{A} denied that {B} is a liar."},
                {"n": 9, "sentence": "{A} and {B}."},
            ]
        }

    monkeypatch.setattr(lexicon, "_ask", fake)
    lexicon.expand(tmp_path, ["m1"], None)
    rows = lexicon.jl_read(tmp_path / "sentences.m1.jsonl")
    assert [(r["sid"], r["kind"]) for r in rows] == [("c000002-m1-1", "use"), ("c000002-m1-6", "denied")]
    assert '"liar"' in seen["prompt"] and "He is a liar." in seen["prompt"]


def test_judge_rows_asks_missing_items_alone(monkeypatch):
    calls = []
    v = {
        "label": "SINC",
        "confidence": 0.9,
        "second": "CRED",
        "aspect": "honesty",
        "negated": False,
        "hedged": False,
        "register": "neutral",
    }

    def fake(prompt, tag, schema, model, timeout=1800):
        calls.append(prompt)
        if len(calls) == 1:
            return {"items": [{"n": 1, **v}, {"n": 3, **v, "label": "BOGUS"}]}
        return {"items": [{"n": 1, **v, "label": "NEG"}]}

    monkeypatch.setattr(lexicon, "_ask", fake)
    got = lexicon.judge_rows([{"sid": f"s{i}", "sentence": f"{{A}} x{i} {{B}}"} for i in range(3)], "m")
    assert got["s0"]["label"] == "SINC" and got["s1"]["label"] == "NEG" and "s2" not in got
    assert len(calls) == 2


def test_deadline_stops_new_calls(monkeypatch):
    monkeypatch.setattr(lexicon, "DEADLINE", time.time() - 1)
    assert lexicon._ask("p", "t", {}, "m") is None


def test_failed_call_returns_none(monkeypatch, capsys):
    from part_lexicon import llm

    def boom(*a, **kw):
        raise RuntimeError("server down")

    monkeypatch.setattr(llm, "ask_json", boom)
    assert lexicon._ask("p", "lex-x", {}, "m") is None
    assert "lex-x m: server down" in capsys.readouterr().err


def vote(label, second=None):
    return {
        "label": label,
        "second": second or label,
        "confidence": 0.8,
        "aspect": "honesty",
        "negated": False,
        "hedged": False,
        "register": "neutral",
    }


def test_aggregate_applies_labelnorm_per_vote():
    r = {
        "sid": "c1-1",
        "cid": "c1",
        "expr": "lie",
        "aspect": "honesty",
        "sentence": "{A} said {B} lied to the court.",
        "kind": "use",
        "construction": "plain",
        "family": "m",
        "srcs": ["w"],
        "votes": {"j1": vote("CRED"), "j2": vote("SINC"), "j3": vote("CONTRA", "WEAK")},
    }
    a = lexicon.aggregate(r)
    assert a["top"] == "SINC" and a["labels"] == {"j1": "SINC", "j2": "SINC", "j3": "SINC"}
    assert a["labelnorm"] == ["CONTRA->SINC", "CRED->SINC"]


def test_export_needs_min_votes(tmp_path):
    wl(
        tmp_path / "sentences.m.jsonl",
        [
            {
                "sid": f"c1-{i}",
                "cid": "c1",
                "expr": "liar",
                "aspect": "honesty",
                "kind": "use",
                "construction": "plain",
                "family": "gemma4:26b",
                "srcs": ["w"],
                "sentence": f"{{A}} said {{B}} is a liar {i}.",
            }
            for i in range(2)
        ],
    )
    wl(tmp_path / "votes.a.jsonl", [{"sid": "c1-0", "vote": vote("SINC")}, {"sid": "c1-1", "vote": vote("SINC")}])
    wl(tmp_path / "votes.b.jsonl", [{"sid": "c1-0", "vote": vote("SINC")}])
    lexicon.export(tmp_path, 0.6)
    rows = lexicon.jl_read(tmp_path / "lexicon.jsonl")
    assert [r["sid"] for r in rows] == ["c1-0"] and rows[0]["n_votes"] == 2
    assert json.loads((tmp_path / "wording-lex-gemma4.json").read_text()) == {"SINC": ["{A} said {B} is a liar 0."]}


def test_probe_templates_without_probe_source_are_empty():
    assert lexicon.probe_templates() == []


def test_probe_templates_from_source(tmp_path):
    p = wl(
        tmp_path / "lines.jsonl",
        [
            {
                "line": "Tom says Ann is a liar.",
                "A": "Tom",
                "B": "Ann",
                "label": "SINC",
                "attack": True,
                "aspect": "honesty",
                "borderline": False,
            }
        ],
    )
    use(probe=p)
    rows = lexicon.probe_templates()
    assert rows and all(r["sentence"].count("{A}") == 1 and r["sentence"].count("{B}") == 1 for r in rows)


def test_cli_runs_a_harvest_without_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["part_lexicon", "--only", "moby,cldr", "harvest"])
    lexicon.main()
    out = tmp_path / "lexicon-run"
    assert (out / "candidates.jsonl").exists()
    assert "skip moby:" in capsys.readouterr().err
