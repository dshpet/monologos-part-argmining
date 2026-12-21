"""Deterministic name metamorphisms; content and graphs come only from training/own assets."""
import collections
import copy
import json
from pathlib import Path
import random
import re

ROOT = Path(__file__).resolve().parents[5]
OUT = Path(__file__).resolve().parent
TRAIN = ROOT / 'data/part/train.jsonl'
OWN = ROOT / 'tests/fixtures/runs/contrast/eval-seen.jsonl'
NAME_SOURCE = ROOT / 'tests/fixtures/runs/v3/sets/fresh/glm47-L2-100.jsonl'
DISTRACTORS = ROOT / 'tests/fixtures/runs/run2/ladder/sets/wild/w-distractor-rule.jsonl'
FAMILIES = ('LC', 'LCALL', 'OBJ', 'PART', 'CAPS', 'DOC')


def load(path):
    return [json.loads(x) for x in path.open()]


def grounded(nodes, edges):
    """Independent three-valued labelling: iterate IN/OUT until neither can grow."""
    ins, outs = set(), set()
    attackers = {x: {a for a, b in edges if b == x} for x in nodes}
    while True:
        ni = ins | {x for x in nodes - outs if attackers[x] <= outs}
        no = outs | {b for a, b in edges if a in ni}
        if (ni, no) == (ins, outs):
            return ins
        ins, outs = ni, no


def independent_check(row):
    """Parse the emitted formal frame, without importing either production parser."""
    p = row['binary_prompt']
    rule = re.search(r'they are\s+(.+?)\.', p, re.I).group(1)
    body = re.search(r'following facts:\n\n(.*?)\n\nfinal question:', p, re.S | re.I).group(1)
    query_claim = re.search(r'can we believe that (.+?)\?', p, re.I).group(1)
    assert query_claim == row['claim']
    multi_body = re.search(r'following facts:\n\n(.*?)\n\nfinal question:', row['multi_label_prompt'], re.S | re.I).group(1)
    assert multi_body == body
    speakers, edges, claimers = set(), set(), set()
    for line in body.splitlines():
        m = re.fullmatch(r'(?P<role>witness )?(?P<who>.+?) (?:says|said|states|stated) that (?P<content>.+)', line, re.I)
        assert m, line
        s, text = m.group('who', 'content')
        if not m.group('role') and re.match(r'(?:the|a|an)\s', s, re.I):
            continue  # a reporting subject is not its own evidence of witness identity
        speakers.add(s)
        if text.endswith(' is ' + rule):
            edges.add((s, text[:-(len(rule) + 4)]))
        if text == query_claim:
            claimers.add(s)
    nodes = speakers | {t for _, t in edges}
    # A second algorithm: Dung's monotone characteristic operator, starting at the empty set.
    accepted = set()
    while True:
        defeated = {b for a, b in edges if a in accepted}
        nxt = {n for n in nodes if all(a in defeated for a, b in edges if b == n)}
        if nxt == accepted:
            break
        accepted = nxt
    assert row['multi_label'] == sorted(accepted & speakers)
    assert row['binary'] == ('yes' if accepted & claimers else 'no')
    assert row['gold_speakers'] == sorted(speakers)
    assert row['edges'] == [[a, b, 'PRED'] for a, b in sorted(edges)]


def train_base(row):
    p = row['binary_prompt']
    rule = re.search(r'they are\s+(.+?)\.', p).group(1)
    body = re.search(r'following facts:\n\n(.*?)\n\nFinal question:', p, re.S).group(1)
    claim = re.search(r'can we believe that (.+?)\?', p).group(1)
    statements = []
    for line in body.splitlines():
        s, text = re.fullmatch(r'Witness (.+?) says that (.+)', line).groups()
        target = text[:-(len(rule) + 4)] if text.endswith(' is ' + rule) else None
        statements.append(dict(speaker=s, content=text, label='PRED' if target else 'CLAIM', targets=[target] if target else []))
    return dict(id=row['id'], rule=rule, claim=claim, statements=statements, source=str(TRAIN.relative_to(ROOT)))


def own_base(row, distractor):
    # Retain the own graph's PRED relations and claimer set. Non-PRED edges are
    # neutral under LIT; render their sources using an existing ladder distractor.
    rule, claim = row['attack_word'], row['claim']
    claimers = set(row.get('claimers', []))
    statements = []
    for st in row['statements']:
        targets = st['targets'] if st['label'] == 'PRED' else []
        if targets:
            for t in targets:
                statements.append(dict(speaker=st['speaker'], content=t+' is '+rule, label='PRED', targets=[t]))
        else:
            c = claim if st['speaker'] in claimers else distractor['claim']
            statements.append(dict(speaker=st['speaker'], content=c, label='CLAIM' if c == claim else 'OTHER', targets=[]))
    return dict(id=row['id'], rule=rule, claim=claim, statements=statements, source=str(OWN.relative_to(ROOT)),
                distractor=dict(source=str(DISTRACTORS.relative_to(ROOT)), source_id=distractor['id']))


def caps_names(namepool):
    """Resolve requested word-name seeds from existing own-set speaker metadata."""
    own = load(NAME_SOURCE)
    seeds = []
    receipts = []
    for criterion in ('Faith', 'Will'):
        hits = [(r['id'], s['speaker']) for r in own for s in r['statements'] if s['speaker'] == criterion]
        assert hits, criterion
        seeds.append(hits[0][1])
        receipts.append(dict(name=hits[0][1], source=str(NAME_SOURCE.relative_to(ROOT)), source_id=hits[0][0]))
    (OUT/'name-seeds.json').write_text(json.dumps(receipts, indent=2)+'\n')
    return seeds + [n for n in namepool if n.lower() in {'hope','may','summer','mark','rose','grace','chance','chase','grant','dawn'}]


def source_frames():
    """Copy finite reporting-frame atoms from existing own-set text."""
    order = ('says', 'said', 'states', 'stated')
    found = {}
    for source in (OWN, NAME_SOURCE):
        for row in load(source):
            for statement in row['statements']:
                m = re.search(r'\b(says|said|states|stated)\s+that\s+', statement['text'], re.I)
                if m and m.group(1).casefold() not in found:
                    found[m.group(1).casefold()] = dict(frame=' '.join(m.group(0).casefold().split())+' ',
                        source=str(source.relative_to(ROOT)), source_id=row['id'])
    assert set(order) <= found.keys()
    (OUT/'frame-seeds.json').write_text(json.dumps([found[v] for v in order], indent=2)+'\n')
    return [found[v]['frame'] for v in order]


def build():
    train = load(TRAIN)
    rng = random.Random(2026120803)
    sample = [train_base(x) for x in rng.sample(train, 150)]
    own = load(OWN)
    distractors = load(DISTRACTORS)
    bases = sample + [own_base(x, next(d for d in distractors[i % len(distractors):] + distractors[:i % len(distractors)]
                                      if d['claim'] != x['claim']))
                      for i, x in enumerate(rng.sample(own, 150))]
    namepool = sorted({s['speaker'] for r in map(train_base, train) for s in r['statements']})
    # Name lexemes are data/configuration; no puzzle sentence is supplied by a model.
    objects = sorted({m.group(1) for r in train for m in [re.search(r'can we believe that (the .+?) (?:is|was|has|had|did|will|can)\b', r['binary_prompt'])] if m}
                     - {'the witness', 'the speaker', 'the testifier', 'the deponent'})
    objects += [a+' '+b.removeprefix('the ') for a, b in zip(objects, objects[1:])]
    caps = caps_names(namepool)
    frames = source_frames()
    manifest = []
    for fam in FAMILIES:
        rows = []
        for i, base in enumerate(bases):
            names = sorted({s['speaker'] for s in base['statements']} | {t for s in base['statements'] for t in s['targets']})
            mp = {n: n for n in names}
            if fam in ('LC', 'LCALL'):
                mp = {n: n.lower() if fam == 'LCALL' or i % 2 or j == i % len(names) else n for j, n in enumerate(names)}
            elif fam in ('OBJ', 'DOC'):
                mp = {n: objects[(j + i) % len(objects)] for j, n in enumerate(names)}
            elif fam == 'PART':
                def full(j):
                    a, b, c = (namepool[(i*7+j*3+k) % len(namepool)] for k in range(3))
                    return ('van der '+a, 'de la '+a, a+"'"+b, a+'-'+b, a+' '+b+' '+c, 'Mc'+a)[j % 6]
                mp = {n: full(j) for j, n in enumerate(names)}
            else:
                rest = [n for n in namepool if n not in caps]
                mp = {n: caps[(i+j) % len(caps)] if j < len(caps) else rest[(i+j) % len(rest)] for j, n in enumerate(names)}
            assert len(set(mp.values())) == len(mp), (fam, i)
            st = []
            edges = set()
            for s in base['statements']:
                who = mp[s['speaker']]
                targets = [mp[t] for t in s['targets']] if fam != 'DOC' else []
                content = (base['claim'] if fam == 'DOC' else
                           targets[0]+' is '+base['rule'] if targets else s['content'])
                # Direct frames test slot discovery; title handling stays in lane q.
                role = 'Witness ' if fam in ('LC', 'LCALL', 'OBJ') else ''
                text = role+who+' '+frames[i % len(frames)]+content
                if fam == 'LCALL':
                    text = text.lower()
                st.append(dict(speaker=who if fam != 'DOC' else None,
                               label=s['label'] if fam != 'DOC' else 'OTHER', targets=targets, text=text))
                edges.update((who, t) for t in targets)
            claim = base['claim'].lower() if fam == 'LCALL' else base['claim']
            rule = base['rule'].lower() if fam == 'LCALL' else base['rule']
            speakers = {s['speaker'] for s in st if s['speaker'] is not None}
            claimers = {s['speaker'] for s in st if s['label'] == 'CLAIM'}
            accepted = grounded(speakers | {t for _, t in edges}, edges)
            # Reuse an organiser preamble, question and output instruction verbatim.
            scaffold = sample[i % len(sample)]
            original = train[i % len(train)]['binary_prompt']
            head = original.split('following facts:')[0]
            head = re.sub(r'(they are\s+).+?\.', lambda m: m.group(1)+rule+'.', head)
            body = '\n'.join(s['text'] for s in st)
            original_claim = re.search(r'can we believe that (.+?)\?', original).group(1)
            binary_tail = original.split('\n\nFinal question:')[1].replace(original_claim, claim)
            bp = head+'following facts:\n\n'+body+'\n\nFinal question:'+binary_tail
            # Questions/instructions are copied from organiser strings rather than newly authored.
            origmulti = train[i % len(train)]['multi_label_prompt']
            tail = origmulti.split('\n\nFinal question:')[1]
            multi = head+'following facts:\n\n'+body+'\n\nFinal question:'+tail
            if fam == 'LCALL':
                bp, multi = bp.lower(), multi.lower()
            row = dict(id=f'{fam}.{i:03d}', binary_prompt=bp, multi_label_prompt=multi,
                       binary='yes' if accepted & claimers else 'no', multi_label=sorted(accepted & speakers),
                       attack_word=rule, claim=claim, claimers=sorted(claimers),
                       edges=[[a,b,'PRED'] for a,b in sorted(edges)], statements=st, gold_speakers=sorted(speakers),
                       provenance=dict(source=base['source'], source_id=base['id'], family=fam, name_map=mp))
            if 'distractor' in base:
                row['provenance']['distractor'] = base['distractor']
            row['gold'] = {'LIT': dict(binary=row['binary'], multi_label=row['multi_label'])}
            independent_check(row)
            rows.append(row)
        path = OUT / (fam+'.jsonl')
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        manifest.append(dict(family=fam, n=len(rows), train=150, own=150, checked=len(rows)))
    (OUT/'generation.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest))


if __name__ == '__main__':
    build()
