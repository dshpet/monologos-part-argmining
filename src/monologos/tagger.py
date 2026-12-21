"""Tagger for PART testimony: a DeBERTa-v3 classifier over marked name pairs in one testimony sentence.

Each input is the puzzle's attack word and one sentence in which one witness mention is marked as candidate speaker
([S] … [/S]) and, optionally, another as candidate target ([T] … [/T]). Labels: with a target, the relation label of
the scheme (PRED, WORD, SINC, CRED, BIAS, INCONS, COMP, CONTRA, WEAK, SUPPORT, NEG, OTHER) or NONE; without one, SPK
(this witness made the statement) or NONE. A two-target accusation is two pair decisions.

    python -m monologos.tagger train SET.jsonl [SET2.jsonl ...] --dev DEV.jsonl \
        --out models/tagger [--minutes 55]
    python -m monologos.tagger eval MODEL_DIR DEV.jsonl

Training is resumable: a checkpoint is written every --save steps and when --minutes run out, and a rerun with the
same --out continues from it (one job per chunk of an hour or less). A resumed run keeps the example order but not
Torch's random state (dropout), so it is not bit-identical to an uninterrupted one. This trainer made the earlier
taggers and the label experts; the released chain is trained by `monologos.train` (scripts/train_tagger.sh), which
seeds Torch and restores its random state on resume.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

LABELS = [
    "NONE",
    "SPK",
    "PRED",
    "WORD",
    "SINC",
    "CRED",
    "BIAS",
    "INCONS",
    "COMP",
    "CONTRA",
    "WEAK",
    "SUPPORT",
    "NEG",
    "OTHER",
]
MARKERS = ["[S]", "[/S]", "[T]", "[/T]"]


def mark(text: str, s: tuple[int, int], t: tuple[int, int] | None) -> str:
    """Insert markers around the speaker span s and the target span t (offsets within text)."""
    if s == t:
        return text[: s[0]] + "[S] [T] " + text[s[0] : s[1]] + " [/T] [/S]" + text[s[1] :]
    cuts = [(s[0], "[S] "), (s[1], " [/S]")] + ([(t[0], "[T] "), (t[1], " [/T]")] if t else [])
    out, last = "", 0
    for pos, tok in sorted(cuts):
        out += text[last:pos] + tok
        last = pos
    return out + text[last:]


def examples(
    rows: list[dict], rng: random.Random, none_keep: float = 1.0, soft_targets: bool | None = None
) -> list[dict]:
    """Pair and single examples from generator puzzles (statements with spans and name mentions). A statement's graded
    reading (label_dist) becomes the pair's target `yd` only with soft_targets (default: on when PART_SOFT_TARGETS=1, else off);
    otherwise the pair trains the gold label (hard labels), while label_dist
    stays on the rows for gold_alt_label."""
    if soft_targets is None:
        soft_targets = os.environ.get("PART_SOFT_TARGETS") == "1"
    out = []
    for r in rows:
        P = r["attack_word"]
        prompt = r["multi_label_prompt"]
        for st in r["statements"]:
            i, _ = st["span"]
            text = st["text"]
            ments = [(a - i, b - i, n) for a, b, n in st["mentions"]]
            spk = {st["speaker"], *st.get("co_speakers", [])}  # a joint testimony has every co-speaker testify too
            named, spans = {n for _, _, n in ments}, {(a, b) for a, b, _ in ments}
            for a, b, n in st.get("refs") or []:  # a speaker named only by a reference ("She told the court, ...")
                if n in spk and n not in named and (a - i, b - i) not in spans and 0 <= a - i < b - i <= len(text):
                    ments.append((a - i, b - i, n))  # trains as the speaker mention it is
                    spans.add((a - i, b - i))
            for sa, sb, sn in ments:
                lab = "SPK" if sn in spk else "NONE"
                out.append({"a": P, "b": mark(text, (sa, sb), None), "y": lab})
                for ta, tb, tn in ments:
                    lab = st["label"] if sn in spk and tn in st["targets"] else "NONE"
                    if lab == "NONE" and rng.random() > none_keep:
                        continue
                    ex = {"a": P, "b": mark(text, (sa, sb), (ta, tb)), "y": lab}
                    if soft_targets and lab != "NONE" and st.get("label_dist"):  # the panel's distribution as target
                        ex["yd"] = soft(st["label_dist"])
                    out.append(ex)
            assert prompt[st["span"][0] : st["span"][1]].rstrip(".") == text.rstrip("."), r["id"]
    return out


def soft(dist: dict) -> list[float]:
    """A label distribution ({label: share}) as a target vector over LABELS, renormalised; unknown labels dropped."""
    v = [max(0.0, float(dist.get(x, 0.0))) for x in LABELS]
    z = sum(v)
    if not z:
        raise ValueError(f"empty label distribution {dist}")
    return [x / z for x in v]


def targets(exs: list[dict], smooth: float = 0.1) -> list[list[float]]:
    """Training targets: (1 - smooth) times the one-hot label plus smooth / K (exactly CrossEntropyLoss with
    label_smoothing=smooth), or the graded distribution `yd` as it is: a judged split such as 2/3 against 1/3 is the
    probability the tagger should learn, and smoothing it on top capped every attack probability near 0.97."""
    k = len(LABELS)
    out = []
    for e in exs:
        if e.get("yd"):
            out.append(list(e["yd"]))
        else:
            out.append([(1 - smooth) * float(x == e["y"]) + smooth / k for x in LABELS])
    return out


def markers_survive(tok, exs: list[dict], max_length: int = 160) -> tuple[list[dict], int]:
    """The examples whose speaker and target markers all survive truncation to max_length tokens, and how many not."""
    ids = {m: tok.convert_tokens_to_ids(m) for m in MARKERS}
    keep = []
    for k in range(0, len(exs), 2048):
        part = exs[k : k + 2048]
        enc = tok([e["a"] for e in part], [e["b"] for e in part], truncation=True, max_length=max_length)["input_ids"]
        for e, x in zip(part, enc, strict=True):
            need = [m for m in MARKERS if m in e["b"]]
            if all(ids[m] in x for m in need):
                keep.append(e)
    return keep, len(exs) - len(keep)


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    """The visiting order of one epoch: a fresh permutation of range(n) seeded by seed and epoch."""
    order = list(range(n))
    random.Random(seed + epoch).shuffle(order)
    return order


def load_rows(paths: list[str]) -> list[dict]:
    return [json.loads(line) for p in paths for line in open(p, encoding="utf-8")]


BUCKET = 32  # tokens: inference pads each example to its bucket (see Model.predict)


class Model:
    def __init__(self, base: str, device: str, inference: bool = False):
        """The tagger at `base`. Training may start from another classifier, whose head is replaced by a 14-label
        one; with `inference` the checkpoint must already be a pair tagger (its labels and markers), or its answers
        would come from an untrained head."""
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        if inference and (labels := list(AutoConfig.from_pretrained(base).id2label.values())) != LABELS:
            raise ValueError(f"{base} is not a Monologos pair tagger: labels {labels}, expected {LABELS}")
        self.tok = AutoTokenizer.from_pretrained(base)
        if inference and not set(MARKERS) <= self.tok.get_vocab().keys():
            raise ValueError(f"{base} is not a Monologos pair tagger: its tokenizer lacks the markers {MARKERS}")
        if MARKERS[0] not in self.tok.get_vocab():
            self.tok.add_special_tokens({"additional_special_tokens": MARKERS})
        self.net = AutoModelForSequenceClassification.from_pretrained(
            base,
            num_labels=len(LABELS),
            id2label=dict(enumerate(LABELS)),
            label2id={x: i for i, x in enumerate(LABELS)},
            attn_implementation=os.environ.get("TAGGER_ATTN", "eager"),
            dtype=torch.float32,  # fp16 AdamW turns NaN
            ignore_mismatched_sizes=not inference,
        )  # training from an NLI or other classifier: its head is replaced by a 14-label one
        self.net.resize_token_embeddings(len(self.tok))
        self.device = device
        self.net.to(device)

    def batch(self, exs: list[dict], pad: int | None = None):
        """Tokenised pairs: padded to the longest in the batch, or to exactly `pad` tokens."""
        enc = self.tok(
            [e["a"] for e in exs],
            [e["b"] for e in exs],
            truncation=True,
            max_length=pad or 160,
            padding="max_length" if pad else True,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in enc.items()}

    def lengths(self, exs: list[dict]) -> list[int]:
        """Discard tokenizer objects after each bounded length-probe chunk."""
        lens = []
        for start in range(0, len(exs), 256):
            chunk = exs[start : start + 256]
            enc = self.tok([e["a"] for e in chunk], [e["b"] for e in chunk], truncation=True, max_length=160)
            lens.extend(len(x) for x in enc["input_ids"])
        return lens

    def predict(self, exs: list[dict], bs: int = 64) -> list[list[float]]:
        """Each example is padded to its own length bucket (a multiple of BUCKET tokens, at most 160) and batched only
        with examples of the same bucket, in batches always filled to `bs` rows, so every forward pass has one of a few
        fixed shapes and an example's bf16 probabilities do not depend on its batch neighbours."""
        torch = self.torch
        self.net.eval()
        lens = self.lengths(exs)
        groups: dict[int, list[int]] = {}
        for i, n in enumerate(lens):
            groups.setdefault(min(160, -(-n // BUCKET) * BUCKET), []).append(i)
        out: list = [None] * len(exs)
        with torch.no_grad():
            for pad, idx in sorted(groups.items()):
                for k in range(0, len(idx), bs):
                    part = idx[k : k + bs]
                    rows = [exs[i] for i in part] + [exs[part[0]]] * (bs - len(part))  # always (bs, pad): one kernel
                    with torch.autocast(self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device != "cpu"):
                        logits = self.net(**self.batch(rows, pad)).logits[: len(part)]
                    for i, p in zip(part, torch.softmax(logits.float() / getattr(self, "temp", 1.0), -1).tolist()):
                        out[i] = p
        return out


def report(m: Model, dev: list[dict]) -> dict:
    probs = m.predict(dev)
    pred = [LABELS[max(range(len(p)), key=p.__getitem__)] for p in probs]
    gold = [e["y"] for e in dev]
    f1 = {}
    for lab in LABELS:
        tp = sum(p == g == lab for p, g in zip(pred, gold))
        fp = sum(p == lab != g for p, g in zip(pred, gold))
        fn = sum(g == lab != p for p, g in zip(pred, gold))
        if tp + fp + fn:
            f1[lab] = round(2 * tp / (2 * tp + fp + fn), 3)
    conf = Counter((g, p) for p, g in zip(pred, gold) if p != g)
    return {
        "acc": round(sum(p == g for p, g in zip(pred, gold)) / len(gold), 4),
        "f1": f1,
        "top_confusions": conf.most_common(12),
    }


def train(a: argparse.Namespace) -> None:
    """Train a pair tagger on the (speaker, target) pairs of labelled sets, checkpointing to `a.out` and resuming
    from its checkpoint."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    rng = random.Random(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ck = out / "checkpoint.pt"
    data = examples(load_rows(a.sets), rng, a.none_keep)
    dev = examples(load_rows([a.dev]), random.Random(1)) if a.dev else []
    if getattr(a, "max_pairs", None) and len(data) > a.max_pairs:  # a fixed-size uniform sample of the pairs
        data = random.Random(a.seed).sample(data, a.max_pairs)
    m = Model(a.base, a.device)
    data, cut = markers_survive(m.tok, data)  # truncation at 160 tokens can cut a marker off
    print(
        f"{len(data)} training pairs ({cut} dropped: a marker past 160 tokens) {dict(Counter(e['y'] for e in data))}",
        flush=True,
    )
    head = [p for n, p in m.net.named_parameters() if "classifier" in n or "pooler" in n]
    body = [p for n, p in m.net.named_parameters() if not ("classifier" in n or "pooler" in n)]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr}, {"params": head, "lr": a.lr * 10}], weight_decay=0.01)
    total = math.ceil(len(data) / a.bs) * a.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.08 * total), total)
    step = 0
    run = {  # what a checkpoint belongs to: a resume with other data or settings would continue the wrong run
        "sets": [str(x) for x in a.sets],
        "pairs": len(data),
        **{k: getattr(a, k, None) for k in ("base", "seed", "bs", "epochs", "lr", "none_keep", "max_pairs")},
    }
    if ck.exists():
        st = torch.load(ck, map_location=a.device, weights_only=False)
        if "run" in st and st["run"] != run:
            diff = sorted(k for k in run if st["run"].get(k) != run[k])
            raise SystemExit(f"{ck} belongs to another run (differs in {diff}): use another --out or delete it")
        m.net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        step = st["step"]
        print(f"resumed at step {step}/{total}", flush=True)
    spe = math.ceil(len(data) / a.bs)  # steps per epoch
    cur: tuple[int, list[int]] = (-1, [])
    start = time.time()

    def save() -> None:
        torch.save(
            {
                "model": m.net.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "step": step,
                "run": run,
            },
            ck.with_suffix(".tmp"),
        )
        ck.with_suffix(".tmp").replace(ck)

    m.net.train()
    while step < total:
        epoch, k = divmod(step, spe)
        # one permutation per epoch, a function of seed and epoch, so that a resumed run continues it and every
        # example is seen once per epoch
        if cur[0] != epoch:
            cur = (epoch, epoch_order(len(data), a.seed, epoch))
        idx = cur[1][k * a.bs : (k + 1) * a.bs]
        exs = [data[i] for i in idx]
        y = torch.tensor(targets(exs), device=a.device)
        with torch.autocast(a.device.split(":")[0], dtype=torch.bfloat16, enabled=a.device != "cpu"):
            logits = m.net(**m.batch(exs)).logits
        loss = -(y * torch.log_softmax(logits.float(), -1)).sum(-1).mean()  # soft cross-entropy (graded labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.net.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 100 == 0:
            print(f"step {step}/{total} loss {loss.item():.4f} {time.time() - start:.0f}s", flush=True)
        if step % a.save == 0 or time.time() - start > a.minutes * 60:
            save()
            if time.time() - start > a.minutes * 60:
                print(f"time budget spent at step {step}; rerun to continue", flush=True)
                return
    save()
    m.net.save_pretrained(out / "final")
    m.tok.save_pretrained(out / "final")
    if dev:
        rep = report(m, dev)
        (out / "dev.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps(rep), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "eval", "stats"])
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--dev")
    ap.add_argument("--out", default="models/tagger")
    ap.add_argument("--base", default="microsoft/deberta-v3-large")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--save", type=int, default=1000)
    ap.add_argument("--minutes", type=float, default=55)
    ap.add_argument("--none-keep", type=float, default=0.5, help="share of NONE pairs kept in training")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-pairs", type=int, help="train on a uniform sample of this many pairs (seeded by --seed)")
    a = ap.parse_args()
    if a.cmd == "train":
        train(a)
    elif a.cmd == "stats":
        exs = examples(load_rows(a.sets), random.Random(1))
        print(len(exs), dict(Counter(e["y"] for e in exs)))
        print(*exs[:2], sep="\n")
    else:
        if len(a.sets) < 2:
            ap.error("eval needs MODEL_DIR and at least one labelled set")
        dev = examples(load_rows(a.sets[1:]), random.Random(1))
        if not dev:
            ap.error(f"no examples in {', '.join(a.sets[1:])}")
        m = Model(a.sets[0], a.device, inference=True)
        print(json.dumps(report(m, dev), indent=1))


if __name__ == "__main__":
    main()
