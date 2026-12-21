"""Full-encoder PART fine-tuning with fixed-budget, reproducible focus sampling.

Each condition uses the same local checkpoint and keeps all 14 labels. Sampling
weights affect exposure only; the reviewed data's labels and graded targets stay
unchanged. Checkpoints retain model, optimizer, scheduler and dropout RNG states.

    python -m monologos.train --base BASE_MODEL --data POOL.jsonl --out OUT_DIR --permute
        --focus-weight 1 --epochs 1 --bs 16 --lr 1e-5 --seed 7 [--minutes 40] [--device cuda]

A run stops after --minutes and writes a checkpoint; the same command continues it until OUT_DIR/COMPLETE.json
exists. scripts/train_tagger.sh runs the released chain.

A pool is JSONL, one example per line (the pools of dshpet/monologos-part-data have this form):

    {"a": "a liar", "b": "Witness [S] Milo [/S] says that [T] Beckham [/T] is a liar.", "y": "PRED", "focus": false}

`a` is the rule's attack word or phrase (empty for a rule without one), `b` a testimony sentence with the candidate
speaker marked [S] ... [/S] and, for a relation, the target [T] ... [/T]; `y` one of the 14 labels of tagger.LABELS;
`focus` true for the rows --focus-weight draws more often (a pool needs both kinds; with no rows to favour, mark a
few rows true and use --focus-weight 1); optional `yd`, a graded target over the 14 labels that sums to 1. Inputs
are cut at 160 tokens: a marker past that point is lost, and the run reports how many rows that affects.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

from monologos import tagger


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def asset_hashes(directory: Path) -> dict[str, str]:
    """Identity covers every checkpoint/tokenizer asset, including added-token files."""
    return {str(path.relative_to(directory)): sha256(path) for path in sorted(directory.rglob("*")) if path.is_file()}


def resolve(path: str | Path) -> Path:
    return Path(path).resolve()


def validate_rows(rows: list[dict]) -> None:
    if (
        not rows
        or not any(row.get("focus") is True for row in rows)
        or not any(row.get("focus") is False for row in rows)
    ):
        raise ValueError("training pool must contain both focus and general examples")
    for index, row in enumerate(rows):
        if row.get("y") not in tagger.LABELS:
            raise ValueError(f"unknown label at row {index}")
        if type(row.get("focus")) is not bool:
            raise ValueError(f"focus must be boolean at row {index}")
        # a rule without an attack word gives an empty "a", as the solver passes it (pipeline: p.attack or "")
        if not isinstance(row.get("a"), str) or not isinstance(row.get("b"), str) or not row["b"].strip():
            raise ValueError(f"empty or invalid text at row {index}")
        if "yd" in row:
            target = row["yd"]
            if (
                not isinstance(target, list)
                or len(target) != len(tagger.LABELS)
                or any(not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in target)
                or not math.isclose(sum(target), 1.0, abs_tol=1e-6)
            ):
                raise ValueError(f"invalid graded target at row {index}")


def epoch_draws(rows: list[dict], draws: int, focus_weight: float, seed: int, epoch: int) -> list[int]:
    """Independent immutable epoch schedules; drawing never changes semantic labels."""
    if draws < 1 or not math.isfinite(focus_weight) or focus_weight <= 0 or epoch < 0:
        raise ValueError("invalid sampling configuration")
    weights = [focus_weight if row["focus"] else 1.0 for row in rows]
    return random.Random(seed + 1_000_003 * epoch).choices(range(len(rows)), weights=weights, k=draws)


def epoch_permutation(rows: list[dict], draws: int, seed: int, epoch: int) -> list[int]:
    """Sampling without replacement: every example once per pass, in a fresh seeded order; `draws` beyond
    the pool continue with the next pass's permutation, fewer stop inside one. Focus weights do not apply."""
    if draws < 1 or epoch < 0:
        raise ValueError("invalid sampling configuration")
    rng = random.Random(seed + 1_000_003 * epoch)
    out: list[int] = []
    while len(out) < draws:
        order = list(range(len(rows)))
        rng.shuffle(order)
        out += order[: draws - len(out)]
    return out


def batch_indices(order: list[int], step: int, batch_size: int) -> list[int]:
    """The caller supplies the relevant epoch; partial batches never cross epochs."""
    if not order or batch_size < 1 or step < 0:
        raise ValueError("invalid minibatch configuration")
    position = (step % math.ceil(len(order) / batch_size)) * batch_size
    return order[position : position + batch_size]


def draw_receipt(rows: list[dict], order: list[int]) -> dict:
    groups = Counter(str(rows[index].get("group", rows[index].get("id", index))) for index in order)
    copies = Counter(order)
    return {
        "draws": len(order),
        "unique_examples": len(copies),
        "focus_draws": sum(bool(rows[index]["focus"]) for index in order),
        "unique_groups": len(groups),
        "largest_group_draws": max(groups.values(), default=0),
        "largest_example_draws": max(copies.values(), default=0),
        "label_draws": dict(Counter(rows[index]["y"] for index in order)),
    }


def verify_identity(stored: dict, expected: dict) -> None:
    if stored != expected:
        changed = sorted(key for key in stored.keys() | expected.keys() if stored.get(key) != expected.get(key))
        raise ValueError(
            f"checkpoint identity differs in {changed}: it was started with other data, settings or code "
            "(train.py and tagger.py are hashed); finish it with what started it, or train into a new --out"
        )


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def train(args: argparse.Namespace) -> dict:
    """One training step of the tagger chain: fine-tune the local starting checkpoint on the pool, offline, resuming
    a step that stopped at its time limit. Returns the run's record (data, base and script hashes, settings)."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    data_path, base, out = resolve(args.data), resolve(args.base), resolve(args.out)
    for name in ("config.json", "model.safetensors", "tokenizer_config.json"):
        if not (base / name).is_file():
            raise ValueError(f"local starting checkpoint lacks {name}: {base}")
    with data_path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    validate_rows(rows)
    base_assets = asset_hashes(base)
    identity = {
        "data_sha256": sha256(data_path),
        "base_config_sha256": base_assets["config.json"],
        "base_weights_sha256": base_assets["model.safetensors"],
        "base_assets_sha256": base_assets,
        "script_sha256": sha256(Path(__file__)),
        "tagger_script_sha256": sha256(Path(tagger.__file__)),
        "base": str(base),
        "labels": tagger.LABELS,
        "focus_weight": args.focus_weight,
        "seed": args.seed,
        "draws_per_epoch": args.draws,
        "epochs": args.epochs,
        "batch_size": args.bs,
        "body_lr": args.lr,
        "head_lr": args.lr * 10,
        "weight_decay": 0.01,
        "label_smoothing": 0.1,
        "threads": args.threads,
        "device": args.device,
    }
    if getattr(args, "permute", False):  # only then a key, so earlier runs' identities stay valid
        identity["sampling"] = "permutation"
    out.mkdir(parents=True, exist_ok=True)
    metadata_path, checkpoint = out / "run.json", out / "checkpoint.pt"
    if metadata_path.exists():
        verify_identity(json.loads(metadata_path.read_text(encoding="utf-8"))["identity"], identity)
    if getattr(args, "permute", False):
        if args.focus_weight != 1:
            raise ValueError("permutation sampling takes focus weight 1 (the pool's composition sets the shares)")
        schedules = [epoch_permutation(rows, args.draws, args.seed, epoch) for epoch in range(args.epochs)]
    else:
        schedules = [epoch_draws(rows, args.draws, args.focus_weight, args.seed, epoch) for epoch in range(args.epochs)]
    metadata = {
        "identity": identity,
        "training_pool": {"rows": len(rows), "focus_rows": sum(row["focus"] for row in rows)},
        "epochs": [draw_receipt(rows, order) for order in schedules],
        "sampling": (
            "a fresh permutation of the pool per pass, without replacement; labels unchanged"
            if getattr(args, "permute", False)
            else "independent weighted example draws with replacement; labels unchanged"
        ),
        "complete": False,
    }
    if (out / "COMPLETE.json").exists():
        complete = json.loads((out / "COMPLETE.json").read_text(encoding="utf-8"))
        verify_identity(complete["identity"], identity)
        final_assets = asset_hashes(out / "final")
        if final_assets.get("model.safetensors") != complete["final_weights_sha256"]:
            raise ValueError("completed model weights are missing or changed")
        if final_assets != complete.get("final_assets_sha256"):
            raise ValueError("completed model/tokenizer assets are missing or changed")
        print(json.dumps({"complete": True, "retained": True, "out": str(out)}), flush=True)
        return complete
    if not metadata_path.exists():
        write_json(metadata_path, metadata)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("GPU requested but the torch GPU runtime is unavailable")
        torch.cuda.manual_seed_all(args.seed)
    started = time.monotonic()
    model = tagger.Model(str(base), args.device)
    if not checkpoint.exists():  # once, at the start of a run
        _, cut = tagger.markers_survive(model.tok, rows)
        if cut:
            print(f"warning: {cut} rows lose a marker to truncation at 160 tokens", flush=True)
    head = [p for name, p in model.net.named_parameters() if "classifier" in name or "pooler" in name]
    body = [p for name, p in model.net.named_parameters() if not ("classifier" in name or "pooler" in name)]
    if not all(parameter.requires_grad for parameter in model.net.parameters()):
        raise ValueError("full fine-tuning requires every encoder/head parameter trainable")
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.lr * 10}], weight_decay=0.01
    )
    steps_per_epoch = math.ceil(args.draws / args.bs)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.08 * total_steps), total_steps)
    step = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=args.device, weights_only=False)
        verify_identity(state["identity"], identity)
        model.net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        step = state["step"]
        if not 0 <= step <= total_steps:
            raise ValueError("checkpoint step is outside the configured budget")
        torch.set_rng_state(state["cpu_rng"].cpu())
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state_all([value.cpu() for value in state["gpu_rng"]])
        print(f"resumed {step}/{total_steps}", flush=True)
    print(
        json.dumps(
            {
                "out": str(out),
                "pool": metadata["training_pool"],
                "step": step,
                "total_steps": total_steps,
                "epochs": metadata["epochs"],
            }
        ),
        flush=True,
    )

    def save(complete: bool = False) -> dict:
        state = {
            "identity": identity,
            "model": model.net.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "step": step,
            "cpu_rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else [],
        }
        temporary = checkpoint.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(checkpoint)
        record = {
            **metadata,
            "step": step,
            "total_steps": total_steps,
            "chunk_seconds": time.monotonic() - started,
            "complete": complete,
        }
        write_json(metadata_path, record)
        return record

    model.net.train()
    optimizer.zero_grad(set_to_none=True)
    while step < total_steps:
        epoch = step // steps_per_epoch
        indices = batch_indices(schedules[epoch], step, args.bs)
        examples = [rows[index] for index in indices]
        target = torch.tensor(tagger.targets(examples), device=args.device)
        with torch.autocast(args.device.split(":")[0], dtype=torch.bfloat16, enabled=args.device != "cpu"):
            logits = model.net(**model.batch(examples)).logits
        loss = -(target * torch.log_softmax(logits.float(), -1)).sum(-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if step % args.log_every == 0:
            print(f"step {step}/{total_steps} loss {loss.item():.5f} {time.monotonic() - started:.1f}s", flush=True)
        timed_out = time.monotonic() - started >= args.minutes * 60
        if step % args.save == 0 or timed_out:
            save()
            if timed_out and step < total_steps:
                print(f"chunk limit reached at {step}/{total_steps}; rerun identical command to continue", flush=True)
                return json.loads(metadata_path.read_text(encoding="utf-8"))
    save()
    model.net.save_pretrained(out / "final")
    assert model.tok is not None
    model.tok.save_pretrained(out / "final")
    final_assets = asset_hashes(out / "final")
    completed = {
        **metadata,
        "step": step,
        "total_steps": total_steps,
        "complete": True,
        "chunk_seconds": time.monotonic() - started,
        "final_weights_sha256": final_assets["model.safetensors"],
        "final_assets_sha256": final_assets,
    }
    write_json(out / "COMPLETE.json", completed)
    write_json(metadata_path, completed)
    print(json.dumps({"complete": True, "step": step, "out": str(out)}), flush=True)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="the training pool (JSONL, see above)")
    parser.add_argument("--base", required=True, help="local checkpoint folder (config.json, model.safetensors)")
    parser.add_argument("--out", required=True, help="checkpoint folder; rerun the same command to continue")
    parser.add_argument(
        "--focus-weight", type=float, choices=(1, 2, 4), required=True, help="draw weight of focus rows"
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--draws", type=int, default=10000, help="examples drawn per epoch (default 10000)")
    parser.add_argument("--epochs", type=int, default=2, help="default 2")
    parser.add_argument("--bs", type=int, default=16, help="batch size (default 16)")
    parser.add_argument("--lr", type=float, default=1e-5, help="learning rate (default 1e-5)")
    parser.add_argument("--save", type=int, default=250, help="steps between checkpoints (default 250)")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument(
        "--minutes", type=float, default=40, help="stop and checkpoint after this long, at most 45 (default 40)"
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda", help="cuda or cpu (default cuda; cuda also on ROCm)")
    parser.add_argument(
        "--permute",
        action="store_true",
        help="draw each pass as a permutation of the pool (without replacement); needs --focus-weight 1",
    )
    args = parser.parse_args()
    if min(args.draws, args.epochs, args.bs, args.save, args.log_every, args.threads) < 1:
        parser.error("draw/epoch/batch/save/log/thread counts must be positive")
    if not 0 < args.minutes <= 45 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("minutes must be in (0,45] and learning rate finite and positive")
    train(args)


if __name__ == "__main__":
    main()
