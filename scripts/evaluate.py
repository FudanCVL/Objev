"""Evaluate Objev on question groups.

    torchrun --nproc-per-node 8 scripts/evaluate.py run --model Objev-4B --groups <groups.jsonl> --root <media root> --out <dir>
    python scripts/evaluate.py summarize --groups <groups.jsonl> --out <dir>
"""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from objev import Objev
from objev.data import arguments, media


def run(args, groups):
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    model = Objev.from_pretrained(args.model).cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"rows.rank{rank}.jsonl").open("w") as f:
        for group in groups[rank::world]:
            frames, numbers = media(group, args.root, args.video_frames)
            for q in group["questions"]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                probabilities = model.score(**arguments(group, q["input"], frames, numbers))
                torch.cuda.synchronize()
                latency = 1000 * (time.perf_counter() - start)
                # One text option is correct; visual options are selected independently, possibly none.
                chosen = ([int(np.argmax(probabilities))] if "text" in q["input"]["choices"][0]
                          else [i for i, p in enumerate(probabilities) if p >= args.threshold])
                prediction = sorted(q["input"]["choices"][i]["id"] for i in chosen)
                f.write(json.dumps(dict(id=q["id"], group_id=group["group_id"], modality=group["modality"],
                                        variant=q["variant"], prediction=prediction, answer=q["gold"]["answer"],
                                        exact=prediction == q["gold"]["answer"], probabilities=probabilities,
                                        latency_ms=latency)) + "\n")


def summarize(args, groups):
    rows = [json.loads(line) for p in sorted(args.out.glob("rows.rank*.jsonl")) for line in p.open()]
    expected = {q["id"] for g in groups for q in g["questions"]}
    if sorted(r["id"] for r in rows) != sorted(expected):
        raise RuntimeError(f"Incomplete or duplicate predictions: expected {len(expected)} questions, found {len(rows)} rows")
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["group_id"]].append(row)
    scores = {}
    for subset in ["all", *sorted({r["modality"] for r in rows})]:
        selected = [r for r in rows if subset in ("all", r["modality"])]
        parts = [rs for rs in by_group.values() if subset in ("all", rs[0]["modality"])]
        scores[subset] = dict(
            groups=len(parts), questions=len(selected),
            exact_set_acc=100 * np.mean([r["exact"] for r in selected]),
            group_all_correct=100 * np.mean([all(r["exact"] for r in rs) for rs in parts]),
            by_variant={v: 100 * np.mean([r["exact"] for r in selected if r["variant"] == v])
                        for v in sorted({r["variant"] for r in selected})},
            latency_median_ms=float(np.median([r["latency_ms"] for r in selected])))
    (args.out / "eval.json").write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps(scores, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "summarize"])
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="Objev-4B", help="Released model name or a checkpoint directory")
    ap.add_argument("--root", type=Path, default=Path("."), help="Directory the media paths of the groups are relative to")
    ap.add_argument("--video-frames", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5, help="P(yes) at which a visual option is selected")
    args = ap.parse_args()
    groups = [json.loads(line) for line in args.groups.open()]
    if args.mode == "run":
        run(args, groups)
    else:
        summarize(args, groups)


if __name__ == "__main__":
    main()
