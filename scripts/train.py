"""Train Objev on question groups: one yes/no cross-entropy term per answer option.

    torchrun --nproc-per-node 8 scripts/train.py --base Qwen/Qwen3.5-4B --groups <groups.jsonl> --root <media root> \
        --out <dir> --steps 13400
    torchrun --nproc-per-node 8 scripts/train.py --init Objev-4B ...    # continue a released or saved checkpoint
"""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import random

import torch
import torch.distributed as dist
import torch.nn.functional as F

from objev import Objev
from objev.data import arguments, media


class Questions(torch.utils.data.Dataset):
    """One item per question; the answer options are reshuffled on every draw."""

    def __init__(self, groups, root):
        self.groups, self.root = groups, root
        self.index = [(g, q) for g, group in enumerate(groups) for q in range(len(group["questions"]))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        g, q = self.index[i]
        group = self.groups[g]
        question = group["questions"][q]
        item = dict(question["input"])
        item["choices"] = random.sample(item["choices"], len(item["choices"]))
        frames, numbers = media(group, self.root)
        positive = [c["id"] in question["gold"]["answer"] for c in item["choices"]]
        return arguments(group, item, frames, numbers), positive


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", type=Path, required=True)
    ap.add_argument("--root", type=Path, default=Path("."), help="Directory the media paths of the groups are relative to")
    ap.add_argument("--out", type=Path, required=True)
    start = ap.add_mutually_exclusive_group(required=True)
    start.add_argument("--base", help="Qwen3.5 backbone to start from with a new LoRA, object adapter and readout")
    start.add_argument("--init", help="Released model name or checkpoint directory to continue")
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5, help="LoRA and readout")
    ap.add_argument("--adapter-lr", type=float, default=1e-4, help="Object adapter")
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rank, world, local = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    random.seed(rank + 1000 * args.seed)
    torch.manual_seed(rank + 1000 * args.seed)

    model = (Objev(args.base) if args.base else Objev.from_pretrained(args.init, trainable=True)).cuda().train()
    model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.lm.enable_input_require_grads()
    lora = [p for p in model.lm.parameters() if p.requires_grad]
    params = [{"params": lora + list(model.readout.parameters()), "lr": args.lr},
              {"params": list(model.adapter.parameters()), "lr": args.adapter_lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    peak = [g["lr"] for g in opt.param_groups]
    warmup = max(1, args.steps // 20)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local]) if world > 1 else model

    groups = [json.loads(line) for line in args.groups.open()]
    dataset = Questions(groups, args.root)
    sampler = torch.utils.data.DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "args.json").write_text(json.dumps(dict(vars(args), world_size=world), default=str, indent=2) + "\n")
        log = (args.out / "metrics.jsonl").open("a")
        print(f"questions {len(dataset)}  world {world}  effective batch {world * args.grad_accum}", flush=True)

    step, epoch, micro, running = 0, 0, 0, 0.0
    while step < args.steps:
        sampler.set_epoch(epoch)
        loader = torch.utils.data.DataLoader(dataset, sampler=sampler, batch_size=None, num_workers=8, prefetch_factor=4)
        for question, positive in loader:
            encoded = model.encode(**question)
            sync = (micro + 1) % args.grad_accum == 0
            context = ddp.no_sync() if world > 1 and not sync else contextlib.nullcontext()
            with context, torch.autocast("cuda", dtype=torch.bfloat16):
                logits = ddp(encoded)
                target = 1 - torch.tensor(positive, dtype=torch.long, device=logits.device)  # class 0 is yes
                loss = F.cross_entropy(logits, target) / args.grad_accum
                loss.backward()
            running += loss.item()
            micro += 1
            if not sync:
                continue
            scale = (step + 1) / warmup if step < warmup else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps))
            for g, lr in zip(opt.param_groups, peak):
                g["lr"] = lr * scale
            torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            loss_mean = torch.tensor(running, device=logits.device)
            if world > 1:
                dist.all_reduce(loss_mean)
            running = 0.0
            if rank == 0:
                row = dict(step=step, loss=loss_mean.item() / world, lr=opt.param_groups[0]["lr"])
                log.write(json.dumps(row) + "\n")
                log.flush()
                if step % 20 == 0:
                    print(json.dumps(row), flush=True)
                if step % args.save_every == 0 or step == args.steps:
                    model.save(args.out / f"step{step}")
            if step >= args.steps:
                break
        epoch += 1
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
