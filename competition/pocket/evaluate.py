"""Greedy closed-loop scoring on matched rotations and receiver renamings."""

import argparse
import json
import logging
from pathlib import Path
from statistics import mean

import torch
from data import EVAL_SEEDS, evaluation
from peft import PeftModel
from pressure import FINAL, SEEDS, compact
from score import metrics, play_batch
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.models.families.nemotron_h import apply_nemotron_h_patches

BASE = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
REV = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"


def main():
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--families", type=int, default=32)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--revision", default=REV)
    ap.add_argument("--original", action="store_true", help="Use the initial full-view experiment")
    ap.add_argument(
        "--unassisted", action="store_true", help="Use the earlier compact report without the coaching note"
    )
    args = ap.parse_args()
    if args.batch < 1 or args.families < 1:
        ap.error("positive batch and families required")
    args.out.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(args.base, revision=args.revision, padding_side="left")
    tok.chat_template = Path(__file__).with_name("play.jinja").read_text()
    tok.pad_token = "<unk>"
    tok.eos_token = "<|im_end|>"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    apply_nemotron_h_patches()
    model = AutoModelForCausalLM.from_pretrained(
        args.base,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    @torch.inference_mode()
    def respond(batch):
        prompts = [
            tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for chat in batch
        ]
        ids = tok(prompts, add_special_tokens=False, return_tensors="pt", padding=True).to(model.device)
        width = ids["input_ids"].shape[1]
        if width + 32 > 8192:
            raise ValueError("context overflow")
        outputs = model.generate(
            **ids, do_sample=False, max_new_tokens=32, pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id
        )
        return [s.strip() for s in tok.batch_decode(outputs[:, width:], skip_special_tokens=True)]

    reports = []
    for seed in args.seed or (EVAL_SEEDS if args.original else (SEEDS if args.unassisted else FINAL)):
        torch.manual_seed(seed)
        plays = [p for pair in evaluation(seed, args.families) for p in pair]
        if not args.original:
            plays = [compact(p) for p in plays]
            if not args.unassisted:
                plays = [dict(p, observation_mode="coach") for p in plays]
        rows = []
        for i in range(0, len(plays), args.batch):
            rows.extend(play_batch(plays[i : i + args.batch], respond))
        summary = dict(seed=seed, **metrics(rows))
        logging.info("%s", json.dumps(summary))
        reports.append(summary)
        (args.out / f"{seed}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")
    report = {
        "base": args.base,
        "revision": args.revision,
        "adapter": args.adapter,
        "per_seed": reports,
        "mean_ep": mean(r["ep"] for r in reports),
    }
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    logging.info("%s", json.dumps(report))


if __name__ == "__main__":
    main()
