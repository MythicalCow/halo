"""Small deterministic, out-of-domain instruction checks. No model selection uses these scores."""

import argparse
import json
from pathlib import Path

import torch
from evaluate import BASE, REV
from online import GEMMA
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def tasks():
    words = [
        "forest",
        "copper",
        "piano",
        "beach",
        "violet",
        "orange",
        "window",
        "station",
        "cotton",
        "valley",
        "planet",
        "garden",
        "winter",
        "metal",
        "river",
        "stone",
    ]
    for i, word in enumerate(words):
        a, b = 13 + i * 3, 7 + i
        yield "math", f"What is {a} + {b}? Give only the number.", str(a + b)
        yield "extract", f"Return only the value of city in this record: color=red, city={word}, size=small.", word
        yield "case", f"Convert {word} to uppercase. Return the result only.", word.upper()
        yield (
            "order",
            f"Which word comes first alphabetically, {word} or {words[(i + 7) % 16]}? Answer with just the word.",
            min(word, words[(i + 7) % 16]),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV, padding_side="left")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    attn = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"} if GEMMA else "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation=attn
    )
    rows = [{"category": k, "prompt": p, "answer": a} for k, p, a in tasks()]
    for name in ["base", "selected"]:
        if name == "selected":
            model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            prompts = [
                tok.apply_chat_template(
                    [{"role": "user", "content": row["prompt"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in batch
            ]
            ids = tok(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            y = model.generate(**ids, do_sample=False, max_new_tokens=16, pad_token_id=tok.pad_token_id)
            for row, text in zip(
                batch, tok.batch_decode(y[:, ids.input_ids.shape[1] :], skip_special_tokens=True), strict=True
            ):
                row[name] = text.strip()
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
