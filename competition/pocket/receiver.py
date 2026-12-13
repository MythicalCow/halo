"""Optimize exact expected simulator utility over the legal receiver distribution."""

import argparse
import json
import logging
from pathlib import Path

import torch
from evaluate import BASE, REV
from online import GEMMA
from peft import PeftModel
from receiver_data import examples
from rush import replay
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.trainers.grpo.objective.advantages import group_relative_advantages

PARENT = "saarbh/pocket-read-" + ("gemma" if GEMMA else "qwen") + "-balanced-2026"
PIN = "8f8fe3c222579e8214abd164fc2f3210f29ce7ba" if GEMMA else "a87a5236eb6fdcd984c854dc48a91c50b0a48f25"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    out = parser.parse_args().output
    out.mkdir(parents=True)
    torch.manual_seed(7193)
    tok = AutoTokenizer.from_pretrained(BASE, revision=REV, padding_side="left")
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    attn = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"} if GEMMA else "sdpa"
    base = AutoModelForCausalLM.from_pretrained(
        BASE, revision=REV, dtype=torch.bfloat16, device_map={"": "cuda:0"}, attn_implementation=attn
    )
    model = PeftModel.from_pretrained(base, PARENT, revision=PIN, is_trainable=True)
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=4e-6 if GEMMA else 2e-6, weight_decay=0)

    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    def next_id(prefix, suffix):
        start = encode(prefix)
        full = encode(prefix + suffix)
        if full[: len(start)] != start:
            raise ValueError("prefix mismatch")
        return full[len(start)]

    timing = [next_id("ACTION:", a) for a in (" WAIT", " THROW")]
    targets = [next_id("ACTION: THROW", " " + a) for a in "ABCDE"]
    if len(set(targets)) != 5:
        raise ValueError("ambiguous targets")
    data = list(examples())
    batch = 8
    if len(data) != 384:
        raise ValueError("curriculum size drift")
    for step in range(len(data) // batch):
        items = data[step * batch : (step + 1) * batch]
        prompts = []
        rewards = []
        for play, chat in items:
            prompts.append(
                tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                + "ACTION: THROW"
            )
            values = []
            for a in "ABCDE":
                if a not in play["letters"].values():
                    values.append(None)
                    continue
                env = replay(play, chat)
                env.step("THROW " + a)
                values.append(env.info["utility"])
            rewards.append(values)
        adv = torch.zeros((batch, 5), device="cuda")
        mask = torch.tensor([[x is not None for x in row] for row in rewards], device="cuda")
        for i, row in enumerate(rewards):
            v = torch.tensor([x for x in row if x is not None], device="cuda")
            adv[i, mask[i]] = group_relative_advantages(v, len(v), "group", std_floor=0.25)
        opt.zero_grad(set_to_none=True)
        chunk = 1 if GEMMA else 4
        losses = []
        for j in range(0, batch, chunk):
            sl = slice(j, j + chunk)
            inputs = tok(prompts[sl], add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")
            offset = len(encode("ACTION: THROW")) - len(encode("ACTION:"))

            def logits(features=inputs, keep=offset + 1):
                y = model(**features, logits_to_keep=keep, use_cache=False).logits.float()
                return y[:, 0, timing], y[:, -1, targets]

            with torch.no_grad():
                if step == 0:
                    logging.warning("initial decision token count %s", offset)
            # Anchor timing to the known decision at the end of the prefix.
            t, y = logits()
            valid = mask[sl]
            probs = (y / 2).masked_fill(~valid, -1e9).softmax(-1)
            utility = (probs * adv[sl]).sum(-1).mean()
            # Lower bound on release confidence, zero cost once already confident.
            preserve = torch.relu(2 + t[:, 0] - t[:, 1]).mean()
            loss = (-utility + 0.12 * preserve) * chunk / batch
            loss.backward()
            losses.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        record = {
            "step": step + 1,
            "gradient": float(norm),
            "loss": sum(losses),
            "rewards": rewards,
            "families": [p["family_id"] for p, _ in items],
        }
        with (out / "receiver.jsonl").open("a") as f:
            f.write(json.dumps(record, allow_nan=False) + "\n")
        logging.warning("update %d loss %.4f norm %.4f", step + 1, sum(losses), norm)
    model.save_pretrained(out)


if __name__ == "__main__":
    main()
