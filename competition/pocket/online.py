"""Single-H200 group-relative updates on sampled WAIT versus THROW decisions."""

import argparse
import json
import logging
from pathlib import Path

import torch
from evaluate import BASE, REV
from peft import PeftModel
from rush import prefixes, replay
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.trainers.grpo.objective.advantages import group_relative_advantages

GEMMA = "gemma" in BASE.lower()
PARENT = "saarbh/pocket-read-" + ("gemma" if GEMMA else "qwen") + "-pressure-2026"
PIN = "df4a7469e425e6fcea772ba01e642c50be2d0cec" if GEMMA else "f1217d3e4993c484f51de4b90ace0792ed909cf1"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(9127)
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
    opt = torch.optim.AdamW(params, lr=2e-5 if GEMMA else 8e-6, weight_decay=0.0)
    if args.balanced:
        opt = torch.optim.AdamW(params, lr=8e-6 if GEMMA else 4e-6, weight_decay=0.0)
    dataset = prefixes()
    group = 8

    def prompt(chat):
        return tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def tokens(text):
        return tok.encode(text, add_special_tokens=False)

    prefix = tokens("ACTION:")
    ids = []
    for name in [" WAIT", " THROW"]:
        encoded = tokens("ACTION:" + name)
        if encoded[: len(prefix)] != prefix:
            raise ValueError("unstable action prefix")
        ids.append(encoded[len(prefix)])
    if ids[0] == ids[1]:
        raise ValueError("ambiguous actions")
    logging.warning("Decision tokens %s", ids)

    def encode(batch):
        return tok(batch, add_special_tokens=False, padding=True, return_tensors="pt").to("cuda")

    @torch.no_grad()
    def returns(items, choices):
        envs = []
        chats = []
        for (play, chat), draw in zip(items, choices, strict=True):
            for choice in draw:
                env = replay(play, chat)
                history = chat.copy()
                if choice == 0:
                    obs, _, done, _ = env.step("ACTION: WAIT")
                    if not done:
                        history += [{"role": "assistant", "content": "ACTION: WAIT"}, {"role": "user", "content": obs}]
                envs.append(env)
                chats.append(history)
        flat = [c for draw in choices for c in draw]
        for turn in range(7):
            active = [i for i, e in enumerate(envs) if not e.done]
            if not active:
                break
            groups = {}
            for i in active:
                pre = "ACTION: THROW" if turn == 0 and flat[i] else ""
                groups.setdefault((prompt(chats[i]) + pre, pre), []).append(i)
            keys = list(groups)
            x = encode([k[0] for k in keys])
            y = model.generate(**x, do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(y[:, x.input_ids.shape[1] :], skip_special_tokens=True)
            for key, text in zip(keys, texts, strict=True):
                act = (key[1] + text).strip()
                for i in groups[key]:
                    obs, _, done, _ = envs[i].step(act)
                    if not done:
                        chats[i] += [{"role": "assistant", "content": act}, {"role": "user", "content": obs}]
        if not all(e.done for e in envs):
            raise ValueError("rollout incomplete")
        return [e.info["utility"] for e in envs]

    for step in range(30):
        items = dataset[8 * step : 8 * (step + 1)]
        x = encode([prompt(chat) + "ACTION:" for _, chat in items])
        with torch.no_grad():
            logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
            probs = (logits / 3).softmax(-1)
            drawn = torch.multinomial(probs, group, replacement=True)
            rewards = torch.tensor(returns(items, drawn.tolist()), device="cuda")
            adv = group_relative_advantages(rewards, group, "group", std_floor=0.15).view(-1, group)
        opt.zero_grad(set_to_none=True)
        chunk = 1 if GEMMA and args.balanced else 4
        for start in range(0, 8, chunk):
            sl = slice(start, start + chunk)
            features = {k: v[sl] for k, v in x.items()}
            if chunk == 1:
                features = {k: v[:, -int(features["attention_mask"].sum()) :] for k, v in features.items()}
            logits = model(**features, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
            logp = (logits / 3).log_softmax(-1).gather(1, drawn[sl])
            ratio = (logp - logp.detach()).exp()
            loss = -(ratio * adv[sl]).mean()
            if args.balanced:
                # Auxiliary classification on the visible pressure state only.
                # Preserve a waiting option in stable pockets to prevent immediate-release collapse.
                target = (torch.arange(start, start + chunk, device="cuda") % 2).long()
                loss = 0.35 * loss + torch.nn.functional.cross_entropy(logits / 2, target)
            loss = loss * chunk / 8
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        record = {
            "step": step + 1,
            "grad_norm": float(norm),
            "wait_probability": probs[:, 0].tolist(),
            "samples": drawn.tolist(),
            "utility": rewards.view(-1, group).tolist(),
            "families": [p["family_id"] for p, _ in items],
        }
        with (out / "updates.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        logging.warning(
            "step %d norm %.4f mean %.4f hot wait %.4f stable wait %.4f",
            step + 1,
            norm,
            rewards.mean(),
            probs[1::2, 0].mean(),
            probs[::2, 0].mean(),
        )
    model.save_pretrained(out)


if __name__ == "__main__":
    main()
