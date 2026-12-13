# Pocket Read

## Track

- ft-hf · Qwen/Qwen3-4B-Instruct-2507
- Team lead @MythicalCow
- Planned public branch pocket-read-ft-hf
- Compute via Hugging Face Jobs. No additional partner tracks.

## What changed and why

We trained a language model to decide whether to wait or pass in a simulated pocket. A planner averages across defenses that look identical to the quarterback. For each training dialogue we rotate the target letters and replay the same physical decision, so learning one letter is unreliable. Evaluation changes the defensive rotation and target letters while keeping the opening formation fixed.

## Result

Training and matched evaluation pending. No performance claim.

## How to reproduce

Run from the repository root in the Halo 1.3.0 Hopper image on one H200.

```sh
bash competition/pocket/compare.sh /tmp/pocket-comparison saarbh/pocket-read-qwen3-halo-2026
```

The comparison uses the same three seeds, greedy decoding and episode order for each side. See competition/pocket/README.md for the training recipe.

## What it builds on

Team project Pocket Read, Qwen/Qwen3-4B-Instruct-2507, nflverse / nflfastR aggregates and Pezeshkpour and Hruschka on option-order sensitivity. Links are in the manifest.

## Limits

This measures simulated decisions. The grader is a model of expected points, and repeated variants of a play are correlated.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
