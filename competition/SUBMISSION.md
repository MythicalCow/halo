# Pocket Read

## Track

- ft-hf · Qwen/Qwen3-4B-Instruct-2507
- Team lead: @MythicalCow
- Planned public branch pocket-read-ft-hf
- Compute via Hugging Face Jobs. No additional partner tracks.

## What changed and why

Our first adapter waited through contact. We shortened the report and taught earlier releases under pressure. We trained a language model to decide whether to wait or pass in a simulated pocket. A planner averages across defenses that look identical to the quarterback. For each training dialogue we rotate the target letters and replay the same physical decision, so learning one letter is unreliable. Evaluation changes the defensive rotation and target letters while keeping the opening formation fixed.

## Result

On fresh plays without coaching, the base scored -0.8180141139780782 EP per play, the supervised adapter scored 0.2679300157821141 and the balanced adapter scored 0.555947204681708. Sacks fell from 76 to 0 relative to supervised training. The base made 28 invalid decisions and the balanced adapter made 0. The paired change relative to base on mutually valid plays was 0.34202958458096266 EP.

We used Halo group-relative advantages to update the WAIT versus THROW decision, plus a pressure classification loss. All models saw the same pressure label. The earlier coached scores come from different families. All trials and controls are in the manifest.

## How to reproduce

Run in the pinned Halo Hopper image on one H200. See competition/pocket/README.md for the two-stage training recipe.

```sh
bash competition/pocket/blind.sh /tmp/blind saarbh/pocket-read-qwen-pressure-2026 saarbh/pocket-read-qwen-balanced-2026
```

## What it builds on

Team project Pocket Read, Qwen/Qwen3-4B-Instruct-2507, nflverse / nflfastR aggregates and Pezeshkpour and Hruschka on option-order sensitivity. Links are in the manifest.

## Limits

This measures simulated decisions. The grader is a model of expected points, and repeated variants of a play are correlated.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
