# Pocket Read

## Track

- ft-gemma · google/gemma-4-E2B-it
- Team lead: @MythicalCow
- Planned public branch pocket-read-ft-gemma
- Compute via Hugging Face Jobs. No additional partner tracks.

## What changed and why

Our first adapter waited through contact. We shortened the report and taught earlier releases under pressure. We trained a language model to decide whether to wait or pass in a simulated pocket. A planner averages across defenses that look identical to the quarterback. For each training dialogue we rotate the target letters and replay the same physical decision, so learning one letter is unreliable. Evaluation changes the defensive rotation and target letters while keeping the opening formation fixed.

## Result

On fresh plays without coaching, the base scored 0.36713582921515003 EP per play, the supervised adapter scored 0.4199241072373616 and the balanced adapter scored 0.5429629322425704. Sacks fell from 44 to 0 relative to supervised training. The base made 0 invalid decisions and the balanced adapter made 0. The paired change relative to base on mutually valid plays was 0.1758271030274204 EP.

We used Halo group-relative advantages to update the WAIT versus THROW decision, plus a pressure classification loss. All models saw the same pressure label. The earlier coached scores come from different families. All trials and controls are in the manifest.

## How to reproduce

Run in the pinned Halo Hopper image on one H200. See competition/pocket/README.md for the two-stage training recipe.

```sh
bash competition/pocket/blind.sh /tmp/blind saarbh/pocket-read-gemma-pressure-2026 saarbh/pocket-read-gemma-balanced-2026
```

## What it builds on

Team project Pocket Read, google/gemma-4-E2B-it, nflverse / nflfastR aggregates and Pezeshkpour and Hruschka on option-order sensitivity. Links are in the manifest.

## Limits

This measures simulated decisions. The grader is a model of expected points, and repeated variants of a play are correlated.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
