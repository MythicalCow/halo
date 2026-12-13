# Pocket Read

## Track

- ft-hf · Qwen/Qwen3-4B-Instruct-2507
- Team lead: @MythicalCow
- Planned public branch pocket-read-ft-hf
- Compute via Hugging Face Jobs. No additional partner tracks.

## What changed and why

A quarterback must decide when to release and whom to target under changing coverage. We trained with Halo supervised imitation and group-relative timing rewards, then tested a receiver update against the timing adapter. We retained the balanced timing adapter under the frozen development rule. The final comparison uses new families and identical unassisted reports with current pressure visible.

## Result

Across 576 simulated plays per policy, expected points gained per play went from -0.8759606829945077 to 0.5527615316478391. Invalid decisions changed from 44 to 0. On 532 mutually valid plays the change was 0.35217780157687034 EP. The selected model took 0 sacks. A scripted pressure rule scored 0.404845024335623 EP.

## How to reproduce

Run in the pinned Halo Hopper image on one H200. See competition/pocket/README.md for the complete training chain and all earlier outcomes.

```sh
bash competition/pocket/confirm.sh /tmp/confirmation saarbh/pocket-read-qwen-balanced-2026
```

## What it builds on

Team project Pocket Read, Qwen/Qwen3-4B-Instruct-2507, nflverse / nflfastR aggregates and Pezeshkpour and Hruschka on option-order sensitivity. Links are in the manifest.

## Limits

This measures simulated decisions. The grader is a model of expected points, and repeated variants of a play are correlated.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
