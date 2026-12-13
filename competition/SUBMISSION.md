# Pocket Read

## Track

- ft-hf · Qwen/Qwen3-4B-Instruct-2507
- Team lead: @MythicalCow
- Planned public branch pocket-read-ft-hf
- Compute via Hugging Face Jobs. No additional partner tracks.

## What changed and why

Our first adapter waited through contact. We shortened the report and taught earlier releases under pressure. We trained a language model to decide whether to wait or pass in a simulated pocket. A planner averages across defenses that look identical to the quarterback. For each training dialogue we rotate the target letters and replay the same physical decision, so learning one letter is unreliable. Evaluation changes the defensive rotation and target letters while keeping the opening formation fixed.

## Result

On 384 simulated plays per policy, mean expected points gained per play went from -0.4122404207767833 to 0.5255413960366793. The base made 18 invalid decisions and the adapter made 0. On 366 plays where both answered legally the paired change was 0.2665000848996181 EP. The trained model took 0 sacks. A scripted policy waiting for high pressure or three seconds before taking the widest receiver scored 0.4095311165280822 EP.

The earlier full-view adapter lost much of its initial advantage on additional plays. We kept both earlier evaluations and both scripted controls in the manifest. The headline uses fresh families. Both policies see the same coaching note when pressure is high. The earlier unassisted comparison uses different families, so changes between sets cannot be attributed to coaching alone.

Holding the trained release times fixed, choosing the widest receiver scored 0.4095311165280822 EP. See the README for the paired uncertainty analysis.

## How to reproduce

Run from the repository root in the Halo 1.3.0 Hopper image on one H200.

```sh
bash competition/pocket/compare.sh /tmp/pocket-comparison saarbh/pocket-read-qwen-pressure-2026
```

The comparison uses the same three seeds, greedy decoding and episode order for each side. See competition/pocket/README.md for the training recipe.

## What it builds on

Team project Pocket Read, Qwen/Qwen3-4B-Instruct-2507, nflverse / nflfastR aggregates and Pezeshkpour and Hruschka on option-order sensitivity. Links are in the manifest.

## Limits

This measures simulated decisions. The grader is a model of expected points, and repeated variants of a play are correlated.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
