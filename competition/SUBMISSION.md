# Pocket Read

## Track

- ft-gemma · google/gemma-4-E2B-it
- Team lead: @MythicalCow
- Planned public branch pocket-read-ft-gemma
- Compute via Hugging Face Jobs. No additional partner tracks.

## What changed and why

A quarterback must decide when to release and whom to target under changing coverage. We trained with Halo supervised imitation and group-relative timing rewards, then tested a receiver update against the timing adapter. We promoted the receiver candidate under the frozen development rule. The final comparison uses new families and identical unassisted reports with current pressure visible.

## Result

Across 576 simulated plays per policy, expected points gained per play went from 0.3271748058524212 to 0.5332314890721904. Invalid decisions changed from 0 to 0. On 576 mutually valid plays the change was 0.2060566832197692 EP. The selected model took 0 sacks. A scripted pressure rule scored 0.404845024335623 EP.

## How to reproduce

Run in the pinned Halo Hopper image on one H200. See competition/pocket/README.md for the complete training chain and all earlier outcomes.

```sh
bash competition/pocket/confirm.sh /tmp/confirmation saarbh/pocket-read-gemma-receiver-2026
```

## What it builds on

Team project Pocket Read, google/gemma-4-E2B-it, nflverse / nflfastR aggregates and Pezeshkpour and Hruschka on option-order sensitivity. Links are in the manifest.

## Limits

This measures simulated decisions. The grader is a model of expected points, and repeated variants of a play are correlated.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
