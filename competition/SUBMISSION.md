# Pocket Read · ft-nemotron

Branch `pocket-read-ft-nemotron` in MythicalCow/halo. We trained a rank-16 LoRA adapter for nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 using Halo 1.3.0 on one H200. A planner groups hidden defensive rotations by the history visible to the quarterback. It evaluates throws and waiting, then forces a release at high pressure or three seconds. We permute receiver letters and discard sacks and duplicate dialogues. One epoch of completion-only imitation used 1,154 synthetic dialogues. Neither the labels nor the model use player tracking footage.

Across 576 simulated plays, the adapter scored 0.6170 expected points per play vs 0.2325 for the base and 0.4048 for a scripted pressure rule. The paired change was +0.3845 with a 95% family bootstrap interval of [0.3055, 0.4634]. Invalid outputs were 0 before and 0 after training. On the 576 plays with two valid outputs the change was +0.3845. The adapter took 0 sacks.

## Reproduce

`bash competition/pocket/train.sh`

`bash competition/pocket/confirm.sh /tmp/confirmation saarbh/pocket-read-nemotron-pilot-2026`

From a clean checkout in the Halo Hopper 1.3.0 image. Replay saved decisions offline with `python competition/pocket/locked.py competition/pocket/results`.

## Scope and sources

The evaluation uses 144 held-out families in three seed groups. Each family has two defensive rotations and two receiver label assignments. Both policies use the same task template and greedy decoding, with current pressure visible. Invalid actions cost 14 points. Formatting gains can dominate the score. The valid-only comparison conditions on behavior and can be biased. The interval reflects play sampling, not variation across training runs. These simulations do not establish real-world performance or general reasoning retention.

Team project Pocket Read uses derived nflverse / nflfastR play-by-play 2024 aggregates under CC BY 4.0, upstream NFL. We adapted situation frequencies, catch outcomes and scoring. Pezeshkpour and Hruschka motivated label permutations.

## Acknowledgment

- Rules read and accepted by: @thewalkingperson, 2026-12-12
