# Pocket Read · White Circle Halo Competition

Use the Halo 1.3.0 Hopper image pinned by the team's competition base. Run commands from the repository root. The code uses an unchanged Halo trainer. Write outputs outside the repository.

## Reproduce the pressure experiment

```bash
python competition/pocket/pressure.py /tmp/pocket-data
python competition/pocket/separation.py /tmp/pocket-data
python -m unittest discover -s competition/pocket
python competition/pocket/halo_check.py
bash competition/pocket/train.sh
bash competition/pocket/compare.sh /tmp/pocket-results /tmp/pocket-output/checkpoint-*
```

Use a fresh container. For evaluation alone run the command in the manifest. It loads the Hub adapter and the base model revision in evaluate.py. To score only the base, remove the adapter flag and its value from finetune.eval_command. Use new output directories. For an offline CPU audit run the following from the checkout.

```bash
python competition/pocket/replay.py competition/pocket/results
python competition/pocket/control.py
```

The replay checks every recorded action and recomputes the scores. Its 10,000 paired bootstrap draws resample whole families with seed 4431. They measure scenario variation under fixed weights. The two scripted controls choose maximum current separation immediately or after waiting until the pocket reads HOT or the clock reaches three seconds.

## Why change the report?

Our first policy often waited through contact. We retained the original physics, action grammar and expected points grader. The shorter report gives both policies down, distance, rush geometry, the nearest defender and how quickly the gap is changing. HOT means visible pressure is at least 0.4. It uses current geometry alone. WAIT remains legal until the ordinary time limit. There is no action override at inference.

Training starts from the base model. For each of 240 new families, the planner considers eight hidden combinations of rotation, protection and coverage technique. Backward induction averages returns within indistinguishable histories. The teacher follows the plan until visible pressure reaches 0.4 or the clock reaches three seconds, then uses the best immediate throw. Four worlds per family enter demonstration generation. We permute the letters, replay the same physical choices, discard sacks and deduplicate dialogues. Halo trains on assistant turns in 1,154 examples for three epochs with seed 8201. This is supervised imitation in an interactive environment.

We first evaluated the revised weights without advice on seeds 178021, 210967 and 253067. To repeat that comparison, add `--unassisted` to both evaluate.py calls in compare.sh. The resulting sacks motivated one more test, with weights frozen. The headline comparison uses a new set of families and tells both models to throw when visible pressure is high. No target is supplied. The note changes no legal action, transition or score. Since the families changed, this is not a causal estimate of the effect of advice.

The coached evaluation uses seeds 324181, 450797 and 561019 and fixes 32 new families for each of three seeds. Each has two defensive rotations and two label assignments, giving 384 plays per policy. Half the families have reserved concept and shell combinations. The prompt includes no hidden assignments. Both models use greedy decoding, batch 8 and up to 32 new tokens per action. The score is expected points after the play minus expected points at the snap, including sacks and a −14 penalty for invalid actions. Consistency requires throwing to the same physical player at the same time after relabeling. Sacks count against it.

## Earlier full-view experiment

The original recipe is saved as original.yaml. Use a new container and generate the original data with data.py, then run verify.py on the same directory. To retrain use the launch line in train.sh with original.yaml and the original dataset in /tmp/pocket-data. To score both the first evaluation and its follow-up run `bash competition/pocket/replicate.sh /tmp/earlier ORIGINAL_ADAPTER`. The original adapter ID is in the manifest under extra. The follow-up uses the same weights on 40 families for each of three additional seeds. Both sets informed the later experiment, which uses entirely new families.

### First recipe

The model receives only the user messages and its own actions. WAIT advances half a second, with the risk of a sack. THROW releases to an eligible letter. The simulator adapts a subset of the team's prior Pocket Read 0.7.0 code. The training planner uses backward induction, grouping identical observed histories before choosing an action. It excludes sacks, near ties and duplicate conversations. Label permutations preserve target identity, time and reward. The full training file contains 2,146 conversations. The interactive environment supplies the supervision and closed-loop evaluation. We do not claim an online GRPO run.

## Sources

[2024 nflverse / nflfastR play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp), upstream NFL, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The three aggregate JSON files contain situation frequencies, expected point adjustments, completion rates and smoothed yards after catch. The 2025 season informed validation. No Big Data Bowl rows, identities or tracking frames are included. No endorsement is implied. [Option-order sensitivity](https://aclanthology.org/2024.findings-naacl.130/) motivated the paired control. Training and testing use synthetic trajectories. No external language model wrote the labels.

## Does receiver selection help at the same release time?

Run `python competition/pocket/target_check.py` after replay.py. For each coached play this CPU diagnostic replays the trained policy's waits, then changes only the final target to the receiver with the largest displayed gap. Ties use the first listed receiver. This holds timing and the pressure cue fixed. It measures target choice conditional on the adapter's timing. It cannot establish whether the model learned to manage pressure independently.

| Scenario group | Families | Trained EP | Widest EP | Change | 95% family interval |
|---|---:|---:|---:|---:|---:|
| all | 96 | 0.5255 | 0.4095 | +0.1160 | [0.0469, 0.1873] |
| familiar | 48 | 0.5088 | 0.3690 | +0.1398 | [0.0467, 0.2332] |
| reserved | 48 | 0.5423 | 0.4501 | +0.0922 | [-0.0099, 0.2011] |

All scenarios are held out. Familiar and reserved refer to concept and defensive shell combinations. These are exploratory cuts of the same 384 coached plays. The interval resamples 96 families overall or 48 in each subset, keeping all four variants together, with 10,000 draws and seed 4431. The data come from one training run. The logs and exact scores are in results/target_check.json and results/coached.
