# Pocket Read · White Circle Halo Competition

## Locked evaluation

Use the Halo 1.3.0 Hopper image from the pinned base and run from the checkout root. For the measured result use the following commands. The last two lines independently check release logs and simple instruction following.

```bash
bash competition/pocket/confirm.sh /tmp/confirmation saarbh/pocket-read-qwen-balanced-2026
python competition/pocket/locked.py /tmp/confirmation
python competition/pocket/retention.py saarbh/pocket-read-qwen-balanced-2026 /tmp/retention.json
```

For CPU replay on a clean checkout run the following commands. Use new directories to generate data.

```bash
python competition/pocket/export_receiver.py /tmp/receiver-data
python competition/pocket/locked.py competition/pocket/results/receiver_development --development
python competition/pocket/locked.py competition/pocket/results/receiver_confirmation
```

### Model decision

The rule in selection.md was recorded before the new training runs. On 288 validation plays, the balanced timing model earned 0.55620 and the candidate earned 0.56200 EP per play. The candidate won 2 seeds. Its gain on reserved combinations was +0.00404. Sacks changed from 0 to 0 and invalid actions from 0 to 0. We retained the balanced timing adapter. The weights recorded in selection.json were locked before either confirmation job started. The results directories preserve summaries, actions, training rewards and job receipts.

### Confirmation and limitations

The base and selected adapter each encountered the same 144 new families. The 576 episodes include both rotations and two letter assignments. Generation used greedy batch 32, up to 32 tokens per action. Paired change was +1.42872 EP, 95% family bootstrap interval [0.995155610130832, 1.9092952132159333]. On mutually valid plays the change was +0.35218. The difference from a scripted policy waiting for pressure or three seconds before throwing to the widest receiver was +0.14792, interval [0.06621909087789273, 0.23042511752679026]. Intervals reflect 10,000 resamples of whole families with seed 4431. The unassisted report includes a HOT or STABLE indicator. We did not vary the weights after checking these outcomes. On 64 simple prompts the base matched 62 answers and the selected adapter matched 62 after trimming whitespace. See retention.json for every response. This narrow check cannot establish general capability retention.

### Training and selection recipe

1. Follow the earlier supervised and online recipes below. The online stage loads the pinned pressure checkpoint in online.py. Its output is the balanced adapter. Stored artifacts use the exact pinned parent at each stage.
2. The [receiver curriculum and evaluation sets](https://huggingface.co/datasets/saarbh/pocket-read-receiver-2026/tree/1abbc1871850ef56f163118a7ea9e298361f1052) include 384 new training families, 72 validation families and 144 confirmation families. export_receiver.py checks for overlapping family fingerprints and exact compact opening prompts across stages.
3. To reproduce the candidate from the pinned balanced adapter, run the commands below. The candidate optimizes the probability-weighted utility of eligible receivers under a temperature of 2. We score every target at each release state, normalize utilities with Halo group-relative advantages and penalize low release confidence. A single pass uses 48 batches of eight histories, seed 7193. This extra stage is included in the selected model only when the development gate passes.

```bash
export PYTHONPATH="$PWD"
python competition/pocket/receiver.py /tmp/receiver
bash competition/pocket/select.sh /tmp/development saarbh/pocket-read-qwen-balanced-2026 saarbh/pocket-read-qwen-receiver-2026
python competition/pocket/locked.py /tmp/development --development
```

## Earlier experiments

Use the Halo 1.3.0 Hopper image pinned by the team's competition base. Run commands from the repository root. The supervised stage uses an unchanged Halo trainer. For the online stage see [Online timing experiment](#online-timing-experiment). Write outputs outside the repository.

## Reproduce the pressure experiment

```bash
python competition/pocket/pressure.py /tmp/pocket-data
python competition/pocket/separation.py /tmp/pocket-data
python -m unittest discover -s competition/pocket
python competition/pocket/halo_check.py
bash competition/pocket/train.sh
bash competition/pocket/compare.sh /tmp/pocket-results /tmp/pocket-output/checkpoint-*
```

Use a fresh container. For the latest evaluation alone run the command in the manifest. It loads the Hub adapter and the base model revision in evaluate.py. To score only the base, remove the adapter flag and its value from finetune.eval_command. Use new output directories. For an offline CPU audit run the following from the checkout.

```bash
python competition/pocket/replay.py competition/pocket/results
python competition/pocket/control.py
```

The replay checks every recorded action and recomputes the scores. Its 10,000 paired bootstrap draws resample whole families with seed 4431. They measure scenario variation under fixed weights. The two scripted controls choose maximum current separation immediately or after waiting until the pocket reads HOT or the clock reaches three seconds.

## Why change the report?

Our first policy often waited through contact. We retained the original physics, action grammar and expected points grader. The shorter report gives both policies down, distance, rush geometry, the nearest defender and how quickly the gap is changing. HOT means visible pressure is at least 0.4. It uses current geometry alone. WAIT remains legal until the ordinary time limit. There is no action override at inference.

Training starts from the base model. For each of 240 new families, the planner considers eight hidden combinations of rotation, protection and coverage technique. Backward induction averages returns within indistinguishable histories. The teacher follows the plan until visible pressure reaches 0.4 or the clock reaches three seconds, then uses the best immediate throw. Four worlds per family enter demonstration generation. We permute the letters, replay the same physical choices, discard sacks and deduplicate dialogues. Halo trains on assistant turns in 1,154 examples for three epochs with seed 8201. This is supervised imitation in an interactive environment.

We first evaluated the revised weights without advice on seeds 178021, 210967 and 253067. To repeat that comparison, add `--unassisted` to both evaluate.py calls in compare.sh. The resulting sacks motivated one more test, with weights frozen. The coached comparison uses a new set of families and tells both models to throw when visible pressure is high. No target is supplied. The note changes no legal action, transition or score. Since the families changed, this is not a causal estimate of the effect of advice.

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

## Online timing experiment

Can the quarterback manage the pocket without the instruction to throw? All three policies get the same compact field report, including the HOT or STABLE label computed from current rush geometry. They receive no coaching sentence and may take any legal action. This measures response to an explicit pressure indicator. It does not test whether the model can infer pressure from raw coordinates alone.

### Reproduction

Use the same pinned Halo 1.3.0 checkout and Hopper image as above. Start from the trained pressure adapter pinned in online.py. From the repository root on one H200 run the following commands, using the two Hub IDs shown.

```bash
export PYTHONPATH="$PWD"
python competition/pocket/rush_data.py /tmp/rush-data
python competition/pocket/online.py --balanced /tmp/new-adapter
bash competition/pocket/blind.sh /tmp/blind saarbh/pocket-read-qwen-pressure-2026 saarbh/pocket-read-qwen-balanced-2026
python competition/pocket/online_report.py /tmp/blind
```

The blind.sh command reproduces the comparison from saved weights. To score a local retraining, replace the last argument to blind.sh with /tmp/new-adapter. Generation is greedy with batch size 16, a 32-token cap per decision, and at most seven decisions. The evaluation uses 32 new families for each seed 634217, 735029 and 846137. It starts from the first observation and scores all plays. The online report verifies action logs against the simulator and resamples whole families. For a CPU audit use the saved results path instead of /tmp/blind.

### Method

We sampled 240 histories from 207 new training families, half high pressure and half stable. Prefixes follow WAIT until high pressure or 2.5 seconds. The training algorithm updates the timing decision with a single on-policy gradient step per batch, using Halo's group_relative_advantages on the actual final change in expected points. Each group has eight samples of WAIT or THROW, restricted to their first distinctive tokens at temperature 3 after the ACTION prefix. The model generates the receiver and subsequent actions greedily. Identical continuations within a batch are reused. Only the binary timing action contributes to the policy gradient. This is a custom single-device training loop using Halo's advantage function, separate from Halo's distributed GRPO trainer.

We use 30 batches of eight histories, seed 9127, an advantage standard deviation floor of 0.15 and gradient clipping at 1. The first trial optimized reward alone. The balanced recipe adds a classification loss to preserve waiting in stable states and encourage a release in high pressure. Its labels follow the alternating order checked by rush_data.py. It uses 0.35 times the group-relative loss plus cross-entropy on the two logits at temperature 2. This auxiliary signal encodes a timing heuristic. No action is forced during evaluation. Results reflect one training seed and synthetic outcomes.

### Results without the coaching note

[Online training and evaluation data](https://huggingface.co/datasets/saarbh/pocket-read-rush-2026/tree/622a680fca30b988733470c6f8e6c13f9718a8b7). The supervised starting checkpoint is [saarbh/pocket-read-qwen-pressure-2026](https://huggingface.co/saarbh/pocket-read-qwen-pressure-2026). The online checkpoint is [saarbh/pocket-read-qwen-balanced-2026](https://huggingface.co/saarbh/pocket-read-qwen-balanced-2026). Run `python competition/pocket/online_report.py competition/pocket/results/balanced/blind` to verify the comparison.

| Recipe | Base EP | Supervised EP | Online EP | Online sacks | Mean waits | Change vs supervised | 95% family interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| rl | -0.81801 | 0.26793 | 0.47216 | 0 | 1.00 | +0.20423 | [0.06500, 0.34943] |
| balanced | -0.81801 | 0.26793 | 0.55595 | 0 | 4.66 | +0.28802 | [0.18748, 0.39997] |

The reward-only trial (rl) waited exactly once per play on average. Reproduce it without --balanced and use saarbh/pocket-read-qwen-rush-2026 in the comparison. The earlier coached and unassisted experiments used different families. Compare policies within each matched set. The previous adapter took 76 sacks. The base returned 28 invalid decisions and the balanced adapter returned 0. On 356 plays with valid actions from both, the balanced adapter gained +0.34203 EP relative to base.

Run `python competition/pocket/timing.py` for the two scripted controls. Waiting once and throwing to the widest receiver earned 0.24776 EP. Waiting for high pressure or three seconds and then taking the widest receiver earned 0.45001 EP. The balanced policy's paired difference from that second rule was +0.10593 EP, with 95% interval [0.03321, 0.17789]. This comparison uses 10,000 paired bootstrap draws over whole families.
