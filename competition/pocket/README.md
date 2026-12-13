# Pocket Read · White Circle Halo Competition

Use the Halo 1.3.0 Hopper image pinned by the team's competition base. Run commands from the repository root. The code uses an unchanged Halo trainer. Write outputs outside the repository.

## Reproduce

```bash
python competition/pocket/data.py /tmp/pocket-data
python competition/pocket/verify.py /tmp/pocket-data
python -m unittest discover -s competition/pocket
bash competition/pocket/train.sh
bash competition/pocket/compare.sh /tmp/pocket-results /tmp/pocket-output/checkpoint-*
```

Use a clean container. The generator creates a new directory of JSONL files and refuses to overwrite existing data. The same files are in the Hugging Face dataset named in the manifest. The training script verifies the training digest and runs one epoch of Halo LoRA SFT on the assistant turns. For scoring alone, pass the manifest's adapter ID to compare.sh instead of the local checkpoint. To score only the base run `python competition/pocket/evaluate.py --out /tmp/base`. Add `--adapter REPO_OR_DIRECTORY` to score a checkpoint. Use a different output directory per run.

## What is learned

The model receives only the user messages and its own actions. WAIT advances half a second, with the risk of a sack. THROW releases to an eligible letter. The simulator adapts a subset of the team's prior Pocket Read 0.7.0 code. The training planner uses backward induction, grouping identical observed histories before choosing an action. It excludes sacks, near ties and duplicate conversations. Label permutations preserve target identity, time and reward. The full training file contains 2,146 conversations. The interactive environment supplies the supervision and closed-loop evaluation. We do not claim an online GRPO run.

## Evaluation

Use 12 new families per seed. Half use held-out concept and defensive shell combinations. Each family starts at 0.5 seconds and contributes two rotations, each played twice with target letters permuted. The evaluation alternates protection and coverage technique by family. Neither hidden assignments nor the planner are sent to the model. The evaluation includes all 144 episodes, with 36 independent families. The headline is mean expected points after the play minus expected points at the snap. Malformed actions incur −14 EP. Report validity separately because reducing invalid actions alone can materially improve this metric. Receiver consistency counts paired throws to the same player at the same time divided by all pairs. Constant strategies can score well on consistency alone.

## Sources

[2024 nflverse / nflfastR play-by-play](https://github.com/nflverse/nflverse-data/releases/tag/pbp), upstream NFL, adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The three aggregate JSON files contain situation frequencies, expected point adjustments, completion rates and smoothed yards after catch. The 2025 season informed validation. No Big Data Bowl rows, identities or tracking frames are included. No endorsement is implied. [Option-order sensitivity](https://aclanthology.org/2024.findings-naacl.130/) motivated the paired control. Training and testing use synthetic trajectories. No external language model wrote the labels.
