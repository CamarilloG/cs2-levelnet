# CS2 LevelNet · Elo prediction from a single demo

**Estimate each player’s pre-match 5E Elo from one Counter-Strike 2 replay.** LevelNet runs offline on a CPU. You supply a completed Mirage `.dem` file. No player account, match history or known ratings are required.

[Download v1.0.0](https://github.com/CamarilloG/cs2-levelnet/releases/tag/v1.0.0) · [PDF](https://github.com/CamarilloG/cs2-levelnet/releases/download/v1.0.0/LevelNet-v1-CamarilloG.pdf) · [中文说明](README.zh-CN.md) · [Paper and six figures](paper/LevelNet.zh-CN.md) · [Citation](CITATION.cff) · [CamarilloG](https://github.com/CamarilloG)

**Licenses** · [Code and tests · Apache-2.0](LICENSE) · [Weights, vocabularies and normalization data · CC BY-NC 4.0](models/LICENSE) · [Report and figures · CC BY 4.0](paper/LICENSE)

Use the pretrained models for noncommercial purposes only. [Attribution and scope](LICENSING.md)

## Try it on a match

Clone the repository or extract the full release ZIP. In a Python 3.11 virtual environment, run these commands from the project root. The example uses two synthetic players to check the installed model.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements.txt
python verify_model.py
python -m levelnet.example
```

For a real match, supply a local, uncompressed 64-tick Mirage demo.

```bash
python -m levelnet match.dem --output scores.json
```

The CLI returns one JSON record per player, sorted by estimated Elo. `pred_elo` estimates the rating held before the match. `pred_rel` separately estimates the gap to the mean rating of eligible players in that match. The model sees the full replay, so both scores are retrospective estimates. Slots are local to a match. The default output omits player names and Steam IDs.

## What does a duel add?

A single match combines long stretches of movement with split-second duels. LevelNet samples movement at 8 Hz, preserves 64 Hz inputs around combat events and summarizes each round. A four-layer Transformer combines the three sequences for one player at a time.

![LevelNet combines movement, combat clips and round summaries for two rating estimates](paper/charts/levelnet-architecture.svg)

In separate training runs, removing combat clips raised test RMSE from 196.4 to 211.0 Elo compared with the full-round baseline. Training with all three branches and randomly sampling rounds reduced RMSE to 190.6. All three checkpoints below use the full match at inference.

## Three v1 checkpoints

| Checkpoint | Training matches | MAE ↓ | RMSE ↓ | Pearson r ↑ |
|---|---:|---:|---:|---:|
| [v1-crop40](models/v1-crop40/) · default | 8,962 | 148.0 | 190.6 | 0.890 |
| [v1-full-e12](models/v1-full-e12/) · full rounds | 8,962 | 151.8 | 196.4 | 0.884 |
| [v1-5k-e12](models/v1-5k-e12/) · smaller training set | 5,000 | 158.2 | 204.3 | 0.873 |

```bash
python -m levelnet match.dem --model v1-full-e12 --output baseline.json
python -m levelnet match.dem --model v1-5k-e12 --output small.json
python -m unittest discover -s tests -v
```

The original evaluation used 240 later matches and 1,990 eligible player-match observations on 5E Mirage. A player could appear in more than one split. These results describe pre-match rating estimation on that population. They do not establish long-term ability or detect cheating.

## Research materials

**LevelNet for CS2 — Estimating Pre-Match Elo from a Single Demo with Multi-Scale Behavioral Sequences**

CamarilloG · [Technical report in Chinese with English abstract](paper/LevelNet.zh-CN.md)

The report covers demo parsing, event alignment, temporal encoders, all 3,333,314 parameters and the evaluation protocol. This package contains [feature extraction](levelnet/features.py), [model code](levelnet/model.py), [CPU inference](levelnet/predict.py), pretrained weights and synthetic tests. It excludes the private match data, player labels and training pipeline. You can reproduce inference on your own demos. The original benchmark requires the held-out data.
