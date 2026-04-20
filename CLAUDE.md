# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

FAANTRA (Football Action ANticipation TRAnsformer) is a research codebase for anticipating ball-related actions in football broadcast videos. It adapts FUTR (Future Transformer) and T-DEED architectures for action anticipation on SoccerNet datasets.

## Environment Setup

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
pip install -r requirements.txt
```

Requires `ffmpeg` for frame extraction from videos. Tested with PyTorch from NVIDIA NGC containers.

## Dataset Setup

Two datasets are supported. Both require signing a SoccerNet NDA to get a download key.

**BAA (Ball Action Anticipation) dataset** — used for the SoccerNet challenge:
```bash
python setup_dataset_BAA.py --download-key {NDA_KEY}
python setup_dataset_BAA.py --help  # list extra options (resolution, paths, etc.)
```

**BAS (Ball Action Spotting 2024) dataset** — used in the published paper results:
```bash
python setup_dataset_BAS.py --download-key {NDA_KEY}
python setup_dataset_BAS.py --help
```

### First-time dataset preparation

Before training, set `store_mode: "store"` in the config, run `main.py`, then change back to `"load"` for all subsequent runs. This pre-processes clips and stores metadata.

## Training

```bash
python main.py {config-path} {model-name}
# Example:
python main.py config/SoccerNetBall/Base-Config-BAA.json my_model
```

Resume from checkpoint:
```bash
python main.py {config-path} {model-name} --checkpoint-path {checkpoint-path}
```

Training logs via Weights & Biases (`wandb_mode` in config: `"online"`, `"offline"`, or `"disabled"`).

## Evaluation

Models are auto-evaluated on the test set at the end of training. To evaluate a saved checkpoint manually:
```bash
python test.py {config-path} {checkpoint-path} {model-name} -s {split-name}
# split-name: train, val, test, challenge
```

## Architecture

### Core Model (`model/futr.py`)

The `FUTR` class is the main model:
1. **Backbone**: RegNetY (`rny002`/`rny004`/`rny006`/`rny008`) from `timm`, pretrained on ImageNet. The final classification layer is replaced with `nn.Identity()`.
2. **Temporal Shift**: Optional GSF or GSM modules inserted into the backbone via `model/T_Deed_Modules/shift.py`.
3. **Temporal Architecture**: Optional ED-SGP-Mixer layers (`model/T_Deed_Modules/modules.py`) for refined temporal features.
4. **Transformer**: Encoder-decoder (`model/extras/transformer.py`) with sinusoidal positional encoding.
5. **Output heads**:
   - `fc` — action class logits (anticipation)
   - `fc_len` — temporal offset regression
   - `fc_seg` — segmentation (auxiliary task, optional)
   - `fc_actionness` — binary actionness score (optional, replaces EOS)

Forward pass input: `(B, S, C, H, W)` frames. Augmentation and ImageNet standardization are applied inside the model.

### Training Modes

- **Standard**: `train.py` — trains on a single dataset.
- **Joint**: `train_dual.py` — joint training on two datasets simultaneously (e.g., BAS + BAA). Configured via `use_jointtrain: true` and `jointtrain` block in config.

### Dataset Pipeline

- `dataset/frame.py` — `ActionSpotDataset` loads frame clips, creates labels with optional anticipation/segmentation targets.
- `dataset/datasets.py` — `get_datasets()` factory: selects appropriate stride/overlap constants per dataset, constructs train/val datasets, optionally wraps them in `ActionSpotDatasetJoint`.
- `data/{dataset_name}/` — annotation JSON files (`train.json`, `val.json`, `test.json`, `challenge.json`) and `class.txt`.

### Configuration

All hyperparameters live in JSON config files (`config/SoccerNetBall/`). `opts.py` maps config fields to `args`. Key parameters:
- `obs_perc` / `pred_perc`: fraction of `clip_len` used for observation / anticipation
- `n_query`: maximum number of actions the model can predict (transformer decoder queries)
- `seg`: enable auxiliary segmentation task
- `anticipate`: enable anticipation head
- `actionness`: use actionness score instead of EOS token
- `CALF_matching`: use offset-based matching for loss calculation
- `excluded_classes`: remove trailing classes from `class.txt` (must be contiguous from the end)

### Evaluation Metrics

- `mAP@delta` (delta in seconds): temporal precision of predicted actions
- `mAP@inf`: whether action occurs anywhere in the anticipation window

The BAA challenge metric is the average of mAP@1, mAP@2, mAP@3, mAP@4, mAP@5, and mAP@Infty.
