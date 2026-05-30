# tennis-ball-tracking

Tennis-ball localization in match video, attacked two ways and written up.
Consolidates the deliverables of **MAC5921 – Deep Learning (USP)** Tarefas 3 and 4
(author: Henrique Abe Fukushima, NUSP 13682465) into a single repository for further work.

The problem: locate the ball, frame-by-frame, in broadcast tennis footage. The ball
is small, fast, often motion-blurred, sometimes occluded — a textbook *tiny-object*
tracking problem.

## Layout

| Path | What it is | Framework |
|---|---|---|
| `tarefa3-yolo-detection/` | Single-frame **detection** baseline using YOLOv5-nano (Tarefa 3) | Ultralytics / PyTorch |
| `tarefa4-tracknet-reproduction/` | PyTorch reproduction of **TrackNet** for temporal **tracking** (Tarefa 4) | PyTorch |
| `report/` | LaTeX paper for Tarefa 4 — methodology, results, discussion | LaTeX |

The two implementations are independent code-wise (no shared modules) — they are
two *approaches* to the same problem rather than two stages of a pipeline. The
report explicitly frames Tarefa 4 as deepening the Tarefa 3 study.

## Tarefa 3 — YOLOv5 detection

- Dataset: Roboflow public *tennis-ball-detection-1* (already vendored under
  `tarefa3-yolo-detection/tennis-ball-detection-1/`, train/valid/test splits).
- Model: YOLOv5-nano via Ultralytics, with four experimental configs in `configs/`
  (`baseline`, `yolov5s`, `augmented`, `tuned`).
- Entry point: `train_ball_detector.ipynb`.
- Output: bounding box per frame (no temporal awareness).
- Setup uses `uv` (`pyproject.toml`, `uv.lock`, `.python-version` pinned).
- If re-pulling the dataset via the Roboflow API, copy `.env.example` to `.env`
  and fill in `ROBOFLOW_API_KEY` (the local key was rotated out of git history).

```bash
cd tarefa3-yolo-detection
uv sync
uv run jupyter lab  # open train_ball_detector.ipynb
```

## Tarefa 4 — TrackNet reproduction

- Paper: Huang et al., *TrackNet: A Deep Learning Network for Tracking High-speed
  and Tiny Objects in Sports Applications*, AVSS 2019.
- Dataset: **not vendored** (281 MB exceeds GitHub limits). Download the
  "Unofficial TrackNet Tennis" dataset from Kaggle:
  <https://www.kaggle.com/datasets/sofuskonglevoll/tracknet-tennis> and place
  the archive at `tarefa4-tracknet-reproduction/data/raw/tracknet-tennis.zip`.
  10 games, 95 clips, 19 835 frames; 1280×720 → 640×360 for training.
- Model: VGG16-style encoder-decoder, 9-channel input (3 stacked RGB frames),
  **256-channel heatmap** output, CrossEntropy per pixel, Adadelta lr=1.0.
- Entry point: `notebooks/tracknet.ipynb` — model, dataset, training, eval all
  inline.
- Supporting tutorial: `instructions/Reproducing_TrackNet_with_PyTorch__Tutorial_and_Guide.pdf`.

```bash
cd tarefa4-tracknet-reproduction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab  # open notebooks/tracknet.ipynb
```

## Reproduced results (Tarefa 4)

Trained 30 epochs × 200 iters on an Acer Nitro 5 (32 GB RAM, 16 cores). A full
data pass would need ≈70 epochs — the reproduction is deliberately undertrained.

| Model | Precision | Recall | F1 | Mean position error |
|---|---|---|---|---|
| TrackNet Model II (paper)     | 99.8 % | 96.6 % | 98.2 % | — |
| **Reproduction (this repo)**  | **99.9 %** | **35.7 %** | **52.5 %** | **2.47 px** |

When the model fires, it is essentially never wrong (1 FP / 1935 TP on 5547
samples); it just fails to fire often (3492 FN). Loss curve still decreasing at
epoch 30 — recall is undertraining-bound, not architecture-bound. See
`report/sections/results.tex` for the full discussion.

## Known follow-ups (for the next agent)

These are the highest-leverage improvements identified in the analysis of the
reproduction; none have been done yet.

1. **Sweep heatmap threshold** and plot a PR curve — precision 99.9 % / recall
   35.7 % strongly suggests the argmax threshold is over-conservative. Cheapest
   win.
2. **Train longer.** Loss had not plateaued at epoch 30. Aim for ≥70 epochs
   (one full pass) and ideally more.
3. **Increase batch size.** Currently 1 — likely 2–4 fits in 32 GB at 640×360,
   accelerating wall-clock per epoch.
4. **Direct Tarefa 3 ↔ Tarefa 4 comparison** on a common test split with one
   shared metric (e.g. "ball located within N px of GT"). The intro of the
   report sets this up but the comparison is never actually closed.
5. **Refactor the TrackNet notebook into modules** (`model.py`, `dataset.py`,
   `train.py`, `eval.py`) + pinned seed + config file — currently 1111 lines in
   one notebook, hard to iterate on.

## Provenance

This repo was consolidated from three sources (all preserved upstream):

- `henriquefukushima/tracknet-reproduction` (TrackNet implementation)
- `henriquefukushima/mac5921-deep-learning` (`/3_CV` subdir → Tarefa 3 YOLO work)
- Local LaTeX project `MAC5921___Tarefa_4/` (course report)

Two secrets were excluded from the consolidation: `kaggle.json` (Kaggle API token)
and `.env` containing `ROBOFLOW_API_KEY`. Treat them as compromised and rotate
before any further use — the values were previously kept in working copies
outside git.
