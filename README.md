# Real-Time Retail Product Recognition for Self-Checkout

COSC-4117EL-01 Artificial Intelligence, Fall 2026, Assignment 3, Group 6
(Qingdong Wu, Yuhang Zhao)

This project classifies eight retail products (cereal, chips, juice, milk, soda, umbrella, bottled water and a reusable water bottle) in real time from a webcam feed. It uses ResNet18 transfer learning and is built on the course sample code (`CNN_ResNet_Sample.py`). For the bonus part, it also compares ResNet18 against YOLOv8n-cls.

## Product classes

Classes are listed in alphabetical order, which is the order the model uses:

| ID | Class | Image source (folder in `raw/`) |
|---|---|---|
| 0 | `cereal` | Freiburg Groceries (`freiburg/CEREAL`) |
| 1 | `chips` | Roboflow, Lay's chips (`roboflow/CHIPS`) |
| 2 | `juice` | Freiburg Groceries (`freiburg/JUICE`) |
| 3 | `milk` | Freiburg Groceries (`freiburg/MILK`) |
| 4 | `soda` | Freiburg Groceries + Wikimedia Commons Coca-Cola photos (`freiburg/SODA`, `commons/SODA`) |
| 5 | `umbrella` | Roboflow, portable umbrella (`roboflow/UMBRELLA`) |
| 6 | `water` | Freiburg Groceries (`freiburg/WATER`, bottled mineral water) |
| 7 | `water_bottle` | Roboflow, reusable water bottle (`roboflow/WATER_BOTTLE`) |

## Files

| File | Purpose |
|---|---|
| `COSC_4117EL_A3_G6-setup.py` | Installs dependencies and creates `dataset/<split>/<class>/` and `outputs/`. |
| `COSC_4117EL_A3_G6-main.py` | Handles data collection, ResNet18 training and evaluation, the real-time demo, and the YOLO bonus comparison. |

The comments in `-main.py` tag each part as `[SAMPLE]` (kept from the course sample), `[MODIFIED]` (changed from the sample, with the reason) or `[NEW]` (added by the group).

Only the two `.py` files and the PDF report are submitted. Do not upload a ZIP file.

## 1. Set up the environment

You can optionally create a virtual environment first:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Then run the setup script:

```bash
python COSC_4117EL_A3_G6-setup.py                 # install packages and create folders
python COSC_4117EL_A3_G6-setup.py --skip-install  # create folders only
python COSC_4117EL_A3_G6-setup.py --skip-yolo     # skip the bonus YOLO package
```

## 2. Prepare the data

All images come from public sources and are stored in this repository under `raw/`, so no download or webcam collection is needed:

- **Freiburg Groceries Dataset** (Jund et al., 2016, [arXiv:1611.05799](https://arxiv.org/abs/1611.05799)): hand-picked single-product photos for cereal, juice, milk, soda and water (`raw/freiburg/`).
- **Roboflow Universe** (CC BY 4.0): Lay's chips ([mehar/lays-txw7q](https://universe.roboflow.com/mehar/lays-txw7q)), portable umbrella ([yuhang-zhao-jsipm/portable-umbrella-etxht-ia8lt](https://universe.roboflow.com/yuhang-zhao-jsipm/portable-umbrella-etxht-ia8lt)) and water bottle ([yuhang-zhao-jsipm/water-bottle-detection-b9fu2-maled](https://universe.roboflow.com/yuhang-zhao-jsipm/water-bottle-detection-b9fu2-maled)) (`raw/roboflow/`, see `raw/roboflow/attribution.csv`).
- **Wikimedia Commons** (CC BY-SA / CC0): 12 Coca-Cola photos added to `soda` (`raw/commons/SODA`, author and link of each image in `raw/commons/attribution.csv`; downloaded with `fetch_commons_images.py`).

`prepare` keeps 30 images per class and splits them 60 / 20 / 20 (18 / 6 / 6 per class, stratified, with a fixed seed per class):

```bash
python COSC_4117EL_A3_G6-main.py prepare --val 0.2 --test 0.2
```

The exact split is saved in `outputs/public_data_split.csv`. Before training, every training image is also saved as 90°, 180° and 270° rotated copies in `outputs/rotated_dataset/` (144 x 4 = 576 images). ResNet18 and YOLOv8n-cls are both trained on this same set.

### Optional: add webcam images

The `collect` command can still save webcam images of the green box (keys: `c` capture one image, `a` toggle automatic capture, `q` quit), but the reported results do not use any webcam images:

```bash
python COSC_4117EL_A3_G6-main.py collect --class-name soda --split train --num 20
```

## 3. Train ResNet18

```bash
python COSC_4117EL_A3_G6-main.py train --unfreeze-last-block
```

This is the setting used in the report: the classifier (fc) is trained first, and layer4 is unfrozen at epoch 11 with the learning rate reduced to 0.0001. Without `--unfreeze-last-block`, only the fc layer is trained.

Options:

- `--unfreeze-last-block`: fine-tune layer4 in the second half of training
- `--epochs`: default 20
- `--batch-size`: default 8
- `--lr`: default 0.001

Outputs:

- `outputs/resnet18_retail_best.pth`: best validation model, with the class order stored in it
- `outputs/resnet_training_history.csv`
- `outputs/resnet_training_curves.png`

## 4. Evaluate on the test set

```bash
python COSC_4117EL_A3_G6-main.py evaluate
```

Outputs:

- `outputs/resnet_metrics.csv`: per-class precision, recall, F1 and support, plus the macro average
- `outputs/resnet_summary.csv`: accuracy, macro P/R/F1, mean latency (ms/image), maximum FPS, parameter count, device
- `outputs/resnet_confusion_matrix.png`

## 5. Real-time demo

```bash
python COSC_4117EL_A3_G6-main.py realtime            # live demo
python COSC_4117EL_A3_G6-main.py realtime --record   # also save the window to outputs/recordings/*.mp4
```

The defaults are the settings used in the demo videos: `--threshold 0.75`, `--smooth 10` and `--min-change 0.06` (empty-box check). Keep the green box empty for about a second at the start so the background can be recorded.

The demo shows the product name and confidence, the model latency and the FPS. Probabilities are averaged over the last `--smooth` frames. When the confidence is below `--threshold`, the box turns red and the customer is asked to reposition the product. Keys: `s` save a screenshot, `b` record the empty background again, `q` quit.

## 6. Bonus: compare ResNet18 with YOLO

YOLOv8n-cls is trained on the same rotated training set (`outputs/rotated_dataset/`) for the same number of epochs, so no bounding-box annotation is needed and both models are tested on the same images.

```bash
python COSC_4117EL_A3_G6-main.py train-yolo                 # --epochs 20 --batch-size 8
python COSC_4117EL_A3_G6-main.py evaluate --model yolo
python COSC_4117EL_A3_G6-main.py realtime --model yolo     # add --record to save a video
python COSC_4117EL_A3_G6-main.py compare
```

Outputs:

- `outputs/yolov8n_cls_retail/weights/best.pt`
- `outputs/yolo_metrics.csv`, `outputs/yolo_summary.csv`, `outputs/yolo_confusion_matrix.png`
- `outputs/resnet_vs_yolo_comparison.csv` and `.png`: measured accuracy, P/R/F1, latency and parameter counts for both models

## 7. Report and video

1. Copy the results from `outputs/` into the report `COSC_4117EL_A3_G6.pdf`.
2. Record the demo, upload it to YouTube and put the link in the report.

The video should show:

- the setup
- the products being recognized
- live predictions with confidence and FPS
- at least one low-confidence or misclassified case
- the YOLO comparison

## Generative AI statement

The initial code structure was drafted with Doubao. Claude (Anthropic) was then used to rebuild the code on the course sample and to write the data preparation, training, evaluation, real-time (empty-box check, smoothing, Unknown threshold, recording) and YOLO comparison parts. The group reviewed and tested all generated code. This use is acknowledged in the code comments and in the report, as the assignment requires.
