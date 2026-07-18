# SiteGuard AI

SiteGuard AI is a construction-site PPE detection project built around a custom Ultralytics YOLO detector. It detects workers, hardhats, safety vests, and related violation classes, then reports helmet and vest compliance per worker.

## Demo

The web UI can toggle annotation groups independently. This run has mask detection turned off and only people, helmets, and safety vests enabled. SiteGuard detected all four workers with their helmets and vests, producing a 100% compliance score.

![SiteGuard web UI demo](docs/assets/siteguard-demo.png)

Annotated output from SiteGuard:

![SiteGuard annotated construction-site result](docs/assets/siteguard-output.jpg)

## Dataset Findings

The local dataset was inspected before implementation.

- Dataset root: `dataset/css-data`
- Format: YOLO object detection labels, one `.txt` per image, rows as `class x_center y_center width height`
- Splits: `train`, `valid`, `test`
- Image-label matching: clean, no missing labels, no orphan labels
- Malformed label rows: `0`
- Existing old artifacts: `dataset/results_yolov8n_100e/.../best.pt`, `last.pt`, and `yolov8n.pt`
- Chosen approach: train all 10 dataset classes so `Person`, positive PPE, and explicit violation classes stay available. The app/report focuses on `Hardhat`, `NO-Hardhat`, `Safety Vest`, `NO-Safety Vest`, and `Person`.
- Note: the dataset and model weights are intentionally not committed to Git. Place the YOLO dataset at `dataset/css-data` and trained weights at `runs/detect/siteguard-yolov8s/weights/best.pt` or set `SITEGUARD_MODEL`.

Class map:

```text
0 Hardhat
1 Mask
2 NO-Hardhat
3 NO-Mask
4 NO-Safety Vest
5 Person
6 Safety Cone
7 Safety Vest
8 machinery
9 vehicle
```

Split counts:

| Split | Images | Labels |
| --- | ---: | ---: |
| train | 2605 | 2605 |
| valid | 114 | 114 |
| test | 82 | 82 |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

PyTorch sees the local GPU as `NVIDIA GeForce RTX 4070 SUPER`; the scripts use CUDA device `0` when `--device auto` is selected.

## Dataset Inspection

```powershell
python scripts\inspect_dataset.py
python scripts\validate_dataset.py
python scripts\prepare_dataset.py
```

`configs/dataset.yaml` points to the local Roboflow-style split. Run `prepare_dataset.py` if you want to rewrite it with absolute paths.

## Training

Baseline:

```powershell
python scripts\train.py --model yolov8n.pt --epochs 80 --imgsz 640 --device auto
```

Recommended run for the RTX 4070 Super:

```powershell
python scripts\train.py --model yolov8s.pt --epochs 120 --imgsz 640 --device auto
```

Stronger run if memory allows:

```powershell
python scripts\train.py --model yolov8m.pt --epochs 120 --imgsz 768 --device auto
```

After training, copy the best checkpoint into the app model path:

```powershell
Copy-Item runs\detect\siteguard-yolov8s\weights\best.pt models\best.pt
```

## Evaluation

```powershell
python scripts\evaluate.py --model models\best.pt --split test --device auto
```

The evaluator prints precision, recall, mAP50, mAP50-95, and an F1 estimate. Ultralytics also writes plots such as confusion matrix and PR/F1 curves in the validation run folder.

## Inference

```powershell
python scripts\predict.py --model models\best.pt --source dataset\source_files\source_files\construction-safety.jpg --device auto
```

Outputs are written to `sample_outputs/`.

## Backend

```powershell
uvicorn app.backend.main:app --reload --host 0.0.0.0 --port 8000
```

Endpoints:

- `GET /health`
- `POST /detect/image` with multipart field `file`
- `POST /report` with a detection JSON payload
- `GET /outputs/{filename}`

If `models/best.pt` is not present, the API can temporarily fall back to the old downloaded `results_yolov8n_100e` checkpoint for demo use. Train a fresh model for final results.

## Frontend

```powershell
cd app\frontend
npm install
npm run dev
```

Open the Vite URL, usually `http://localhost:5173`. Set `VITE_API_BASE` if the backend runs somewhere else.

## Violation Logic

When `Person` detections are available, SiteGuard associates PPE to each worker if the PPE center lies inside the person box or if IoU with the person box is at least `0.02`.

- Missing helmet: no associated `Hardhat`, or an associated `NO-Hardhat`
- Missing safety vest: no associated `Safety Vest`, or an associated `NO-Safety Vest`
- Compliance score: detected required PPE items divided by `2 * workers`, reported as a percentage

If no `Person` detections exist, the backend falls back to direct PPE and violation class counts and notes that limitation in the response.

## Metrics

Latest local YOLOv8s training result:

| Model | Image Size | Split | Precision | Recall | mAP50 | mAP50-95 | F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Existing downloaded YOLOv8n checkpoint | 640 | test | 0.857 | 0.695 | 0.749 | 0.452 | 0.768 |
| YOLOv8s recommended | 640 | valid | 0.933 | 0.805 | 0.870 | 0.597 | 0.866 |

The existing checkpoint is useful as a reference and API smoke-test model, but it is not treated as the final project model. Train a fresh run and copy its `best.pt` to `models/best.pt`.

## Screenshots and Outputs

Demo assets live in `docs/assets/`. Generated prediction outputs from the API are written to `app/backend/outputs/` and are ignored by Git.
