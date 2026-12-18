# 🧠 YOLOv5 Training Pipeline — Custom COCO Subset

The training side of my NCT 2025 capstone: a full pipeline for preparing data, training, and evaluating a YOLOv5s model on a custom, class-balanced subset of COCO — trained locally on an RTX 3050 (6GB).

> 🚀 Looking for the deployed version? The trained model is served as a live REST API in **[OD-Model](https://github.com/7efnawi/OD-Model)**.

## ✨ Highlights

- **Custom dataset** — grew from 30% to ~60% of COCO, balanced across all 80 classes, in YOLO format
- **Trained on limited hardware** — RTX 3050 6GB; batch size tuned down from 16 → 4 to fit memory
- **50 epochs + continued training** from the best checkpoint
- **Tracked with TensorBoard** — training curves and evaluation in `runs/`

## 📊 Results

| | |
|---|---|
| Base model | YOLOv5s |
| Image size | 640×640 |
| Classes | 80 (COCO) |
| mAP@0.5 | ~0.54+ |
| Precision | ~0.63 |
| Recall | ~0.47+ |

## 🛠 Tech Stack

Python · YOLOv5 (PyTorch) · TensorBoard · CUDA (RTX 3050)

## 🚀 Setup

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
pip install tensorboard==2.10.1 numpy==1.23.5   # versions that worked with my setup
```

Dataset: images + YOLO-format labels in `train2017` / `val2017`, balanced across classes, configured via `data/MY_coco_yolov5.yaml`.

## 🏋️ Train

```bash
# Train on 60% of the dataset
python train.py --img 640 --batch 4 --epochs 50 \
  --data data/MY_coco_yolov5.yaml \
  --weights yolov5s.pt --device 0

# Resume from best checkpoint
python train.py --weights runs/train/exp6/weights/best.pt \
  --data data/MY_coco_yolov5.yaml --device 0
```

## 🔍 Inference

```bash
# On an image
python detect.py --weights runs/train/exp6/weights/best.pt \
  --source path/to/image.jpg --conf 0.4 --device 0

# On webcam
python detect.py --weights runs/train/exp6/weights/best.pt \
  --source 0 --conf 0.4 --device 0
```

## 📈 Monitor

```bash
tensorboard --logdir runs/train   # http://localhost:6006
```

## 💡 Known Issues & Fixes

- **OMP error** — `set KMP_DUPLICATE_LIB_OK=TRUE` before training
- **NumPy `bool8` error** — pin `numpy==1.23.5`
- **TensorBoard compatibility** — pin `tensorboard==2.10.1` (matches TensorFlow-GPU 2.10)

## 📄 License

MIT · Capstone Project — NCT 2025
