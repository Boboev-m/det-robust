"""
train_ultralytics.py

Fine-tunes YOLOv8n or RT-DETR-L (Ultralytics) on the 7-class BDD100K training split, with the settings
used in the paper (taken from the runs' args.yaml): 640 px, patience 10, seed 42, close_mosaic 10,
optimizer 'auto', lr0 0.01, weight decay 0.0005, default Ultralytics augmentation.

  python 03_training/train_ultralytics.py --model yolov8n  --data data/bdd100k_yolo/bdd100k.yaml   # 50 epochs, batch 16
  python 03_training/train_ultralytics.py --model rtdetr-l --data data/bdd100k_yolo/bdd100k.yaml   # 50 epochs, batch 8

(The paper's RT-DETR-L run stopped by early stopping after 26 epochs; best epoch 16.)
Edit the 'path:' line of bdd100k.yaml (written by prepare_yolo_bdd100k.py) to your local folder first.
"""
import argparse

from ultralytics import RTDETR, YOLO

CFG = {
    "yolov8n": dict(weights="yolov8n.pt", cls=YOLO, batch=16, name="yolov8n_bdd100k"),
    "rtdetr-l": dict(weights="rtdetr-l.pt", cls=RTDETR, batch=8, name="rtdetr_l_bdd100k"),
}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=CFG, required=True)
    p.add_argument("--data", default="data/bdd100k_yolo/bdd100k.yaml")
    p.add_argument("--project", default="runs/bdd100k_finetune_final")
    p.add_argument("--epochs", type=int, default=50)
    a = p.parse_args()
    c = CFG[a.model]
    model = c["cls"](c["weights"])
    model.train(data=a.data, epochs=a.epochs, patience=10, batch=c["batch"], imgsz=640, seed=42,
                lr0=0.01, weight_decay=0.0005, close_mosaic=10, optimizer="auto",
                project=a.project, name=c["name"], workers=4, pretrained=True)
