import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image, ImageOps

from ultralytics import YOLO, RTDETR

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights,
)

from torchvision.transforms.functional import pil_to_tensor
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead


# ============================================================
# CONFIGURATION
# ============================================================

DEFAULT_CONF = 0.25

BDD100K_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
]

BDD100K_CATEGORIES = [
    "__background__",
    *BDD100K_CLASSES,
]

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}


# ============================================================
# DEVICE
# ============================================================

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================
# LOAD MODELS
# ============================================================

def load_models(
    device,
    selected_models,
    yolo_weights="yolov8n.pt",
    rtdetr_weights="rtdetr-l.pt",
    faster_weights_path=None,
    retina_weights_path=None,
):
    print("\nLoading models...")

    models = {}

    faster_categories = None
    retina_categories = None

    # ========================================================
    # YOLOv8
    # ========================================================

    if "yolov8n" in selected_models:

        print(
            f"Loading YOLOv8n from:\n"
            f"{yolo_weights}"
        )

        yolo = YOLO(
            yolo_weights
        )

        models["yolov8n"] = yolo

    # ========================================================
    # RT-DETR
    # ========================================================

    if "rtdetr-l" in selected_models:

        print(
            f"Loading RT-DETR-L from:\n"
            f"{rtdetr_weights}"
        )

        rtdetr = RTDETR(
            rtdetr_weights
        )

        models["rtdetr-l"] = rtdetr

    # ========================================================
    # FASTER R-CNN
    # ========================================================

    if "faster_rcnn" in selected_models:

        # ----------------------------------------------------
        # Fine-tuned BDD100K Faster R-CNN
        # ----------------------------------------------------

        if faster_weights_path is not None:

            print(
                "Loading fine-tuned Faster R-CNN from:\n"
                f"{faster_weights_path}"
            )

            # Build the same architecture used during training.
            #
            # weights=None because the checkpoint contains
            # the full trained state_dict.
            faster_rcnn = fasterrcnn_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                min_size=640,
                max_size=1024,
                box_score_thresh=0.001,
            )

            in_features = (
                faster_rcnn
                .roi_heads
                .box_predictor
                .cls_score
                .in_features
            )

            # Background + 7 BDD100K classes
            faster_rcnn.roi_heads.box_predictor = (
                FastRCNNPredictor(
                    in_features,
                    len(BDD100K_CLASSES) + 1,
                )
            )

            checkpoint = torch.load(
                faster_weights_path,
                map_location=device,
                weights_only=False,
            )

            # Your training script saved a dictionary containing:
            # checkpoint["model_state_dict"]
            if (
                isinstance(checkpoint, dict)
                and "model_state_dict" in checkpoint
            ):
                state_dict = checkpoint[
                    "model_state_dict"
                ]

                checkpoint_epoch = checkpoint.get(
                    "epoch",
                    "unknown",
                )

                print(
                    f"Checkpoint epoch: "
                    f"{checkpoint_epoch}"
                )

            else:
                # Allows direct state_dict checkpoints too.
                state_dict = checkpoint

            faster_rcnn.load_state_dict(
                state_dict
            )

            faster_categories = (
                BDD100K_CATEGORIES
            )

            print(
                "Fine-tuned Faster R-CNN "
                "loaded successfully."
            )

        # ----------------------------------------------------
        # Original zero-shot COCO Faster R-CNN
        # ----------------------------------------------------

        else:

            print(
                "Loading original COCO "
                "Faster R-CNN..."
            )

            pretrained_weights = (
                FasterRCNN_ResNet50_FPN_Weights.DEFAULT
            )

            faster_rcnn = (
                fasterrcnn_resnet50_fpn(
                    weights=pretrained_weights,
                    box_score_thresh=0.001,
                )
            )

            faster_categories = (
                pretrained_weights
                .meta["categories"]
            )

        faster_rcnn.to(
            device
        )

        faster_rcnn.eval()

        models[
            "faster_rcnn"
        ] = faster_rcnn
    # ========================================================
    # RETINANET
    # ========================================================

    if "retinanet" in selected_models:

        # ----------------------------------------------------
        # Fine-tuned BDD100K RetinaNet
        # ----------------------------------------------------

        if retina_weights_path is not None:

            print(
                "Loading fine-tuned RetinaNet from:\n"
                f"{retina_weights_path}"
            )

            # Build same architecture used during training.
            retinanet = retinanet_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                min_size=640,
                max_size=1024,
                score_thresh=0.001,
            )

            in_channels = (
                retinanet.backbone.out_channels
            )

            num_anchors = (
                retinanet.anchor_generator
                .num_anchors_per_location()[0]
            )

            # Background/unused + 7 BDD100K classes
            retinanet.head.classification_head = (
                RetinaNetClassificationHead(
                    in_channels=in_channels,
                    num_anchors=num_anchors,
                    num_classes=len(BDD100K_CLASSES) + 1,
                )
            )

            checkpoint = torch.load(
                retina_weights_path,
                map_location=device,
                weights_only=False,
            )

            if (
                isinstance(checkpoint, dict)
                and "model_state_dict" in checkpoint
            ):

                state_dict = checkpoint[
                    "model_state_dict"
                ]

                checkpoint_epoch = checkpoint.get(
                    "epoch",
                    "unknown",
                )

                print(
                    f"Checkpoint epoch: "
                    f"{checkpoint_epoch}"
                )

            else:

                state_dict = checkpoint

            retinanet.load_state_dict(
                state_dict
            )

            retina_categories = (
                BDD100K_CATEGORIES
            )

            print(
                "Fine-tuned RetinaNet "
                "loaded successfully."
            )

        # ----------------------------------------------------
        # Original zero-shot COCO RetinaNet
        # ----------------------------------------------------

        else:

            print(
                "Loading original COCO RetinaNet..."
            )

            pretrained_weights = (
                RetinaNet_ResNet50_FPN_Weights.DEFAULT
            )

            retinanet = (
                retinanet_resnet50_fpn(
                    weights=pretrained_weights,
                    score_thresh=0.001,
                )
            )

            retina_categories = (
                pretrained_weights
                .meta["categories"]
            )

        retinanet.to(
            device
        )

        retinanet.eval()

        models[
            "retinanet"
        ] = retinanet

    return (
        models,
        faster_categories,
        retina_categories,
    )

# ============================================================
# ULTRALYTICS INFERENCE
# ============================================================

def predict_ultralytics(
    model,
    image_path,
    model_name,
    conf_threshold,
    device,
):

    results = model.predict(
        source=str(image_path),
        conf=conf_threshold,
        device=0 if device.type == "cuda" else "cpu",
        verbose=False,
    )

    result = results[0]

    predictions = []

    if result.boxes is None:
        return predictions

    boxes = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)

    for box, score, cls_id in zip(
        boxes,
        scores,
        class_ids,
    ):

        class_name = result.names[int(cls_id)]

        x1, y1, x2, y2 = box

        predictions.append(
            {
                "model": model_name,
                "class_name": class_name,
                "confidence": float(score),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
            }
        )

    return predictions


# ============================================================
# TORCHVISION IMAGE PREPARATION
# ============================================================

def prepare_torchvision_image(image_path, device):

    # apply the EXIF orientation so the image matches the frame used by OpenCV/Ultralytics and the annotations
    image = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")

    tensor = pil_to_tensor(image).float() / 255.0

    tensor = tensor.to(device)

    return tensor


# ============================================================
# FASTER R-CNN INFERENCE
# ============================================================

def predict_faster_rcnn(
    model,
    image_path,
    categories,
    conf_threshold,
    device,
):

    image_tensor = prepare_torchvision_image(
        image_path,
        device,
    )

    with torch.inference_mode():

        output = model(
            [image_tensor]
        )[0]

    boxes = output["boxes"].cpu().numpy()
    scores = output["scores"].cpu().numpy()
    labels = output["labels"].cpu().numpy()

    predictions = []

    for box, score, label in zip(
        boxes,
        scores,
        labels,
    ):

        if score < conf_threshold:
            continue

        label = int(label)

        if label < len(categories):
            class_name = categories[label]
        else:
            class_name = f"class_{label}"

        x1, y1, x2, y2 = box

        predictions.append(
            {
                "model": "faster_rcnn",
                "class_name": class_name,
                "confidence": float(score),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
            }
        )

    return predictions


# ============================================================
# RETINANET INFERENCE
# ============================================================

def predict_retinanet(
    model,
    image_path,
    categories,
    conf_threshold,
    device,
):

    image_tensor = prepare_torchvision_image(
        image_path,
        device,
    )

    with torch.inference_mode():

        output = model(
            [image_tensor]
        )[0]

    boxes = output["boxes"].cpu().numpy()
    scores = output["scores"].cpu().numpy()
    labels = output["labels"].cpu().numpy()

    predictions = []

    for box, score, label in zip(
        boxes,
        scores,
        labels,
    ):

        if score < conf_threshold:
            continue

        label = int(label)

        if label < len(categories):
            class_name = categories[label]
        else:
            class_name = f"class_{label}"

        x1, y1, x2, y2 = box

        predictions.append(
            {
                "model": "retinanet",
                "class_name": class_name,
                "confidence": float(score),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
            }
        )

    return predictions


# ============================================================
# GET IMAGES
# ============================================================

def get_images(source):

    source = Path(source)

    if source.is_file():
        return [source]

    images = []

    for file in source.rglob("*"):

        if file.suffix.lower() in IMAGE_EXTENSIONS:
            images.append(file)

    return sorted(images)

def get_images_from_list(image_dir, image_list):

    image_dir = Path(image_dir)
    image_list = Path(image_list)

    images = []

    with open(
        image_list,
        "r",
        encoding="utf-8",
    ) as f:

        for line in f:
            image_name = line.strip()

            if not image_name:
                continue

            image_path = image_dir / image_name

            if image_path.exists():
                images.append(image_path)

            else: 
                print(
                    f"[WARNING] Missing image: "
                    f"{image_path}"
                )

    return images

# ============================================================
# RUN ALL MODELS
# ============================================================

def run_all_models(
    source,
    output_csv,
    conf_threshold,
    selected_models,
    yolo_weights="yolov8n.pt",
    rtdetr_weights="rtdetr-l.pt",
    faster_weights_path=None,
    retina_weights_path=None,
    image_list=None,
):

    device = get_device()

    print("Device:", device)

    # ========================================================
    # LOAD ONLY SELECTED MODELS
    # ========================================================

    models, faster_categories, retina_categories = load_models(
        device=device,
        selected_models=selected_models,
        yolo_weights=yolo_weights,
        rtdetr_weights=rtdetr_weights,
        faster_weights_path=faster_weights_path,
        retina_weights_path=retina_weights_path,
    )

    if "retinanet" in selected_models:
        print(
            "RetinaNet categories:",
            retina_categories,
        )
    
    # ========================================================
    # GET IMAGES
    # ========================================================

    if image_list is not None:

        images = get_images_from_list(
            source,
            image_list,
        )

    else:

        images = get_images(
            source
        )

    print(
        f"Found {len(images)} images."
    )

    print(
        f"Selected models: "
        f"{selected_models}"
    )

    all_predictions = []

    # ========================================================
    # INFERENCE
    # ========================================================

    for index, image_path in enumerate(
        images,
        start=1,
    ):

        print(
            f"[{index}/{len(images)}] "
            f"{image_path.name}"
        )

        # ====================================================
        # YOLOv8
        # ====================================================

        if "yolov8n" in selected_models:

            predictions = predict_ultralytics(
                models["yolov8n"],
                image_path,
                "yolov8n",
                conf_threshold,
                device,
            )

            for prediction in predictions:
                prediction["image"] = (
                    image_path.name
                )

            all_predictions.extend(
                predictions
            )

        # ====================================================
        # RT-DETR
        # ====================================================

        if "rtdetr-l" in selected_models:

            predictions = predict_ultralytics(
                models["rtdetr-l"],
                image_path,
                "rtdetr-l",
                conf_threshold,
                device,
            )

            for prediction in predictions:
                prediction["image"] = (
                    image_path.name
                )

            all_predictions.extend(
                predictions
            )

        # ====================================================
        # FASTER R-CNN
        # ====================================================

        if "faster_rcnn" in selected_models:

            predictions = predict_faster_rcnn(
                models["faster_rcnn"],
                image_path,
                faster_categories,
                conf_threshold,
                device,
            )

            for prediction in predictions:
                prediction["image"] = (
                    image_path.name
                )

            all_predictions.extend(
                predictions
            )

        # ====================================================
        # RETINANET
        # ====================================================

        if "retinanet" in selected_models:

            predictions = predict_retinanet(
                models["retinanet"],
                image_path,
                retina_categories,
                conf_threshold,
                device,
            )

            for prediction in predictions:
                prediction["image"] = (
                    image_path.name
                )

            all_predictions.extend(
                predictions
            )

    # ========================================================
    # DATAFRAME
    # ========================================================

    columns = [
        "image",
        "model",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
    ]

    df = pd.DataFrame(
        all_predictions,
        columns=columns,
    )

    # ========================================================
    # SAVE
    # ========================================================

    output_path = Path(
        output_csv
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_path,
        index=False,
    )

    print(
        "\n================================"
    )

    print(
        "Finished"
    )

    print(
        "================================"
    )

    print(
        f"Predictions saved to:\n"
        f"{output_path}"
    )

    print(
        f"\nTotal detections: "
        f"{len(df)}"
    )

    print(
        "\nDetections per model:"
    )

    if not df.empty:

        print(
            df.groupby("model").size()
        )

    return df


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        required=True,
        help="Image file or folder",
    )

    parser.add_argument(
        "--image-list",
        default=None,
        help="Optional text file containing image names",
    )

    parser.add_argument(
        "--output",
        default="results/common_predictions.csv",
        help="Output CSV file",
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=DEFAULT_CONF,
        help="Confidence threshold",
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "yolov8n",
            "rtdetr-l",
            "faster_rcnn",
            "retinanet",
        ],
        choices=[
            "yolov8n",
            "rtdetr-l",
            "faster_rcnn",
            "retinanet",
        ],
        help="Models to run",
    )

    parser.add_argument(
        "--yolo-weights",
        default="yolov8n.pt",
        help="Path to YOLOv8 weights",
    )

    parser.add_argument(
        "--rtdetr-weights",
        default="rtdetr-l.pt",
        help="Path to RT-DETR weights",
    )

    parser.add_argument(
        "--faster-weights",
        default=None,
        help=(
            "Optional path to fine-tuned "
            "Faster R-CNN checkpoint"
        ),
    )

    parser.add_argument(
        "--retina-weights",
        default=None,
        help=(
            "Optional path to fine-tuned "
            "RetinaNet checkpoint"
        ),
    )

    args = parser.parse_args()

    run_all_models(
        source=args.source,
        output_csv=args.output,
        conf_threshold=args.conf,
        selected_models=args.models,
        yolo_weights=args.yolo_weights,
        rtdetr_weights=args.rtdetr_weights,
        faster_weights_path=args.faster_weights,
        retina_weights_path=args.retina_weights,
        image_list=args.image_list,
    )