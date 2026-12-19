import argparse
import math
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

from torch.utils.data import Dataset, DataLoader

from torchvision.transforms.functional import pil_to_tensor

from torchvision.models.detection import (
    retinanet_resnet50_fpn,
    RetinaNet_ResNet50_FPN_Weights,
)

from torchvision.models.detection.retinanet import (
    RetinaNetClassificationHead,
)

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


# ============================================================
# CLASSES
# ============================================================

CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light",
]

CLASS_TO_ID = {
    name: index + 1
    for index, name in enumerate(CLASSES)
}

NUM_CLASSES = len(CLASSES) + 1


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# OPTIONAL NOISE AUGMENTATION
# ============================================================

def add_gaussian_noise(image, sigma_min, sigma_max):
    """Add zero-mean Gaussian noise with std ~ U(sigma_min, sigma_max).
    image: float tensor in [0, 1], shape (3, H, W)."""
    sigma = random.uniform(sigma_min, sigma_max)
    return (image + torch.randn_like(image) * sigma).clamp(0.0, 1.0)


# ============================================================
# DATASET
# ============================================================

class BDD100KDataset(Dataset):

    def __init__(
        self,
        image_root,
        gt_csv,
        image_list,
        training=False,
        noise_p=0.0,
        noise_sigma_min=0.04,
        noise_sigma_max=0.30,
        merge_rider=False,
    ):

        self.image_root = Path(image_root)
        self.training = training
        self.noise_p = noise_p
        self.noise_sigma_min = noise_sigma_min
        self.noise_sigma_max = noise_sigma_max
        self.merge_rider = merge_rider

        self.gt_df = pd.read_csv(
            gt_csv
        )

        with open(
            image_list,
            "r",
            encoding="utf-8",
        ) as f:

            self.image_names = [
                line.strip()
                for line in f
                if line.strip()
            ]

        self.grouped = {
            name: group
            for name, group
            in self.gt_df.groupby("image")
        }

        if self.merge_rider:
            n_rider = int((self.gt_df["class_name"] == "rider").sum())
            print(f"merge_rider: {n_rider} 'rider' boxes will be mapped to 'person'")
            if n_rider == 0:
                raise RuntimeError(
                    "--merge-rider was given but the GT CSV has no 'rider' rows. "
                    "Rebuild the GT CSV with riders kept (see prepare_bdd100k_gt.py)."
                )

        print(
            f"Dataset loaded: "
            f"{len(self.image_names)} images"
        )

    def __len__(self):

        return len(
            self.image_names
        )

    def __getitem__(
        self,
        index,
    ):

        image_name = (
            self.image_names[index]
        )

        image_path = (
            self.image_root
            / image_name
        )

        image = Image.open(
            image_path
        ).convert("RGB")

        image_tensor = (
            pil_to_tensor(image)
            .float()
            / 255.0
        )

        rows = self.grouped.get(
            image_name,
            None,
        )

        boxes = []
        labels = []

        if rows is not None:

            for _, row in rows.iterrows():

                class_name = (
                    row["class_name"]
                )

                if self.merge_rider and class_name == "rider":
                    class_name = "person"

                if class_name not in CLASS_TO_ID:
                    continue

                x1 = float(row["x1"])
                y1 = float(row["y1"])
                x2 = float(row["x2"])
                y2 = float(row["y2"])

                if (
                    x2 <= x1
                    or y2 <= y1
                ):
                    continue

                boxes.append(
                    [
                        x1,
                        y1,
                        x2,
                        y2,
                    ]
                )

                labels.append(
                    CLASS_TO_ID[
                        class_name
                    ]
                )

        boxes = torch.as_tensor(
            boxes,
            dtype=torch.float32,
        ).reshape(-1, 4)

        labels = torch.as_tensor(
            labels,
            dtype=torch.int64,
        )

        # ----------------------------------------------------
        # Horizontal flip augmentation
        # ----------------------------------------------------

        if (
            self.training
            and random.random() < 0.5
        ):

            image_tensor = torch.flip(
                image_tensor,
                dims=[2],
            )

            width = (
                image_tensor.shape[2]
            )

            if len(boxes) > 0:

                old_x1 = (
                    boxes[:, 0].clone()
                )

                old_x2 = (
                    boxes[:, 2].clone()
                )

                boxes[:, 0] = (
                    width - old_x2
                )

                boxes[:, 2] = (
                    width - old_x1
                )

        # ----------------------------------------------------
        # Optional Gaussian-noise augmentation (training only)
        # ----------------------------------------------------

        if (
            self.training
            and self.noise_p > 0
            and random.random() < self.noise_p
        ):

            image_tensor = add_gaussian_noise(
                image_tensor,
                self.noise_sigma_min,
                self.noise_sigma_max,
            )

        target = {
            "boxes": boxes,
            "labels": labels,

            "image_id": torch.tensor(
                [index + 1],
                dtype=torch.int64,
            ),
        }

        return (
            image_tensor,
            target,
            image_name,
        )


# ============================================================
# COLLATE
# ============================================================

def collate_fn(batch):

    images = []
    targets = []
    names = []

    for image, target, name in batch:

        images.append(image)
        targets.append(target)
        names.append(name)

    return (
        images,
        targets,
        names,
    )


# ============================================================
# MODEL
# ============================================================

def build_model():

    print(
        "\nLoading COCO-pretrained "
        "RetinaNet ResNet50-FPN..."
    )

    weights = (
        RetinaNet_ResNet50_FPN_Weights.DEFAULT
    )

    model = retinanet_resnet50_fpn(
        weights=weights,
        min_size=640,
        max_size=1024,
        score_thresh=0.001,
    )

    # --------------------------------------------------------
    # Replace COCO classification head
    # --------------------------------------------------------

    in_channels = (
        model.backbone.out_channels
    )

    num_anchors = (
        model.anchor_generator
        .num_anchors_per_location()[0]
    )

    # Keep the pretrained 4-conv classification tower; replace ONLY the final
    # prediction layer (cls_logits) so the new classes start from a sensible
    # initialisation (small weights, focal-loss prior bias of 0.01).
    head = model.head.classification_head
    old_logits = head.cls_logits

    head.cls_logits = torch.nn.Conv2d(
        in_channels,
        num_anchors * NUM_CLASSES,
        kernel_size=3,
        stride=1,
        padding=1,
    )

    torch.nn.init.normal_(head.cls_logits.weight, std=0.01)
    torch.nn.init.constant_(
        head.cls_logits.bias,
        -math.log((1 - 0.01) / 0.01),
    )

    head.num_classes = NUM_CLASSES
    del old_logits

    print(
        f"RetinaNet classes: "
        f"{NUM_CLASSES} "
        f"(background/unused + 7 BDD100K)"
    )

    return model


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
    epoch,
    base_lr,
    warmup_iters=0,
    clip_norm=10.0,
):

    model.train()

    total_loss = 0.0

    start_time = time.time()

    for step, (
        images,
        targets,
        _
    ) in enumerate(
        loader,
        start=1,
    ):

        images = [
            image.to(
                device,
                non_blocking=True,
            )
            for image in images
        ]

        targets = [
            {
                key:
                    value.to(
                        device,
                        non_blocking=True,
                    )

                for key, value
                in target.items()
            }

            for target in targets
        ]

        if epoch == 1 and step <= warmup_iters:
            factor = 0.001 + (1 - 0.001) * (step / warmup_iters)
            for group in optimizer.param_groups:
                group["lr"] = base_lr * factor

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=(
                device.type == "cuda"
            ),
        ):

            loss_dict = model(
                images,
                targets,
            )

            losses = sum(
                loss
                for loss
                in loss_dict.values()
            )

        scaler.scale(
            losses
        ).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            clip_norm,
        )

        scaler.step(
            optimizer
        )

        scaler.update()

        loss_value = float(
            losses.item()
        )

        total_loss += loss_value

        if (
            step % 100 == 0
            or step == len(loader)
        ):

            avg_loss = (
                total_loss
                / step
            )

            elapsed = (
                time.time()
                - start_time
            )

            print(
                f"Epoch {epoch} "
                f"[{step}/{len(loader)}] "
                f"loss={loss_value:.4f} "
                f"avg={avg_loss:.4f} "
                f"time={elapsed / 60:.1f} min"
            )

    return (
        total_loss
        / max(
            len(loader),
            1,
        )
    )


# ============================================================
# DEVELOPMENT COCO GT
# ============================================================

def create_dev_coco_gt(
    dataset,
    output_json,
):

    images = []
    annotations = []
    categories = []

    annotation_id = 1

    for class_name, class_id in (
        CLASS_TO_ID.items()
    ):

        categories.append(
            {
                "id": class_id,
                "name": class_name,
            }
        )

    for image_index, image_name in enumerate(
        dataset.image_names,
        start=1,
    ):

        rows = dataset.grouped.get(
            image_name,
            None,
        )

        if rows is None:
            continue

        first_row = rows.iloc[0]

        width = int(
            first_row["image_width"]
        )

        height = int(
            first_row["image_height"]
        )

        images.append(
            {
                "id": image_index,
                "file_name": image_name,
                "width": width,
                "height": height,
            }
        )

        for _, row in rows.iterrows():

            class_name = (
                row["class_name"]
            )

            if dataset.merge_rider and class_name == "rider":
                class_name = "person"

            if class_name not in CLASS_TO_ID:
                continue

            x1 = float(row["x1"])
            y1 = float(row["y1"])
            x2 = float(row["x2"])
            y2 = float(row["y2"])

            box_width = (
                x2 - x1
            )

            box_height = (
                y2 - y1
            )

            if (
                box_width <= 0
                or box_height <= 0
            ):
                continue

            annotations.append(
                {
                    "id":
                        annotation_id,

                    "image_id":
                        image_index,

                    "category_id":
                        CLASS_TO_ID[
                            class_name
                        ],

                    "bbox":
                        [
                            x1,
                            y1,
                            box_width,
                            box_height,
                        ],

                    "area":
                        box_width
                        * box_height,

                    "iscrowd":
                        0,
                }
            )

            annotation_id += 1

    coco_dict = {
        "info": {
            "description":
                "BDD100K RetinaNet development split"
        },

        "licenses": [],

        "images":
            images,

        "annotations":
            annotations,

        "categories":
            categories,
    }

    with open(
        output_json,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            coco_dict,
            f,
        )


# ============================================================
# DEVELOPMENT EVALUATION
# ============================================================

def evaluate_dev(
    model,
    loader,
    coco_gt,
    device,
):

    model.eval()

    detections = []

    print(
        "\nRunning development evaluation..."
    )

    start_time = time.time()

    with torch.inference_mode():

        for step, (
            images,
            _,
            names,
        ) in enumerate(
            loader,
            start=1,
        ):

            images = [
                image.to(
                    device,
                    non_blocking=True,
                )
                for image in images
            ]

            outputs = model(
                images
            )

            for output, image_name in zip(
                outputs,
                names,
            ):

                image_id = (
                    coco_gt.filename_to_id[
                        image_name
                    ]
                )

                boxes = (
                    output["boxes"]
                    .detach()
                    .cpu()
                    .numpy()
                )

                scores = (
                    output["scores"]
                    .detach()
                    .cpu()
                    .numpy()
                )

                labels = (
                    output["labels"]
                    .detach()
                    .cpu()
                    .numpy()
                )

                for (
                    box,
                    score,
                    label,
                ) in zip(
                    boxes,
                    scores,
                    labels,
                ):

                    if score < 0.001:
                        continue

                    label = int(
                        label
                    )

                    # Ignore class 0.
                    if (
                        label < 1
                        or label > len(CLASSES)
                    ):
                        continue

                    x1, y1, x2, y2 = (
                        box
                    )

                    width = (
                        x2 - x1
                    )

                    height = (
                        y2 - y1
                    )

                    if (
                        width <= 0
                        or height <= 0
                    ):
                        continue

                    detections.append(
                        {
                            "image_id":
                                image_id,

                            "category_id":
                                label,

                            "bbox":
                                [
                                    float(x1),
                                    float(y1),
                                    float(width),
                                    float(height),
                                ],

                            "score":
                                float(score),
                        }
                    )

            if (
                step % 200 == 0
                or step == len(loader)
            ):

                print(
                    f"Dev "
                    f"[{step}/{len(loader)}]"
                )

    elapsed = (
        time.time()
        - start_time
    )

    print(
        f"Development inference time: "
        f"{elapsed / 60:.1f} min"
    )

    if len(detections) == 0:

        return {
            "AP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
            "AR_100": 0.0,
        }

    coco_dt = coco_gt.loadRes(
        detections
    )

    evaluator = COCOeval(
        coco_gt,
        coco_dt,
        "bbox",
    )

    evaluator.params.maxDets = [
        1,
        10,
        100,
    ]

    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    stats = (
        evaluator.stats
    )

    return {
        "AP":
            float(stats[0]),

        "AP50":
            float(stats[1]),

        "AP75":
            float(stats[2]),

        "AP_small":
            float(stats[3]),

        "AP_medium":
            float(stats[4]),

        "AP_large":
            float(stats[5]),

        "AR_100":
            float(stats[8]),
    }


# ============================================================
# MAIN
# ============================================================

def main(args):

    set_seed(
        args.seed
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    # ========================================================
    # DATASETS
    # ========================================================

    print(
        "\nLoading training dataset..."
    )

    train_dataset = BDD100KDataset(
        image_root=args.image_root,
        gt_csv=args.gt,
        image_list=args.train_list,
        training=True,
        noise_p=args.noise_p,
        noise_sigma_min=args.noise_sigma_min,
        noise_sigma_max=args.noise_sigma_max,
        merge_rider=args.merge_rider,
    )

    print(
        "\nLoading development dataset..."
    )

    dev_dataset = BDD100KDataset(
        image_root=args.image_root,
        gt_csv=args.gt,
        image_list=args.dev_list,
        training=False,
        merge_rider=args.merge_rider,
    )

    # ========================================================
    # LOADERS
    # ========================================================

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=2,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    # ========================================================
    # OUTPUT
    # ========================================================

    output_dir = Path(
        args.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # SAVE CONFIG
    # ========================================================

    config = vars(args).copy()

    with open(
        output_dir
        / "training_config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            config,
            f,
            indent=4,
        )

    # ========================================================
    # DEV COCO GT
    # ========================================================

    dev_gt_json = (
        output_dir
        / "dev_coco_gt.json"
    )

    create_dev_coco_gt(
        dev_dataset,
        dev_gt_json,
    )

    coco_gt = COCO(
        str(dev_gt_json)
    )

    coco_gt.filename_to_id = {
        image["file_name"]:
            image["id"]

        for image
        in coco_gt.dataset["images"]
    }

    # ========================================================
    # MODEL
    # ========================================================

    model = build_model()

    model.to(
        device
    )

    # ========================================================
    # OPTIMIZER
    # ========================================================

    optimizer = torch.optim.SGD(
        [
            parameter
            for parameter
            in model.parameters()
            if parameter.requires_grad
        ],

        lr=args.lr,
        momentum=0.9,
        weight_decay=0.0005,
    )

    # ========================================================
    # SCHEDULER
    # ========================================================

    scheduler = (
        torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[
                max(1, round(0.7 * args.epochs)),
                max(2, round(0.9 * args.epochs)),
            ],
            gamma=0.1,
        )
    )

    # ========================================================
    # AMP
    # ========================================================

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(
            device.type == "cuda"
        ),
    )

    # ========================================================
    # TRAINING STATE
    # ========================================================

    best_ap = -1.0

    epochs_without_improvement = 0

    history = []

    # ========================================================
    # TRAIN
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        print(
            "\n========================================"
        )

        print(
            f"EPOCH {epoch}/{args.epochs}"
        )

        print(
            "========================================"
        )

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        print(
            f"Learning rate: "
            f"{current_lr}"
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            epoch=epoch,
            base_lr=args.lr,
            warmup_iters=args.warmup_iters,
        )

        # ----------------------------------------------------
        # DEVELOPMENT
        # ----------------------------------------------------

        metrics = evaluate_dev(
            model=model,
            loader=dev_loader,
            coco_gt=coco_gt,
            device=device,
        )

        dev_ap = (
            metrics["AP"]
        )

        print(
            "\n========================================"
        )

        print(
            f"Epoch {epoch} summary"
        )

        print(
            "========================================"
        )

        print(
            f"Train loss: "
            f"{train_loss:.6f}"
        )

        print(
            f"Dev AP: "
            f"{metrics['AP'] * 100:.2f}"
        )

        print(
            f"Dev AP50: "
            f"{metrics['AP50'] * 100:.2f}"
        )

        print(
            f"Dev AP75: "
            f"{metrics['AP75'] * 100:.2f}"
        )

        # ----------------------------------------------------
        # HISTORY
        # ----------------------------------------------------

        history.append(
            {
                "epoch":
                    epoch,

                "lr":
                    current_lr,

                "train_loss":
                    train_loss,

                **metrics,
            }
        )

        pd.DataFrame(
            history
        ).to_csv(
            output_dir
            / "training_history.csv",
            index=False,
        )

        # ----------------------------------------------------
        # CHECKPOINT
        # ----------------------------------------------------

        checkpoint = {
            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "train_loss":
                train_loss,

            "dev_metrics":
                metrics,

            "classes":
                CLASSES,

            "num_classes":
                NUM_CLASSES,

            "seed":
                args.seed,

            "train_list":
                args.train_list,

            "dev_list":
                args.dev_list,
        }

        torch.save(
            checkpoint,
            output_dir
            / "last.pth",
        )

        # ----------------------------------------------------
        # BEST
        # ----------------------------------------------------

        if dev_ap > best_ap:

            best_ap = (
                dev_ap
            )

            epochs_without_improvement = 0

            torch.save(
                checkpoint,
                output_dir
                / "best.pth",
            )

            print(
                "\n*** NEW BEST CHECKPOINT ***"
            )

            print(
                f"Best dev AP: "
                f"{best_ap * 100:.2f}"
            )

        else:

            epochs_without_improvement += 1

            print(
                f"\nNo improvement for "
                f"{epochs_without_improvement} "
                f"epoch(s)."
            )

        scheduler.step()

        # ----------------------------------------------------
        # EARLY STOPPING
        # ----------------------------------------------------

        if (
            args.patience > 0
            and epochs_without_improvement
            >= args.patience
        ):

            print(
                "\nEarly stopping triggered."
            )

            break

    print(
        "\n========================================"
    )

    print(
        "TRAINING FINISHED"
    )

    print(
        "========================================"
    )

    print(
        f"Best development AP: "
        f"{best_ap * 100:.2f}"
    )

    print(
        f"Best checkpoint:\n"
        f"{output_dir / 'best.pth'}"
    )


# ============================================================
# COMMAND LINE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image-root",
        required=True,
    )

    parser.add_argument(
        "--gt",
        required=True,
    )

    parser.add_argument(
        "--train-list",
        required=True,
    )

    parser.add_argument(
        "--dev-list",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        default=(
            "runs/"
            "bdd100k_finetune_final/"
            "retinanet"
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.0025,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help="0 = no early stopping (default)",
    )

    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=500,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--noise-p",
        type=float,
        default=0.0,
        help="probability of Gaussian-noise augmentation per training image (0 = off)",
    )

    parser.add_argument(
        "--noise-sigma-min",
        type=float,
        default=0.04,
    )

    parser.add_argument(
        "--noise-sigma-max",
        type=float,
        default=0.30,
    )

    parser.add_argument(
        "--merge-rider",
        action="store_true",
        help="map 'rider' boxes to 'person' (needs a GT CSV that keeps rider rows)",
    )

    args = parser.parse_args()

    main(args)