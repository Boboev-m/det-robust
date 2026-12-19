import sys
import argparse
import subprocess
from pathlib import Path


ALL_CORRUPTIONS = [
    "fog",
    "rain",
    "motion_blur",
    "defocus_blur",
    "gaussian_noise",
    "low_light", "shot_noise", "impulse_noise", "speckle_noise",
]

DEFAULT_SEVERITIES = [1, 2, 3, 4, 5]


def run_command(command):

    print("\n====================================================")
    print("RUNNING:")
    print(" ".join(command))
    print("====================================================\n")

    result = subprocess.run(
        command,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed with return code "
            f"{result.returncode}"
        )


def main(
    corruption_root,
    output_root,
    image_list,
    common_inference_script,
    confidence,
    models,
    corruptions,
    severities,
    yolo_weights=None,
    rtdetr_weights=None,
    faster_weights=None,
    retina_weights=None,
):

    corruption_root = Path(corruption_root)
    output_root = Path(output_root)

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    total_conditions = (
        len(corruptions)
        * len(severities)
    )

    condition_index = 0

    for corruption in corruptions:

        for severity in severities:

            condition_index += 1

            source_dir = (
                corruption_root
                / corruption
                / f"severity_{severity}"
            )

            if not source_dir.exists():

                print(
                    f"[WARNING] Missing directory: "
                    f"{source_dir}"
                )

                continue

            output_dir = (
                output_root
                / corruption
                / f"severity_{severity}"
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            output_csv = (
                output_dir
                / "predictions.csv"
            )

            print(
                f"\n[{condition_index}/"
                f"{total_conditions}] "
                f"{corruption} "
                f"severity {severity}"
            )

            # ------------------------------------------------
            # Resume support
            # ------------------------------------------------

            if output_csv.exists():

                print(
                    f"[SKIP] Already exists:\n"
                    f"{output_csv}"
                )

                continue

            # ------------------------------------------------
            # Base command
            # ------------------------------------------------

            command = [
                sys.executable,
                str(common_inference_script),

                "--source",
                str(source_dir),

                "--image-list",
                str(image_list),

                "--output",
                str(output_csv),

                "--conf",
                str(confidence),

                "--models",
                *models,
            ]

            # ------------------------------------------------
            # Optional custom weights
            # ------------------------------------------------

            if (
                "yolov8n" in models
                and yolo_weights is not None
            ):

                command.extend(
                    [
                        "--yolo-weights",
                        str(yolo_weights),
                    ]
                )

            if (
                "rtdetr-l" in models
                and rtdetr_weights is not None
            ):

                command.extend(
                    [
                        "--rtdetr-weights",
                        str(rtdetr_weights),
                    ]
                )

            if (
                "faster_rcnn" in models
                and faster_weights is not None
            ):
                command.extend(
                    [
                        "--faster-weights",
                        str(faster_weights),
                    ]
                )

            if (
                "retinanet" in models
                and retina_weights is not None
            ):

                command.extend(
                    [
                        "--retina-weights",
                        str(retina_weights)
                    ]
                )

            try:

                run_command(
                    command
                )

            except Exception as e:

                print(
                    f"\n[ERROR] "
                    f"{corruption} "
                    f"severity {severity}"
                )

                print(e)

                print(
                    "Stopping so the failed condition "
                    "can be investigated."
                )

                return

    print(
        "\n========================================="
    )
    print(
        "ALL CORRUPTION INFERENCE FINISHED"
    )
    print(
        "========================================="
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--corruption-root",
        required=True,
    )

    parser.add_argument(
        "--output-root",
        default="results/corruptions",
    )

    parser.add_argument(
        "--image-list",
        required=True,
    )

    parser.add_argument(
        "--inference-script",
        default=str(Path(__file__).resolve().parent / "common_inference.py"),
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=ALL_CORRUPTIONS,
        choices=ALL_CORRUPTIONS,
        help="Only these corruptions (default: all six)",
    )

    parser.add_argument(
        "--severities",
        nargs="+",
        type=int,
        default=DEFAULT_SEVERITIES,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        choices=[
            "yolov8n",
            "rtdetr-l",
            "faster_rcnn",
            "retinanet",
        ],
    )

    parser.add_argument(
        "--yolo-weights",
        default=None,
    )

    parser.add_argument(
        "--rtdetr-weights",
        default=None,
    )

    parser.add_argument(
        "--faster-weights",
        default=None,
    )

    parser.add_argument(
        "--retina-weights",
        default=None,
    )

    args = parser.parse_args()

    main(
        corruption_root=args.corruption_root,
        output_root=args.output_root,
        image_list=args.image_list,
        common_inference_script=args.inference_script,
        confidence=args.conf,
        models=args.models,
        corruptions=args.corruptions,
        severities=args.severities,
        yolo_weights=args.yolo_weights,
        rtdetr_weights=args.rtdetr_weights,
        faster_weights=args.faster_weights,
        retina_weights=args.retina_weights,
    )
