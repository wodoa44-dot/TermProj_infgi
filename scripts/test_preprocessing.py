# ============================================================
# Program: Floor Plan Preprocessing Experiment
# Author: Jinju Kim
# Date: 2026. 12. 09
# Version: 1.0
#
# Modification History:
# v1.0: Compare six image preprocessing methods using the
#       existing final floor plan recognition model.
#
# Description:
# Evaluate how different image preprocessing methods affect
# floor plan recognition without modifying the pretrained
# models or the existing application.
#
# Input:
# Manually cropped floor plan image.
#
# Output:
# Preprocessed images, prediction JSON files,
# recognition overlays, and experiment summary.
# ============================================================

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, ImageDraw


# Step 1. Configure the project path.

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

from floorplan_backend.final_model import analyze_final


# Step 2. Define preprocessing methods.

def original_rgb(image):

    """Preserve the original RGB image."""

    return image.copy()


def grayscale(image):

    """Remove color information."""

    gray = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2GRAY
    )

    return Image.fromarray(gray).convert("RGB")


def contrast_enhancement(image):

    """Enhance local contrast while preserving color."""

    rgb = np.asarray(image)

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )

    lightness, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(lightness)

    merged = cv2.merge(
        (enhanced, a, b)
    )

    result = cv2.cvtColor(
        merged,
        cv2.COLOR_LAB2RGB
    )

    return Image.fromarray(result)


def texture_reduction(image):

    """Reduce floor texture using edge-preserving filtering."""

    rgb = np.asarray(image)

    result = cv2.bilateralFilter(
        rgb,
        d=9,
        sigmaColor=55,
        sigmaSpace=55
    )

    return Image.fromarray(result)


def grayscale_texture_reduction(image):

    """Remove color and reduce unnecessary texture."""

    gray = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2GRAY
    )

    filtered = cv2.bilateralFilter(
        gray,
        d=9,
        sigmaColor=55,
        sigmaSpace=55
    )

    return Image.fromarray(filtered).convert("RGB")


def adaptive_threshold(image):

    """Convert the floor plan into a binary line image."""

    gray = cv2.cvtColor(
        np.asarray(image),
        cv2.COLOR_RGB2GRAY
    )

    filtered = cv2.bilateralFilter(
        gray,
        d=9,
        sigmaColor=55,
        sigmaSpace=55
    )

    binary = cv2.adaptiveThreshold(
        filtered,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        12
    )

    return Image.fromarray(binary).convert("RGB")


# Step 3. Register experiment conditions.

EXPERIMENTS = {
    "E0_original": original_rgb,
    "E1_grayscale": grayscale,
    "E2_contrast": contrast_enhancement,
    "E3_texture": texture_reduction,
    "E4_gray_texture": grayscale_texture_reduction,
    "E5_threshold": adaptive_threshold
}


# Step 4. Define visualization colors.

REGION_COLORS = {
    "rooms": (65, 160, 100),
    "walls": (220, 55, 55),
    "doors": (245, 155, 35),
    "windows": (45, 120, 230)
}


# Step 5. Draw prediction polygons.

def draw_prediction_overlay(
    image,
    sample,
    show_rooms=True,
    show_walls=True,
    show_doors=True,
    show_windows=True
):

    """Draw model predictions in original image coordinates."""

    base = image.convert("RGBA")

    enabled = {
        "rooms": show_rooms,
        "walls": show_walls,
        "doors": show_doors,
        "windows": show_windows
    }

    image_size = sample.get(
        "imageSize",
        {
            "width": image.width,
            "height": image.height
        }
    )

    scale_x = image.width / image_size["width"]
    scale_y = image.height / image_size["height"]

    line_width = max(
        2,
        round(max(image.size) / 700)
    )

    def convert_points(points):

        return [
            (
                float(point[0]) * scale_x,
                float(point[1]) * scale_y
            )
            for point in points
        ]

    for category in (
        "rooms",
        "walls",
        "doors",
        "windows"
    ):

        if not enabled[category]:
            continue

        color = REGION_COLORS[category]

        regions = sample.get(category, [])

        for region in regions:

            polygon = region.get("polygon", [])

            if len(polygon) < 3:
                continue

            points = convert_points(polygon)

            # Create a separate mask to preserve polygon holes.

            mask = Image.new(
                "L",
                image.size,
                0
            )

            mask_draw = ImageDraw.Draw(mask)

            mask_draw.polygon(
                points,
                fill=45 if category == "rooms" else 120
            )

            holes = region.get("holes", [])

            for hole in holes:

                if len(hole) >= 3:

                    mask_draw.polygon(
                        convert_points(hole),
                        fill=0
                    )

            layer = Image.new(
                "RGBA",
                image.size,
                color + (255,)
            )

            layer.putalpha(mask)

            base = Image.alpha_composite(
                base,
                layer
            )

            # Draw region boundaries.

            boundary = ImageDraw.Draw(base)

            boundary.line(
                points + [points[0]],
                fill=color + (255,),
                width=line_width
            )

            for hole in holes:

                if len(hole) >= 3:

                    hole_points = convert_points(hole)

                    boundary.line(
                        hole_points + [hole_points[0]],
                        fill=color + (255,),
                        width=line_width
                    )

    return base.convert("RGB")


# Step 6. Extract prediction statistics.

def summarize_prediction(name, prediction):

    """Collect descriptive statistics from model predictions."""

    sample = prediction["sample"]

    summary = {
        "experiment": name
    }

    for category in (
        "rooms",
        "walls",
        "doors",
        "windows",
        "fixtures"
    ):

        regions = sample.get(category, [])

        summary[f"{category}_count"] = len(regions)

    summary["seconds"] = round(
        prediction["execution"]["seconds"],
        3
    )

    return summary


# Step 7. Create a comparison sheet.

def create_comparison_sheet(
    results,
    output_path,
    columns=2
):

    """Arrange experiment images in a common comparison sheet."""

    if not results:
        return

    cell_width = 850
    cell_height = 650

    rows = (
        len(results) + columns - 1
    ) // columns

    sheet = Image.new(
        "RGB",
        (
            columns * cell_width,
            rows * cell_height
        ),
        "#e9edf2"
    )

    draw = ImageDraw.Draw(sheet)

    for index, (name, path) in enumerate(results):

        column = index % columns
        row = index // columns

        x = column * cell_width
        y = row * cell_height

        draw.rectangle(
            (
                x + 10,
                y + 10,
                x + cell_width - 10,
                y + cell_height - 10
            ),
            fill="white"
        )

        draw.text(
            (x + 25, y + 25),
            name,
            fill="black"
        )

        with Image.open(path) as source:

            preview = source.convert("RGB")

            preview.thumbnail(
                (
                    cell_width - 50,
                    cell_height - 80
                ),
                Image.Resampling.LANCZOS
            )

            image_x = (
                x + (cell_width - preview.width) // 2
            )

            image_y = (
                y + 55 +
                (cell_height - 80 - preview.height) // 2
            )

            sheet.paste(
                preview,
                (image_x, image_y)
            )

    sheet.save(output_path)


# Step 8. Run preprocessing experiments.

def main():

    parser = argparse.ArgumentParser(
        description="Compare floor plan preprocessing methods."
    )

    parser.add_argument(
        "image",
        type=Path,
        help="Path to a manually cropped floor plan."
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("output/preprocessing_experiment")
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(EXPERIMENTS.keys()),
        default=list(EXPERIMENTS.keys())
    )

    args = parser.parse_args()

    if not args.image.is_file():

        parser.error(
            f"Image not found: {args.image}"
        )

    args.output.mkdir(
        parents=True,
        exist_ok=True
    )

    with Image.open(args.image) as source:

        original = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    original.save(
        args.output / "source.png"
    )

    summaries = []
    input_results = []
    overlay_results = []
    room_results = []
    wall_results = []
    failures = []

    print()
    print("=" * 60)
    print("FLOOR PLAN PREPROCESSING EXPERIMENT")
    print("=" * 60)

    print(f"Input image: {args.image}")
    print(f"Image size: {original.size}")
    print(f"Experiments: {len(args.methods)}")
    print("Model: CubiCasa + HAWP final model")
    print("Inference size: 768")
    print("Device: CPU")
    print()

    for index, name in enumerate(args.methods):

        print("=" * 60)

        print(
            f"[{index + 1}/{len(args.methods)}] {name}",
            flush=True
        )

        experiment_dir = args.output / name

        experiment_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        try:

            # Apply image preprocessing.

            processed = EXPERIMENTS[name](original)

            input_path = experiment_dir / "input.png"

            processed.save(input_path)

            input_results.append(
                (name, input_path)
            )

            print(
                "Preprocessing complete.",
                flush=True
            )

            print(
                "Running final AI model...",
                flush=True
            )

            # Run the unchanged final model.

            prediction = analyze_final(
                input_path,
                max_side=768,
                device="cpu",
                sample_id=name
            )

            sample = prediction["sample"]

            # Save the complete model prediction.

            json_path = experiment_dir / "prediction.json"

            with json_path.open(
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(
                    prediction,
                    file,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False
                )

            # Generate the full recognition overlay.

            overlay = draw_prediction_overlay(
                original,
                sample
            )

            overlay_path = experiment_dir / "overlay.png"

            overlay.save(overlay_path)

            overlay_results.append(
                (name, overlay_path)
            )

            # Generate a room-only overlay.

            room_overlay = draw_prediction_overlay(
                original,
                sample,
                show_walls=False,
                show_doors=False,
                show_windows=False
            )

            room_path = experiment_dir / "rooms.png"

            room_overlay.save(room_path)

            room_results.append(
                (name, room_path)
            )

            # Generate a wall-only overlay.

            wall_overlay = draw_prediction_overlay(
                original,
                sample,
                show_rooms=False,
                show_doors=False,
                show_windows=False
            )

            wall_path = experiment_dir / "walls.png"

            wall_overlay.save(wall_path)

            wall_results.append(
                (name, wall_path)
            )

            # Collect prediction statistics.

            summary = summarize_prediction(
                name,
                prediction
            )

            summaries.append(summary)

            print(
                f"Rooms: {summary['rooms_count']}"
            )

            print(
                f"Walls: {summary['walls_count']}"
            )

            print(
                f"Doors: {summary['doors_count']}"
            )

            print(
                f"Windows: {summary['windows_count']}"
            )

            print(
                f"Inference time: "
                f"{summary['seconds']} seconds"
            )

            print(
                f"Results saved to: {experiment_dir}"
            )

        except Exception as error:

            failures.append({
                "experiment": name,
                "error": str(error)
            })

            print(
                f"[ERROR] {name}: {error}",
                flush=True
            )

    # Step 9. Save experiment summary.

    if summaries:

        summary_path = args.output / "summary.csv"

        with summary_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(summaries[0].keys())
            )

            writer.writeheader()
            writer.writerows(summaries)

    # Step 10. Generate comparison sheets.

    create_comparison_sheet(
        input_results,
        args.output / "comparison_inputs.png"
    )

    create_comparison_sheet(
        overlay_results,
        args.output / "comparison_predictions.png"
    )

    create_comparison_sheet(
        room_results,
        args.output / "comparison_rooms.png"
    )

    create_comparison_sheet(
        wall_results,
        args.output / "comparison_walls.png"
    )

    if failures:

        with (
            args.output / "errors.json"
        ).open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                failures,
                file,
                indent=2
            )

    print()
    print("=" * 60)
    print("EXPERIMENT FINISHED")
    print("=" * 60)

    print(f"Successful: {len(summaries)}")
    print(f"Failed: {len(failures)}")

    print(
        f"Output directory: {args.output.resolve()}"
    )

    print()
    print("Review the comparison images and summary.csv.")

    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()