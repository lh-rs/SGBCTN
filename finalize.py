#!/usr/bin/env python3
"""Build the manuscript's final change map from the saved BCTN round maps."""

import argparse
from pathlib import Path
import re

import numpy as np
from PIL import Image
import cv2
import xlwt


DATASET_FILES = {
    "#4Gloucester": {
        "prior": "step1_ST/#4Gloucester/P_model_0_lambda_0.9.jpg",
        "ground_truth": "dataset/#4Gloucester/im3.jpg",
    },
    "Tianhe": {
        "prior": "step1_ST/Tianhe/P_model_0_lambda_0.4.jpg",
        "ground_truth": "dataset/Tianhe/im3.bmp",
    },
    "ShuguangVillage2": {
        "prior": "step1_ST/ShuguangVillage2/P_model_0_lambda_0.9.jpg",
        "ground_truth": "dataset/ShuguangVillage2/im3.png",
    },
    "Italy": {
        "prior": "step1_ST/Italy/P_model_0_lambda_0.9.jpg",
        "ground_truth": "dataset/Italy/im3.bmp",
    },
}


def read_gray(path):
    """Read a grayscale/BGR-blue channel image with Unicode-safe paths."""
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim == 2:
        return array
    if array.ndim == 3:
        # Match cv2.imread(path)[..., 0], used by the training script.
        return array[..., 2]
    raise ValueError("Expected a 2D or 3D image at {}".format(path))


def get_complete_rounds(result_dir):
    """Return complete contiguous round indices from saved branch predictions."""
    branches = {}
    # The manuscript fuses the raw branch probabilities saved by train.py, not
    # the thresholded *_bestresult_{1,2}.jpg training-target maps.
    pattern = re.compile(r"^(\d+)_rawpcx_([12])\.npy$")
    for path in result_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            round_index, branch = int(match.group(1)), int(match.group(2))
            branches.setdefault(round_index, set()).add(branch)

    incomplete = [index for index, found in branches.items() if found != {1, 2}]
    if incomplete:
        raise ValueError("Incomplete saved branch maps for round(s): {}".format(incomplete))
    rounds = sorted(branches)
    if not rounds or rounds != list(range(len(rounds))):
        raise ValueError("Expected contiguous saved rounds starting at 0 in {}".format(result_dir))
    return rounds


def remove_small_components(binary_map, min_size):
    """Remove 8-connected foreground components smaller than min_size."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_map.astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(binary_map, dtype=np.uint8)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_size:
            cleaned[labels == label] = 1
    return cleaned


def calculate_metrics(final_map, ground_truth):
    valid = (ground_truth == 0) | (ground_truth == 255)
    changed = ground_truth == 255
    unchanged = ground_truth == 0
    predicted = final_map.astype(bool)

    tp = int(np.count_nonzero(predicted & changed))
    fp = int(np.count_nonzero(predicted & unchanged))
    fn = int(np.count_nonzero(~predicted & changed))
    tn = int(np.count_nonzero(~predicted & unchanged))
    valid_count = int(np.count_nonzero(valid))
    changed_reference_count = int(np.count_nonzero(changed))

    oa = (tp + tn) / valid_count if valid_count else 0.0
    if valid_count:
        expected_agreement = (
            (tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)
        ) / (valid_count * valid_count)
        kc = (
            (oa - expected_agreement) / (1.0 - expected_agreement)
            if expected_agreement < 1.0 else 0.0
        )
    else:
        kc = 0.0
    f1_denominator = 2 * tp + fp + fn
    f1 = 2 * tp / f1_denominator if f1_denominator else 0.0

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "OA": oa,
        "KC": kc,
        "F1": f1,
        "ChangedReferenceCount": changed_reference_count,
        "ValidReferenceCount": valid_count,
    }


def write_metrics(path, dataset, metrics, rounds_used, min_component_size):
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("final_metrics")
    sheet.write(0, 0, "metric")
    sheet.write(0, 1, "value")
    values = [
        ("dataset", dataset),
        ("rounds_used", ",".join(str(index) for index in rounds_used)),
        ("round_count", len(rounds_used)),
        ("min_component_size", min_component_size),
        ("TP", metrics["TP"]),
        ("FP", metrics["FP"]),
        ("FN", metrics["FN"]),
        ("TN", metrics["TN"]),
        ("OA", metrics["OA"]),
        ("KC", metrics["KC"]),
        ("F1", metrics["F1"]),
        ("ChangedReferenceCount", metrics["ChangedReferenceCount"]),
        ("ValidReferenceCount", metrics["ValidReferenceCount"]),
    ]
    for row, (name, value) in enumerate(values, start=1):
        sheet.write(row, 0, name)
        sheet.write(row, 1, value)
    workbook.save(str(path))


def finalize_result(dataset, result_dir, root=None):
    if dataset not in DATASET_FILES:
        raise ValueError("Unknown dataset: {}".format(dataset))
    root = Path(root or Path(__file__).resolve().parent).resolve()
    result_dir = Path(result_dir)
    if not result_dir.is_absolute():
        result_dir = root / result_dir
    result_dir = result_dir.resolve()
    if not result_dir.is_dir():
        raise FileNotFoundError("BCTN result directory does not exist: {}".format(result_dir))

    all_rounds = get_complete_rounds(result_dir)
    rounds_used = all_rounds[-min(10, len(all_rounds)):]
    prior_path = root / DATASET_FILES[dataset]["prior"]
    truth_path = root / DATASET_FILES[dataset]["ground_truth"]
    if not prior_path.is_file():
        raise FileNotFoundError("SAG prior not found: {}".format(prior_path))
    if not truth_path.is_file():
        raise FileNotFoundError("Ground truth not found: {}".format(truth_path))

    prior = read_gray(prior_path).astype(np.float32) / 255.0
    ground_truth = read_gray(truth_path)
    expected_shape = ground_truth.shape
    if prior.shape != expected_shape:
        raise ValueError(
            "SAG prior shape {} does not match ground truth {}".format(
                prior.shape, expected_shape
            )
        )

    fused = np.zeros(expected_shape, dtype=np.float32)
    for round_index in rounds_used:
        branch_maps = []
        for branch in (1, 2):
            map_path = result_dir / "{}_rawpcx_{}.npy".format(round_index, branch)
            branch_map = np.load(str(map_path)).squeeze().astype(np.float32)
            if branch_map.shape != expected_shape:
                raise ValueError(
                    "Branch map shape {} does not match ground truth {}".format(
                        branch_map.shape, expected_shape
                    )
                )
            branch_maps.append(branch_map)
        fused = np.maximum(fused, np.maximum(branch_maps[0], branch_maps[1]))

    thresholded = (0.7 * fused + 0.3 * prior) > 0.5
    pixel_count = int(expected_shape[0] * expected_shape[1])
    min_component_size = max(1, pixel_count // 2000)
    final_map = remove_small_components(thresholded, min_component_size)
    metrics = calculate_metrics(final_map, ground_truth)

    map_path = result_dir / "final_CM.png"
    Image.fromarray((final_map * 255).astype(np.uint8), mode="L").save(map_path)
    workbook_path = result_dir / "{}_Eval_final.xls".format(dataset)
    write_metrics(workbook_path, dataset, metrics, rounds_used, min_component_size)

    print(
        "Final map: {} (rounds {}; min component size {})".format(
            map_path.relative_to(root), rounds_used, min_component_size
        ),
        flush=True,
    )
    print(
        "Final metrics: FP={FP}, FN={FN}, OA={OA:.6f}, KC={KC:.6f}, "
        "F1={F1:.6f}, changed-reference-count={ChangedReferenceCount}".format(**metrics),
        flush=True,
    )
    print("Final metrics workbook: {}".format(workbook_path.relative_to(root)), flush=True)

    return {
        "dataset": dataset,
        "result_dir": result_dir,
        "map_path": map_path,
        "workbook_path": workbook_path,
        "rounds_used": rounds_used,
        "min_component_size": min_component_size,
        **metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Create the manuscript's post-training final CM and metrics."
    )
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_FILES))
    parser.add_argument("--result-dir", required=True, help="BCTN output directory.")
    args = parser.parse_args(argv)
    finalize_result(args.dataset, args.result_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
