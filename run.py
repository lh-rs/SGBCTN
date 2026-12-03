#!/usr/bin/env python3
"""Run the released SAG + BCTN pipeline without editing source files."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


DATASETS = ["#4Gloucester", "Tianhe", "ShuguangVillage2", "Italy"]
SAG_LAMBDAS = {
    "#4Gloucester": "0.9",
    "Tianhe": "0.4",
    "ShuguangVillage2": "0.9",
    "Italy": "0.9",
}


def parse_datasets(values):
    if not values:
        return DATASETS.copy()
    datasets = [item.strip() for value in values for item in value.split(",") if item.strip()]
    unknown = [dataset for dataset in datasets if dataset not in DATASETS]
    if unknown:
        raise ValueError("Unknown dataset(s): {}".format(", ".join(unknown)))
    if len(set(datasets)) != len(datasets):
        raise ValueError("Each dataset may be listed only once.")
    if not datasets:
        raise ValueError("At least one dataset is required.")
    return datasets


def parse_seed_options(args, datasets):
    """Return either a list of global seeds or a per-dataset SG_SEED map."""
    if args.seeds:
        entries = [piece.strip() for value in args.seeds for piece in value.split(",") if piece.strip()]
        if any("=" in entry for entry in entries):
            if not all("=" in entry for entry in entries):
                raise ValueError("--seeds cannot mix numeric seeds and DATASET=SEED mappings.")
            seed_map = {}
            for entry in entries:
                dataset, separator, seed = entry.partition("=")
                dataset = dataset.strip()
                if not separator or dataset not in DATASETS:
                    raise ValueError("Invalid per-dataset seed mapping: {!r}".format(entry))
                if dataset in seed_map:
                    raise ValueError("Duplicate seed mapping for {}".format(dataset))
                try:
                    seed_map[dataset] = int(seed.strip())
                except ValueError as exc:
                    raise ValueError("Seed values must be integers: {!r}".format(entry)) from exc
            unused = sorted(set(seed_map) - set(datasets))
            if unused:
                raise ValueError("Seed mapping includes unselected dataset(s): {}".format(", ".join(unused)))
            return [",".join("{}={}".format(name, value) for name, value in seed_map.items())]

        try:
            seeds = [int(entry) for entry in entries]
        except ValueError as exc:
            raise ValueError("--seeds expects integers or DATASET=SEED mappings.") from exc
        if not seeds:
            raise ValueError("--seeds requires at least one seed.")
        if len(set(seeds)) != len(seeds):
            raise ValueError("--seeds must not contain duplicate seeds.")
        if len(seeds) > 1 and 0 in seeds:
            raise ValueError("Seed 0 selects per-dataset defaults and cannot be combined with other seeds.")
        return [str(seed) for seed in seeds]

    return [str(args.seed if args.seed is not None else 1)]


def make_parser():
    parser = argparse.ArgumentParser(
        description="Run SAG initialization followed by the SGBCTN BCTN training pipeline."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        metavar="DATASET",
        help="Datasets to run (space- or comma-separated; defaults to all four).",
    )
    seed_group = parser.add_mutually_exclusive_group()
    seed_group.add_argument(
        "--seed",
        type=int,
        help="One BCTN seed applied to all selected datasets (default: 1).",
    )
    seed_group.add_argument(
        "--seeds",
        nargs="+",
        metavar="SEED",
        help=(
            "Run several BCTN seeds (e.g. --seeds 1 2 ... 10), or set "
            "per-dataset seeds with DATASET=SEED,... ."
        ),
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use 1 SAG epoch and 1 BCTN round with 1 inner iteration.",
    )
    parser.add_argument(
        "--skip-sag",
        action="store_true",
        help="Reuse existing step1_ST/<dataset>/P_model... maps instead of running SAG.",
    )
    return parser


def run_stage(label, script, env, root):
    print("\n=== {} ===".format(label), flush=True)
    started = time.perf_counter()
    try:
        subprocess.run([sys.executable, str(root / script)], cwd=str(root), env=env, check=True)
    except subprocess.CalledProcessError as exc:
        print("{} failed with exit code {}.".format(label, exc.returncode), file=sys.stderr)
        return exc.returncode, time.perf_counter() - started
    elapsed = time.perf_counter() - started
    print("{} completed in {:.1f} seconds.".format(label, elapsed), flush=True)
    return 0, elapsed


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        datasets = parse_datasets(args.datasets)
        seed_runs = parse_seed_options(args, datasets)
    except ValueError as exc:
        parser.error(str(exc))

    root = Path(__file__).resolve().parent
    if args.smoke:
        sag_epochs, train_epochs, train_iters = 1, 1, 1
    else:
        sag_epochs, train_epochs, train_iters = 300, 50, 100

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["SAG_DATASETS"] = ",".join(datasets)
    env["SAG_EPOCHS"] = str(sag_epochs)

    sag_outputs = {
        dataset: root / "step1_ST" / dataset / "P_model_0_lambda_{}.jpg".format(SAG_LAMBDAS[dataset])
        for dataset in datasets
    }
    if args.skip_sag:
        missing = [str(path.relative_to(root)) for path in sag_outputs.values() if not path.is_file()]
        if missing:
            parser.error(
                "--skip-sag requested, but required SAG map(s) are missing: {}".format(", ".join(missing))
            )
        print("Skipping SAG; reusing existing pseudo-label maps.", flush=True)
    else:
        code, _ = run_stage("SAG ({} epoch(s))".format(sag_epochs), "SAG.py", env, root)
        if code:
            return code

    missing = [str(path.relative_to(root)) for path in sag_outputs.values() if not path.is_file()]
    if missing:
        print("SAG output check failed; missing: {}".format(", ".join(missing)), file=sys.stderr)
        return 1

    result_root = root / "result_SGBCTN_release"
    finalized_runs = []
    for seed in seed_runs:
        existing_result_dirs = {
            path for path in result_root.iterdir() if path.is_dir()
        } if result_root.exists() else set()
        train_env = env.copy()
        train_env["SG_DATASETS"] = ",".join(datasets)
        train_env["SG_SEED"] = seed
        train_env["SG_EPOCHS"] = str(train_epochs)
        train_env["SG_ITERS"] = str(train_iters)
        code, _ = run_stage(
            "BCTN (seed {}; {} round(s) x {} iteration(s))".format(seed, train_epochs, train_iters),
            "train.py",
            train_env,
            root,
        )
        if code:
            return code
        created_result_dirs = sorted(
            (
                path for path in result_root.iterdir()
                if path.is_dir() and path not in existing_result_dirs
            ),
            key=lambda path: path.name.lower(),
        )
        try:
            from finalize import finalize_result

            for dataset in datasets:
                matching_dirs = [
                    path for path in created_result_dirs
                    if path.name.startswith(dataset + "_")
                ]
                if len(matching_dirs) != 1:
                    raise RuntimeError(
                        "Expected one new BCTN result directory for {}; found {}".format(
                            dataset, [path.name for path in matching_dirs]
                        )
                    )
                finalized_runs.append(
                    (seed, finalize_result(dataset, matching_dirs[0], root=root))
                )
        except Exception as exc:
            print("Final-map generation failed: {}".format(exc), file=sys.stderr)
            return 1

    print("\n=== Output summary ===")
    for dataset, path in sag_outputs.items():
        print("SAG pseudo-label: {}".format(path.relative_to(root)))
    for seed, result in finalized_runs:
        print(
            "{} seed {}: final map {}; FP={} FN={} OA={:.6f} KC={:.6f} "
            "F1={:.6f} changed-reference-count={}; metrics {}".format(
                result["dataset"],
                seed,
                result["map_path"].relative_to(root),
                result["FP"],
                result["FN"],
                result["OA"],
                result["KC"],
                result["F1"],
                result["ChangedReferenceCount"],
                result["workbook_path"].relative_to(root),
            )
        )
    print("BCTN result root: {}".format(result_root.relative_to(root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
