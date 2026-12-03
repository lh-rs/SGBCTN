# SGBCTN: One-click release

Repository: <https://github.com/lh-rs/SGBCTN>

This repository is a self-contained release of the Structure-Adaptive Graph
guided Bidirectional Co-Teaching Network (SGBCTN) for heterogeneous
bi-temporal change detection. The pipeline has two stages:

1. **SAG** builds a structure-adaptive graph and produces a translated image
   and initial pseudo-change map.
2. **BCTN** iteratively trains two bidirectional co-teaching subnetworks and
   fuses their change maps.

All hyperparameters are hard-coded to the release defaults; no tuning is
required. All paths are relative to this folder.

## Datasets

The datasets are **not** included in this repository. The four classic
benchmark pairs are publicly available from the original releases cited
below; download them and arrange the files exactly as follows:

```text
dataset/
  #4Gloucester/       im1.jpg  im2.jpg  im3.jpg
  Tianhe/             im1.bmp  im2.bmp  im3.bmp
  ShuguangVillage2/   im1.png  im2.png  im3.png
  Italy/              im1.bmp  im2.bmp  im3.bmp
```

`im1`/`im2` are the pre-/post-event images and `im3` is the change reference
map. The directory names are exact, including the leading `#` of
`#4Gloucester`.

The bundled pairs used by the manuscript are the Gloucester and Italy
datasets associated with Sun et al., *Graph Signal Processing for
Heterogeneous Change Detection*, IEEE Transactions on Geoscience and Remote
Sensing, 2022, <https://doi.org/10.1109/TGRS.2022.3221489>, and the Tianhe
and Shuguang pairs associated with Liu et al., *A Probabilistic Model Based
on Bipartite Convolutional Neural Network for Unsupervised Change Detection*,
IEEE Transactions on Geoscience and Remote Sensing, 2022,
<https://doi.org/10.1109/TGRS.2021.3071347>. Please consult the original
releases for data-use terms and cite the original data papers as appropriate.

## Install

Use Python with a CUDA-enabled PyTorch installation and a working NVIDIA CUDA
driver. The training code uses `.cuda()` unconditionally; CPU-only execution is
not supported. Install a PyTorch wheel compatible with the machine's CUDA
runtime, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

The release was assembled from the final SGBCTN code tree.

## One-click run

From this directory:

```bash
python run.py
```

This runs SAG and then BCTN for all four datasets with the release defaults.
Matplotlib is forced to the non-interactive `Agg` backend for headless
execution. The default computation is intentionally substantial; a quick
end-to-end check is:

```bash
python run.py --smoke
```

The smoke mode uses one SAG epoch and one BCTN round with one inner iteration.
It is for checking installation and the pipeline, not for evaluating model
quality.

Examples:

```bash
python run.py --datasets Italy
python run.py --datasets Italy Tianhe --seed 7
python run.py --datasets Italy --seeds 1 2 3
python run.py --datasets Italy --seeds Italy=13
python run.py --datasets Italy --skip-sag
python run.py --seeds 1 2 3 4 5 6 7 8 9 10
```

`--datasets` accepts space-separated or comma-separated dataset names.
`--seed` applies one BCTN seed to every selected dataset. `--seeds` accepts
multiple global seed values and runs BCTN once per value, or accepts
`DATASET=SEED,...` mappings for per-dataset overrides. The manuscript's
ten-seed means use `--seeds 1 2 3 4 5 6 7 8 9 10`; `--seed 0` restores the
original per-dataset setup seeds. SAG uses its fixed per-dataset setup seeds.
`--skip-sag` requires the corresponding existing
`step1_ST/<dataset>/P_model_0_lambda_*.jpg` files.

The scripts can also be run directly:

```bash
python SAG.py
python train.py
```

`SAG.py` accepts `SAG_DATASETS` (comma-separated; default is all four) and
`SAG_EPOCHS` (default `300`). `train.py` accepts `SG_DATASETS`, `SG_SEED`,
`SG_EPOCHS` (default `50`) and `SG_ITERS` (default `100`). `SG_SEED` supports a
global integer or comma-separated `DATASET=SEED` mapping. `run.py --smoke`
sets these stage controls to one for the end-to-end check.

## Defaults

| Setting | Release default |
| --- | --- |
| Datasets | `#4Gloucester`, `Tianhe`, `ShuguangVillage2`, `Italy` |
| SAG lambda | `0.9` for Gloucester, Shuguang, and Italy; `0.4` for Tianhe |
| BCTN unchanged-pixel weight `m` | `0.1`, except `0.2` for Tianhe |
| SAG epochs | 300 |
| BCTN rounds × inner iterations | 50 × 100 |
| Graph segmentation scale | `tau = 50`, approximately `K = H × W / 50` superpixels |
| Feature channels | 20 |
| BCTN fusion | Final map uses the pixelwise max of both subnetworks' raw probability maps over the last 10 rounds; `0.7 × fused + 0.3 × P0 > 0.5`, then remove 8-connected components smaller than `max(1, N // 2000)` |
| `run.py` BCTN seed | 1 |

The BCTN keeps the source configuration: cross reconstruction, co-teaching,
asymmetric gradient truncation and independent branch noise are enabled; the
contrastive term is weighted by 3 after the first 20 inner iterations in each
round. The per-pixel unchanged-region weight is `m` as shown above. `train.py`
also retains the original environment-based seed and dataset selection.

There are two distinct fusions. During iterative training, `train.py` retains
the per-round arithmetic mean of the two binary subnet maps as its training
target and writes the corresponding `*_Eval.xls`. After training,
`finalize.py` creates the manuscript's reported final map: the pixelwise max
across both subnetworks' raw probability maps and the last `min(10, K)` rounds,
combined with the SAG prior as `0.7 × fused + 0.3 × P0 > 0.5`, followed by
8-connected component removal. One-click summaries and final metrics refer to
this postprocessed final map, not the per-round training-target workbook.

## Outputs

- `step1_ST/<dataset>/`: SAG's translated image (`Z_model_...jpg`), difference
  image (`D_model_...jpg`), pseudo-label (`P_model_...jpg`) and evaluation
  workbook.
- `result_SGBCTN_release/`: BCTN intermediate/final maps, arrays and per-dataset
  `*_Eval.xls` training-target workbooks, plus `final_CM.png` and
  `*_Eval_final.xls` for the manuscript's final map and its FP/FN/OA/KC/F1
  metrics (computed using only GT values 255 and 0) and changed-reference count.

The training script refuses to overwrite an existing BCTN result directory.
Choose a different seed or move/archive prior results before repeating the
same run. SAG output paths are deterministic and are refreshed by each SAG
run.

## Hardware and runtime

CUDA is mandatory. The manuscript experiments used an NVIDIA GeForce RTX 5090;
memory requirements and run time depend on GPU, CUDA/PyTorch versions, and
scene dimensions. The complete default is 1,200 SAG optimization epochs and
20,000 BCTN inner iterations across four datasets. Plan for roughly **8–24
GPU-hours on a recent high-end CUDA GPU**, and potentially longer on lower-end
hardware or larger scenes. This is an order-of-magnitude estimate, not a
benchmark of this release; run the smoke check and a one-dataset pilot to
estimate local wall time. Do not use smoke-mode timing to extrapolate directly
without accounting for the full iteration counts.

## Citation

If you use this code, please cite the original dataset papers above and the
SGBCTN manuscript:

> Structure-Adaptive Graph Guided Bidirectional Co-Teaching Network (SGBCTN),
> *Remote Sensing*, manuscript ID `remotesensing-4684023`.
> Code: <https://github.com/lh-rs/SGBCTN>

## License

No `LICENSE` file was present in the source code tree, so none is supplied here.
Please check the code and dataset owners' terms before redistribution or
commercial use.
