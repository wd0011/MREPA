# EDM with MREPA

This package adapts [E(3) Equivariant Diffusion for Molecule Generation in 3D](https://github.com/ehoogeboom/e3_diffusion_for_molecules). Start with the [shared installation and data preparation](../../README.md#installation). Run the following commands from `pkgs/e3_diffusion_for_molecules`.

## QM9

```bash
export DATADIR="$PWD/../../data"
bash train_edm_qm9_plain.sh
bash train_edm_qm9_repa.sh
CONDITIONING=alpha bash train_edm_qm9_cond_plain.sh
CONDITIONING=alpha bash train_edm_qm9_cond_repa.sh
```

The baseline uses `qm9/`. MREPA uses `qm9_repa/` with cached atom, pair and graph targets during training. Sampling and evaluation use the saved generator.

Use `REPA_ALIGN_TYPES` to select targets and `ALIGNMENT_LAYER` to select all layers (`-1`) or one layer (one-based). Graph alignment requires `cls` and a positive `REPA_CLS_Z_DIM`. For equal weights across layers, start a fresh run:

```bash
REPA_LAYER_WEIGHTING=uniform EXP_NAME=edm_qm9_repa_uniform bash train_edm_qm9_repa.sh
```

Uniform weighting averages the layer losses separately for each target, then sums the target losses and applies `ALIGN_FACTOR`. It skips learned gates and their regularization. Resume uses the saved mode, which defaults to `learned` for older checkpoints.

## GEOM-Drugs

Prepare the [shared source, permutation and cache](../../README.md#geom-drugs). Set the paths below to the shared data directory. The launchers check the source against `GEOLDM_DATA_FILE` before training.

```bash
export GEOM_DATA_FILE="$PWD/../../data/geom/geom_drugs_1.npy"
export GEOLDM_DATA_FILE="$PWD/../GeoLDM/data/geom/geom_drugs_1.npy"
export REPA_GEOM_DATA_FILE="$GEOM_DATA_FILE"
export REPA_GEOM_ROOT="$PWD/../../data/geom"
bash run_geom_drugs.sh
bash run_geom_drugs_repa.sh
```

Both launchers use four GPUs and a global batch of 64 by default. Set `NUM_GPUS` and `GPU_IDS` together. The global batch must divide evenly across processes. Reduce `NUM_WORKERS` or `PREFETCH_FACTOR` if the training cache puts pressure on host memory.

Training uses cached representations from `train/`. Validation, testing and generation use raw conformers. Keep the source array and its permutation together when resuming or evaluating a checkpoint.

## Evaluation

```bash
python eval_analyze.py --model_path outputs/edm_qm9_repa --n_samples 10000
python eval_sample.py --model_path outputs/edm_qm9_repa --n_tries 100
```

For conditional generation, train a [QM9 property evaluator](qm9/property_prediction/README.md) and pass its directory to `eval_conditional_qm9.py` along with the generator directory and property. See the [evaluation example](../../README.md#training-and-evaluation) for the shared arguments.
