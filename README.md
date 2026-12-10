# MREPA

MREPA adds representation alignment to diffusion models for 3D molecule generation. During training, the denoising network learns from both the generation objective and molecular features extracted by a pretrained UniMol2 encoder. Alignment connects atom, atom-pair and whole-molecule representations across denoising layers, with configurable targets and layer weighting.

This repository implements MREPA on EDM and GeoLDM. It supports unconditional and property-conditioned generation on QM9, and unconditional generation on GEOM-Drugs. The training code includes baseline models and alignment variants for comparing different representation targets and layers.

The analysis workflow examines the denoising network's hidden features before the alignment projectors. CKA/CKNNA compare these features with the pretrained encoder's representations; linear probes measure how well atom, pair and molecular properties can be predicted from frozen features. Use the repository to train and evaluate generators, or analyze representations from an existing checkpoint.

## Installation

Linux, conda and an NVIDIA GPU compatible with CUDA 12.1 are required.

```bash
bash install.sh
conda activate mrepa
```

To install at a specific location, pass the environment path to `install.sh` and activate that path.

## Data preparation

Run preprocessing and analysis commands from the repository root. EDM and GeoLDM share the same QM9 and GEOM-Drugs data, splits and cached teacher representations.

Teacher weights download to `pkgs/unimol_tools/unimol_tools/weights/` by default. Use `UNIMOL_WEIGHT_DIR` to change the download location. Keep preprocessing batch size and molecule order consistent: UniMol2 pair representations depend on batch padding length.

### QM9

Use `qm9/` for baseline and property-evaluator training, and `qm9_repa/` for MREPA training and representation analysis:

```text
data/
  raw/dsgdb9nsd.xyz.tar.bz2
  qm9/{train,valid,test}.npz
  qm9_repa/{train,valid,test}.npz
```

Prepare plain QM9 splits with the existing downloader:

```bash
DATA_ROOT="$PWD/data"
(
  cd pkgs/GeoLDM
  python - "$DATA_ROOT" <<'PY'
import sys
from qm9.data.prepare import prepare_dataset
prepare_dataset(sys.argv[1], 'qm9', cleanup=False)
PY
)
```

For teacher representations, download the XYZ archive from [QM9](https://figshare.com/collections/Quantum_chemistry_structures_and_properties_of_134_kilo_molecules/978904) and preprocess it:

```bash
mkdir -p data/raw
curl -L --fail https://ndownloader.figshare.com/files/3195389 \
  -o data/raw/dsgdb9nsd.xyz.tar.bz2
python -m data_preprocess.data.get_qm9_repr \
  --qm9-data "$PWD/data/raw/dsgdb9nsd.xyz.tar.bz2" \
  --qm9-dir "$PWD/data/qm9_repa" \
  --model-size 1.1B --cuda-id 0 --no-cleanup
```

The helper downloads the exclusion list and atomic reference energies. Training `--datadir` and analysis `data.qm9_dir` point to the parent directory, here `$PWD/data`.

For conditional generation, following EDM and GeoLDM, the QM9 training set is divided into two halves: `first_half` for training the property evaluator and `second_half` for training the conditional generator. The data loader handles this split automatically.

### GEOM-Drugs

Place `geom_drugs_1.npy` and its matching `geom_permutation.npy` together. To build the source array from `drugs_crude.msgpack`, obtain the raw data using the [GeoLDM data instructions](https://github.com/MinkaiXu/GeoLDM/blob/main/data/geom/README.md), then run:

```bash
python pkgs/GeoLDM/build_geom_dataset.py \
  --data_dir /absolute/path/to/geom \
  --data_file drugs_crude.msgpack --conformations 1
```

This selects one lowest-energy conformer per molecule with hydrogens retained. Copy the bundled [permutation](data/geom/geom_permutation.npy) beside the source array:

```bash
cp data/geom/geom_permutation.npy /absolute/path/to/geom/
```

The permutation indexes conformers in source order; use the same ordering when rebuilding the source.

Generate the MREPA training cache:

```bash
python -m data_preprocess.data.drugs_geoldm \
  --data_file /absolute/path/to/geom/geom_drugs_1.npy \
  --save_dir /absolute/path/to/geom \
  --model_size 1.1B --cuda_id 0 --batch_size 8
```

The output directory contains:

```text
geom/
  geom_drugs_1.npy
  geom_permutation.npy
  train/<source_index>.npz
  val/<source_index>.npz
  test/<source_index>.npz
```

For GeoLDM, place this directory at `pkgs/GeoLDM/data/geom/`, or symlink that path to it. For EDM, set `--geom_data_file` to its source array and `--repa_geom_root` to the directory. Baseline training uses the source and permutation.

Preprocessing device indices refer to CUDA-visible devices.

## Training and evaluation

The following examples train MREPA models conditioned on molecular polarizability (`alpha`) on the shared QM9 data. Run from the repository root.

**EDM** — `pkgs/e3_diffusion_for_molecules/train_edm_qm9_cond_repa.sh`:

```bash
DATADIR="$PWD/data" GPU_ID=0 CONDITIONING=alpha \
  bash pkgs/e3_diffusion_for_molecules/train_edm_qm9_cond_repa.sh
```

**GeoLDM** — `pkgs/GeoLDM/train_qm9_conditional_repa.sh`:

```bash
DATADIR="$PWD/data" CUDA_VISIBLE_DEVICES=0 \
  bash pkgs/GeoLDM/train_qm9_conditional_repa.sh alpha
```

Adjust training settings in the selected script. To select another task:

- **EDM:** use `train_edm_qm9_{plain,repa}.sh` for unconditional QM9 and `train_edm_qm9_cond_{plain,repa}.sh` for conditional QM9. Set `DATADIR`, `GPU_ID` and, for conditional runs, `CONDITIONING`. Drugs uses `train_e3_edm_geom_drugs_{base,repa}.sh`; set `GEOM_DATA_FILE` for baseline or `REPA_GEOM_DATA_FILE` and `REPA_GEOM_ROOT` for MREPA. `GEOLDM_DATA_FILE` selects the source used for the scripts' geometry comparison.
- **GeoLDM:** use `train_qm9_conditional_{plain,repa}.sh` for conditional QM9. For unconditional QM9, use `main_qm9.py` with `--dataset qm9` / `--model egnn_dynamics` for baseline, or `--dataset qm9_repa` / `--model egnn_repa_dynamics` for MREPA, with conditioning left empty. The [GeoLDM training examples](pkgs/GeoLDM/README.md) provide full argument sets. Drugs uses `run_ddp.sh` or `run_ddp_repa.sh`; set `NUM_GPUS` in the script and run it from `pkgs/GeoLDM`.

Run Python training entry points from their package directory. `alignment_layer=-1` selects all layers; positive indices are 1-based. The `repa_align_types` values are `node` (atom), `edge` (atom pair) and `cls` (whole molecule).

For example, evaluate an alpha-conditioned GeoLDM model with its property evaluator:

```bash
MODEL_ROOT="$PWD/models"
cd pkgs/GeoLDM
python eval_conditional_qm9.py \
  --generators_path "$MODEL_ROOT/geoldm/qm9/conditional/alpha/mrepa" \
  --classifiers_path "$MODEL_ROOT/evaluators/qm9/alpha" \
  --property alpha --task edm --iterations 10 --batch_size 10 \
  --exp_name eval_geoldm_alpha
```

Here `--task edm` selects generated-molecule evaluation in both backbones. The entry point loads data paths from the saved model arguments; set their `datadir` to your prepared QM9 data location. Use `eval_analyze.py` for general generation evaluation and `qm9/property_prediction/main_qm9_prop.py` to train property evaluators.

A property evaluator predicts properties of generated molecules to assess conditional generation. A linear probe predicts labels from frozen denoising features to assess the information contained in those features.

## Representation analysis

Copy the shared template, set model/data paths and choose `task: "qm9"` or `"geom_drugs"`:

```bash
cp results_analysis/analysis_config.json.example analysis_config.json
python results_analysis/run_analysis.py analysis_config.json --dry-run
python results_analysis/run_analysis.py analysis_config.json --stage check
python results_analysis/run_analysis.py analysis_config.json --stage all
```

`--dry-run` previews commands; `check` validates inputs; `all` runs the workflow. Relative paths are resolved against the JSON file's directory.

| Configuration | Value |
| --- | --- |
| `gpu_id` | Physical GPU index |
| `data.qm9_dir` | Parent of `qm9_repa/` |
| `data.geom_source` | Path to `geom_drugs_1.npy` |
| `output_dir` | Analysis output directory |
| `models` | Model entries with `name`, `backbone`, `variant`, `conditioning`, `checkpoint` and `args_pickle` |
| `qm9` / `geom_drugs` | Settings for the selected task |

Models run sequentially. Set `backbone` to `edm` or `geoldm` and provide the model’s weights and `args.pickle`.

### QM9

Set `conditioning` to `[]` for unconditional models or a property list such as `["alpha"]`. Property names are `mu`, `alpha`, `homo`, `lumo`, `gap` and `Cv`. Model `name` must be unique and use letters, digits, `_`, `.` or `-`.

| Model | Analysis `variant` |
| --- | --- |
| Base | `baseline` |
| Full MREPA | `all_layer_node_edge_cls` |
| Remove one alignment target | `all_layer_node_edge`, `all_layer_edge_cls`, `all_layer_node_cls` |
| Single target | `all_layer_node_only`, `all_layer_edge_only`, `all_layer_graph_only` |
| Equal layer weights | `all_layer_node_edge_cls_uniform` |
| Final-layer alignment | `single_layer_node_edge_cls` |

For older GeoLDM node/edge args without `repa_align_types`, add `legacy_missing_align_types_as_node_edge: true` to the model entry.

The workflow extracts raw denoising features, then runs the phases in `qm9.phases`. For CKNNA and linear probes, set `phases: ["alignment", "probe"]` and `alignment_metrics: ["cknna"]`. Use `--stage alignment` or `--stage probe` to run either phase separately. Conditional graph probes omit the conditioning property.

Outputs are stored under `sampling_manifests/`, `features/` and `results/`. Set `qm9.keep_features: true` to retain raw features after analysis.

### GEOM-Drugs

Use `variant: "baseline"` or `"mrepa"`, with `conditioning: []`. Each backbone/variant pair identifies one model per run.

The workflow is `prepare → targets → extract → metrics`. These stages can also be selected through `--stage`; `smoke` performs a short extraction check. The `prepare` and `targets` stages build the analysis cohort and teacher targets from the source/permutation pair.

Results are written to `metrics/results.json`; intermediate data remain in `cohort/`, `targets/` and `features/`. Use a fresh output directory for each run.

The Drugs analysis uses a fixed protocol: normalized diffusion time 0.1, layers 1–4, noise/probe seeds 0/1/2, and node/edge features for C, N, O, F, P, S, Cl and Br. For each feature level (atom or atom pair), it samples up to 10,000 feature rows for CKNNA and 200,000/20,000/20,000 feature rows for probe training/validation/testing, with 90 probe epochs. Use the same extraction batch size across compared models because it affects noise generation.

## Model downloads

Pretrained models and their configurations are available on [Google Drive](https://drive.google.com/drive/folders/1xAdIhf1zpdUSqu3s-AKEL9RzpT56cSkJ?usp=drive_link).

Extract the model bundle as `models/`, or point the analysis configuration to its location:

```text
models/
  edm/qm9/{unconditional,conditional/<property>}/<variant>/
  geoldm/qm9/{unconditional,conditional/<property>}/<variant>/
  geoldm/geom_drugs/unconditional/{base,mrepa}/
  evaluators/qm9/<property>/
```

## Third-party source

- [GeoLDM](https://github.com/MinkaiXu/GeoLDM) — MIT; [original license](pkgs/GeoLDM/LICENSE).
- [EDM](https://github.com/ehoogeboom/e3_diffusion_for_molecules) — MIT; [original license](pkgs/e3_diffusion_for_molecules/LICENSE).
- [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) — MIT; [original license](pkgs/unimol_tools/LICENSE). The bundled toolkit retains version `0.1.2.post1`, with Uni-Mol v1 pair-feature export and the UniMol2 padding-key mask update.
