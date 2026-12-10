# GeoLDM with MREPA

This package adapts [GeoLDM](https://github.com/MinkaiXu/GeoLDM), built on [EDM](https://github.com/ehoogeboom/e3_diffusion_for_molecules). Follow the [installation and data instructions](../../README.md#installation) first. Run the commands below in `pkgs/GeoLDM` with the shared datasets under `../../data`.

## Unconditional QM9

Use the same latent diffusion settings for both runs. The baseline reads `qm9/`. MREPA reads `qm9_repa/` during training.

```bash
common=(
  --datadir "$PWD/../../data" --train_diffusion --trainable_ae --latent_nf 1
  --n_epochs 3000 --n_stability_samples 1000 --test_epochs 20
  --diffusion_noise_schedule polynomial_2 --diffusion_noise_precision 1e-5
  --diffusion_steps 1000 --diffusion_loss_type l2 --batch_size 64
  --nf 256 --n_layers 9 --lr 1e-4 --normalize_factors '[1,4,10]' --ema_decay 0.9999
)
python main_qm9.py "${common[@]}" --exp_name geoldm_qm9 \
  --model egnn_dynamics --dataset qm9
python main_qm9.py "${common[@]}" --exp_name geoldm_qm9_uncond_repa_cls \
  --model egnn_repa_dynamics --dataset qm9_repa --alignment_layer -1 \
  --repa_align_types node edge cls --cls_z_dim 1536 --align_factor 0.5
```

For an ablation, use a new experiment name. Choose targets with `--repa_align_types`. Graph alignment requires `cls` and a positive `--cls_z_dim`. Use `--alignment_layer -1` for all layers or a one-based index for a single layer. With all layers, `--repa_layer_weighting uniform` replaces learned weights with equal weights for each target. Resume uses the saved weighting mode.

## Conditional QM9 and evaluation

The baseline launcher expects plain QM9 under `qm9/temp/qm9/`. Link that directory to your shared `data/qm9/` split if needed. The MREPA launcher accepts `DATADIR`.

```bash
bash train_qm9_conditional_plain.sh alpha
DATADIR="$PWD/../../data" bash train_qm9_conditional_repa.sh alpha
```

See the [property evaluator](qm9/property_prediction/README.md) and [conditional evaluation example](../../README.md#training-and-evaluation). For unconditional evaluation and visualization, run:

```bash
python eval_analyze.py --model_path outputs/geoldm_qm9_uncond_repa_cls --n_samples 10000
python eval_sample.py --model_path outputs/geoldm_qm9_uncond_repa_cls --n_tries 100
```

## Multi-GPU training

Set `NUM_GPUS` in the selected script. Use `bash run_qm9_ddp.sh` for the QM9 baseline (default data root `qm9/temp`). For [GEOM-Drugs](../../README.md#geom-drugs), use `bash run_ddp.sh` for the baseline or `bash run_ddp_repa.sh` for MREPA. Both use `data/geom/` under this package.

## GeoLDM citation

```bibtex
@inproceedings{xu2023geometric,
  title={Geometric Latent Diffusion Models for 3D Molecule Generation},
  author={Minkai Xu and Alexander Powers and Ron Dror and Stefano Ermon and Jure Leskovec},
  booktitle={International Conference on Machine Learning},
  year={2023},
  organization={PMLR}
}
```
