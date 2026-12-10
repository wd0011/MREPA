#!/bin/bash

NUM_GPUS=4

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    main_geom_drugs.py \
    --ddp=True \
    --exp_name=geoldm_drugs_ddp_repa \
    --n_epochs=3000 \
    --n_stability_samples=200 \
    --diffusion_noise_schedule=polynomial_2 \
    --diffusion_steps=1000 \
    --diffusion_noise_precision=1e-5 \
    --diffusion_loss_type=l2 \
    --batch_size=16 \
    --nf=256 \
    --n_layers=4 \
    --lr=1e-4 \
    --normalize_factors="[1,4,10]" \
    --test_epochs=25 \
    --ema_decay=0.9999 \
    --normalization_factor=1 \
    --model=egnn_repa_dynamics \
    --visualize_every_batch=100000 \
    --train_diffusion \
    --trainable_ae \
    --latent_nf=2 \
    --num_workers=4 \
    --alignment_layer=-1
