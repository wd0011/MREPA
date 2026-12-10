#!/bin/bash

NUM_GPUS=2

torchrun \
    --nproc_per_node=$NUM_GPUS \
    --master_port=29500 \
    main_qm9.py \
    --ddp=True \
    --exp_name=geoldm_qm9_ddp \
    --n_epochs=3000 \
    --n_stability_samples=1000 \
    --diffusion_noise_schedule=polynomial_2 \
    --diffusion_noise_precision=1e-5 \
    --diffusion_steps=1000 \
    --diffusion_loss_type=l2 \
    --batch_size=64 \
    --nf=256 \
    --n_layers=9 \
    --lr=1e-4 \
    --normalize_factors="[1,4,10]" \
    --test_epochs=20 \
    --ema_decay=0.9999 \
    --train_diffusion \
    --trainable_ae \
    --latent_nf=1
