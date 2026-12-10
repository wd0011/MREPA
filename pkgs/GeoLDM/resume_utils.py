import os


RUNTIME_RESUME_OVERRIDES = (
    'resume',
    'start_epoch',
    'exp_name',
    'wandb_usr',
    'no_wandb',
    'online',
    'datadir',
    'num_workers',
    'debug_dataloader',
    'n_epochs',
    'batch_size',
    'n_report_steps',
    'test_epochs',
    'n_stability_samples',
    'visualize_every_batch',
    'save_model',
    'generate_epochs',
    'no_cuda',
    'dp',
    'ddp',
    'local_rank',
    'world_size',
    'cuda',
    'device',
)




def resolve_resume_checkpoint_path(
        resume_dir, start_epoch, epoch_pattern, fallback_names, label, required=True):
    candidates = []
    if start_epoch:
        candidates.append(epoch_pattern.format(epoch=start_epoch))
    if isinstance(fallback_names, str):
        fallback_names = (fallback_names,)
    candidates.extend(fallback_names)

    for candidate in candidates:
        path = os.path.join(resume_dir, candidate)
        if os.path.isfile(path):
            return path

    if not required:
        return None

    formatted = ', '.join(os.path.join(resume_dir, candidate) for candidate in candidates)
    raise FileNotFoundError(f'Could not find {label} checkpoint. Tried: {formatted}')


def resolve_resume_args_path(resume_dir, start_epoch):
    return resolve_resume_checkpoint_path(
        resume_dir=resume_dir,
        start_epoch=start_epoch,
        epoch_pattern='args_{epoch}.pickle',
        fallback_names=('args.pickle',),
        label='args',
    )


def merge_resume_args(cli_args, checkpoint_args):
    # Restore the saved layer weighting; default to learned when absent.
    checkpoint_args.repa_layer_weighting = getattr(
        checkpoint_args, "repa_layer_weighting", "learned"
    )
    runtime_values = {
        name: getattr(cli_args, name)
        for name in RUNTIME_RESUME_OVERRIDES
        if hasattr(cli_args, name)
    }

    for name, value in vars(cli_args).items():
        if not hasattr(checkpoint_args, name):
            setattr(checkpoint_args, name, value)

    for name, value in runtime_values.items():
        setattr(checkpoint_args, name, value)

    checkpoint_args.exp_name = runtime_values.get('exp_name', checkpoint_args.exp_name) + '_resume'
    checkpoint_args.break_train_epoch = False
    return checkpoint_args
