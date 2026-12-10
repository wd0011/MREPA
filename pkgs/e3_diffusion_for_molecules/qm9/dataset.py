from torch.utils.data import DataLoader
from torch.utils.data import get_worker_info
from qm9.data.args import init_argparse
from qm9.data.collate import PreprocessQM9
from qm9.data.utils import initialize_datasets
import os
import sys
import faulthandler


def debug_dataloader_worker_init(worker_id):
    faulthandler.enable(file=sys.stderr, all_threads=True)
    print(
        f"[DataLoader debug] worker_id={worker_id} pid={os.getpid()} faulthandler enabled",
        file=sys.stderr,
        flush=True,
    )


def _debug_value_summary(value):
    if hasattr(value, 'shape'):
        return f"{type(value).__name__}(shape={tuple(value.shape)}, dtype={getattr(value, 'dtype', None)})"
    return type(value).__name__


class DebugCollateWrapper:
    def __init__(self, collate_fn):
        self.collate_fn = collate_fn

    def __call__(self, batch):
        try:
            return self.collate_fn(batch)
        except Exception as exc:
            worker_info = get_worker_info()
            worker_id = worker_info.id if worker_info is not None else 'main'
            print(
                f"[DataLoader debug] collate failed in worker={worker_id} pid={os.getpid()} "
                f"batch_size={len(batch)} error={type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
            for sample_idx, sample in enumerate(batch[:3]):
                if isinstance(sample, dict):
                    keys = sorted(sample.keys())
                    print(
                        f"[DataLoader debug] sample[{sample_idx}] keys={keys}",
                        file=sys.stderr,
                        flush=True,
                    )
                    for key in keys:
                        print(
                            f"[DataLoader debug] sample[{sample_idx}][{key}]={_debug_value_summary(sample[key])}",
                            file=sys.stderr,
                            flush=True,
                        )
                else:
                    print(
                        f"[DataLoader debug] sample[{sample_idx}] type={type(sample).__name__}",
                        file=sys.stderr,
                        flush=True,
                    )
            raise


def retrieve_dataloaders(cfg):
    if 'qm9' in cfg.dataset:
        batch_size = cfg.batch_size
        num_workers = cfg.num_workers
        filter_n_atoms = cfg.filter_n_atoms
        # Initialize dataloader
        args = init_argparse('qm9')
        # data_dir = cfg.data_root_dir
        args, datasets, num_species, charge_scale = initialize_datasets(args, cfg.datadir, cfg.dataset,
                                                                        subtract_thermo=args.subtract_thermo,
                                                                        force_download=args.force_download,
                                                                        remove_h=cfg.remove_h)
        qm9_to_eV = {'U0': 27.2114, 'U': 27.2114, 'G': 27.2114, 'H': 27.2114, 'zpve': 27211.4, 'gap': 27.2114, 'homo': 27.2114,
                     'lumo': 27.2114}

        for dataset in datasets.values():
            dataset.convert_units(qm9_to_eV)

        if filter_n_atoms is not None:
            print("Retrieving molecules with only %d atoms" % filter_n_atoms)
            datasets = filter_atoms(datasets, filter_n_atoms)

        # Construct PyTorch dataloaders from datasets
        preprocess = PreprocessQM9(load_charges=cfg.include_charges)
        collate_fn = preprocess.collate_fn
        dataloader_kwargs = {}
        if getattr(cfg, 'debug_dataloader', False):
            collate_fn = DebugCollateWrapper(collate_fn)
            if num_workers > 0:
                dataloader_kwargs['worker_init_fn'] = debug_dataloader_worker_init
        dataloaders = {split: DataLoader(dataset,
                                         batch_size=batch_size,
                                         shuffle=args.shuffle if (split == 'train') else False,
                                         num_workers=num_workers,
                                         collate_fn=collate_fn,
                                         **dataloader_kwargs)
                             for split, dataset in datasets.items()}
    elif 'geom' in cfg.dataset:
        import build_geom_dataset
        from configs.datasets_config import get_dataset_info
        from geom_data import bind_geom_data, resolve_geom_data_file
        bind_geom_data(cfg)
        data_file = resolve_geom_data_file(cfg)
        dataset_info = get_dataset_info(cfg.dataset, cfg.remove_h)

        # Match GeoLDM's one-conformer source and val/test/train permutation order.
        split_data = build_geom_dataset.load_split_data(data_file,
                                                        val_proportion=getattr(cfg, 'val_proportion', .1),
                                                        test_proportion=getattr(cfg, 'test_proportion', .1),
                                                        filter_size=cfg.filter_molecule_size)
        transform = build_geom_dataset.GeomDrugsTransform(dataset_info,
                                                          cfg.include_charges,
                                                          'cpu',
                                                          cfg.sequential)
        dataloaders = {}
        for key, data_list in zip(['train', 'val', 'test'], split_data):
            dataset = build_geom_dataset.GeomDrugsDataset(data_list,
                                                          transform=transform)
            shuffle = (key == 'train') and not cfg.sequential

            # Sequential dataloading disabled for now.
            dataloaders[key] = build_geom_dataset.GeomDrugsDataLoader(
                sequential=cfg.sequential, dataset=dataset,
                batch_size=cfg.batch_size,
                shuffle=shuffle, num_workers=cfg.num_workers)
        del split_data
        charge_scale = None
    else:
        raise ValueError(f'Unknown dataset {cfg.dataset}')

    return dataloaders, charge_scale


def filter_atoms(datasets, n_nodes):
    for key in datasets:
        dataset = datasets[key]
        idxs = dataset.data['num_atoms'] == n_nodes
        for key2 in dataset.data:
            dataset.data[key2] = dataset.data[key2][idxs]

        datasets[key].num_pts = dataset.data['one_hot'].size(0)
        datasets[key].perm = None
    return datasets
