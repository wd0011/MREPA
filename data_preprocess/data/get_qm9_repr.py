
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
import argparse
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch


@dataclass
class GeoLDMConfig:
    qm9_dir: str = str(_RELEASE_ROOT / 'pkgs/GeoLDM/qm9/temp/qm9_repa')
    qm9_data: str = str(_RELEASE_ROOT / 'pkgs/GeoLDM/qm9/temp/qm9_repa/dsgdb9nsd.xyz.tar.bz2')
    cleanup: bool = True
    calculate_thermo: bool = True


@dataclass
class PreprocessConfig:
    cuda_id: int = 0
    model_size: str = "1.1B"
    model_path: str = ""
    encoder_weights_sha256: str = ""
    max_mols_per_split: Optional[int] = None
    geoldm: GeoLDMConfig = field(default_factory=GeoLDMConfig)


def sha256_argument(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise argparse.ArgumentTypeError("must be a lowercase 64-character SHA256")
    return value


def create_arg_parser():
    parser = argparse.ArgumentParser(
        description="Precompute UniMolV2 representations for GeoLDM QM9."
    )
    parser.add_argument("--cuda-id", type=int, default=0,
                        help="CUDA device id used when CUDA is available")
    parser.add_argument("--model-size", default="1.1B",
                        help="UniMolV2 model size, e.g. 84m, 164m, 310m, 570m, 1.1B")
    parser.add_argument("--max-mols-per-split", type=int, default=None,
                        help="optional positive cap per original split for small-scale validation")
    parser.add_argument("--model-path", default="",
                        help="optional UniMolV2 checkpoint; defaults to unimol_tools weights")
    parser.add_argument("--encoder-weights-sha256", default=None, type=sha256_argument,
                        help="optional SHA256 validation for --model-path")
    parser.add_argument("--qm9-dir", default=GeoLDMConfig.qm9_dir,
                        help="GeoLDM QM9 working directory containing uncharacterized.txt")
    parser.add_argument("--qm9-data", default=GeoLDMConfig.qm9_data,
                        help="GeoLDM QM9 xyz tarball or directory")
    parser.add_argument("--cleanup", action="store_true", dest="cleanup",
                        help="remove downloaded helper files after GeoLDM preprocessing")
    parser.add_argument("--no-cleanup", action="store_false", dest="cleanup",
                        help="keep downloaded helper files after GeoLDM preprocessing")
    parser.set_defaults(cleanup=GeoLDMConfig.cleanup)
    parser.add_argument("--thermo", action="store_true", dest="calculate_thermo",
                        help="add thermochemical targets for GeoLDM")
    parser.add_argument("--no-thermo", action="store_false", dest="calculate_thermo",
                        help="skip thermochemical targets for GeoLDM")
    parser.set_defaults(calculate_thermo=GeoLDMConfig.calculate_thermo)
    return parser


def build_config(argv: Optional[Sequence[str]] = None):
    parser = create_arg_parser()
    args = parser.parse_args(argv)
    if args.max_mols_per_split is not None and args.max_mols_per_split <= 0:
        parser.error("--max-mols-per-split must be positive")
    geoldm = GeoLDMConfig(
        qm9_dir=args.qm9_dir,
        qm9_data=args.qm9_data,
        cleanup=args.cleanup,
        calculate_thermo=args.calculate_thermo,
    )
    return PreprocessConfig(
        cuda_id=args.cuda_id,
        model_size=args.model_size,
        model_path=args.model_path,
        encoder_weights_sha256=args.encoder_weights_sha256 or "",
        max_mols_per_split=args.max_mols_per_split,
        geoldm=geoldm,
    )


def resolve_device(cuda_id):
    if torch.cuda.is_available():
        torch.cuda.set_device(cuda_id)
        return torch.device(f"cuda:{cuda_id}")
    return torch.device("cpu")


def validate_encoder_checkpoint(config: PreprocessConfig) -> Optional[Path]:
    from results_analysis.representation_analysis.shared.protocol import sha256_file

    if not config.model_path:
        if config.encoder_weights_sha256:
            raise ValueError("--encoder-weights-sha256 requires --model-path")
        return None

    model_path = Path(config.model_path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"UniMolV2 checkpoint does not exist: {model_path}")
    if config.encoder_weights_sha256:
        actual_weights_sha256 = sha256_file(model_path)
    else:
        actual_weights_sha256 = None
    if (
        actual_weights_sha256 is not None
        and actual_weights_sha256 != config.encoder_weights_sha256
    ):
        raise ValueError(
            "UniMolV2 checkpoint SHA256 mismatch: "
            f"expected {config.encoder_weights_sha256}, got {actual_weights_sha256}"
        )
    return model_path


def run_geoldm(config):
    model_path = validate_encoder_checkpoint(config)
    from .qm9_geoldm import (
        add_thermo_targets,
        gen_splits_gdb9,
        get_thermo_dict,
        process_xyz_files,
        process_xyz_gdb9,
    )

    device = resolve_device(config.cuda_id)
    splits = gen_splits_gdb9(config.geoldm.qm9_dir, config.geoldm.cleanup)

    gdb9_data = {}
    for split, split_idx in splits.items():
        if config.max_mols_per_split is not None:
            split_idx = split_idx[:config.max_mols_per_split]
        print(f"Processing GeoLDM split: {split}")
        gdb9_data[split] = process_xyz_files(
            config.geoldm.qm9_data,
            process_xyz_gdb9,
            file_idx_list=split_idx,
            stack=True,
            repr_model_size=config.model_size,
            repr_model_path=str(model_path) if model_path is not None else "",
            device=device,
        )

    if config.geoldm.calculate_thermo:
        therm_energy = get_thermo_dict(config.geoldm.qm9_dir, config.geoldm.cleanup)
        for split_idx, split_data in gdb9_data.items():
            gdb9_data[split_idx] = add_thermo_targets(split_data, therm_energy)

    print("Saving processed data:")
    for split, data in gdb9_data.items():
        savedir = os.path.join(config.geoldm.qm9_dir, split + ".npz")
        np.savez_compressed(savedir, **data)
        print(f"Saved {savedir}")
    print("Done")
    return gdb9_data


def main(argv: Optional[Sequence[str]] = None):
    config = build_config(argv)
    return run_geoldm(config)

if __name__ == '__main__':
    main()
