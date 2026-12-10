
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[2]
import os
import numpy as np
import torch
from torch.utils.data import Dataset
import argparse

geom_with_h = {
    'name': 'geom',
    'atom_encoder': {'H': 0, 'B': 1, 'C': 2, 'N': 3, 'O': 4, 'F': 5, 'Al': 6, 'Si': 7,
                     'P': 8, 'S': 9, 'Cl': 10, 'As': 11, 'Br': 12, 'I': 13, 'Hg': 14, 'Bi': 15},
    'atomic_nb': [1, 5, 6, 7, 8, 9, 13, 14, 15, 16, 17, 33, 35, 53, 80, 83],
    'atom_decoder': ['H', 'B', 'C', 'N', 'O', 'F', 'Al', 'Si', 'P', 'S', 'Cl', 'As', 'Br', 'I', 'Hg', 'Bi'],
    'max_n_nodes': 181,
    'n_nodes': {3: 1, 4: 3, 5: 9, 6: 2, 7: 8, 8: 23, 9: 23, 10: 50, 11: 109, 12: 168, 13: 280, 14: 402, 15: 583,
                16: 597,
                17: 949, 18: 1284, 19: 1862, 20: 2674, 21: 3599, 22: 6109, 23: 8693, 24: 13604, 25: 17419, 26: 25672,
                27: 31647, 28: 43809, 29: 56697, 30: 70400, 31: 82655, 32: 104100, 33: 122776, 34: 140834, 35: 164888,
                36: 185451, 37: 194541, 38: 218549, 39: 231232, 40: 243300, 41: 253349, 42: 268341, 43: 272081,
                44: 276917, 45: 276839, 46: 274747, 47: 272126, 48: 262709, 49: 250157, 50: 244781, 51: 228898,
                52: 215338, 53: 203728, 54: 191697, 55: 180518, 56: 163843, 57: 152055, 58: 136536, 59: 120393,
                60: 107292, 61: 94635, 62: 83179, 63: 68384, 64: 61517, 65: 48867, 66: 37685, 67: 32859, 68: 27367,
                69: 20981, 70: 18699, 71: 14791, 72: 11921, 73: 9933, 74: 9037, 75: 6538, 76: 6374, 77: 4036, 78: 4189,
                79: 3842, 80: 3277, 81: 2925, 82: 1843, 83: 2060, 84: 1394, 85: 1514, 86: 1357, 87: 1346, 88: 999,
                89: 300, 90: 390, 91: 510, 92: 510, 93: 240, 94: 721, 95: 360, 96: 360, 97: 390, 98: 330, 99: 540,
                100: 258, 101: 210, 102: 60, 103: 180, 104: 206, 105: 60, 106: 390, 107: 180, 108: 180, 109: 150,
                110: 120, 111: 360, 112: 120, 113: 210, 114: 60, 115: 30, 116: 210, 117: 270, 118: 450, 119: 240,
                120: 228, 121: 120, 122: 30, 123: 420, 124: 240, 125: 210, 126: 158, 127: 180, 128: 60, 129: 30,
                130: 120, 131: 30, 132: 120, 133: 60, 134: 240, 135: 169, 136: 240, 137: 30, 138: 270, 139: 180,
                140: 270, 141: 150, 142: 60, 143: 60, 144: 240, 145: 180, 146: 150, 147: 150, 148: 90, 149: 90,
                151: 30, 152: 60, 155: 90, 159: 30, 160: 60, 165: 30, 171: 30, 175: 30, 176: 60, 181: 30},
    'atom_types': {0: 143905848, 1: 290, 2: 129988623, 3: 20266722, 4: 21669359, 5: 1481844, 6: 1,
                   7: 250, 8: 36290, 9: 3999872, 10: 1224394, 11: 4, 12: 298702, 13: 5377, 14: 13, 15: 34},
    'colors_dic': ['#FFFFFF99',
                   'C2', 'C7', 'C0', 'C3', 'C1', 'C5',
                   'C6', 'C4', 'C8', 'C9', 'C10',
                   'C11', 'C12', 'C13', 'C14'],
    'radius_dic': [0.3, 0.6, 0.6, 0.6, 0.6,
                   0.6, 0.6, 0.6, 0.6, 0.6,
                   0.6, 0.6, 0.6, 0.6, 0.6,
                   0.6],
    'with_h': True}


class MolDataset(Dataset):
    """
    A :class:`MolDataset` class is responsible for interface of molecular dataset.
    """

    def __init__(self, data, label=None):
        self.data = data
        self.label = label if label is not None else np.zeros((len(data), 1))

    def __getitem__(self, idx):
        return self.data[idx], self.label[idx]

    def __len__(self):
        return len(self.data)


def map_strict(numbers, mapping):
    # 找出所有 unique 元素
    unique_vals = np.unique(numbers)
    # 检查是否都在映射表中
    invalid = [x for x in unique_vals if x not in mapping]
    if invalid:
        raise ValueError(f"未知原子编号: {invalid}，请检查 atomic_nb 或数据来源！")

    # 安全映射：因为已验证都在表中
    vectorized = np.vectorize(lambda x: mapping[x])
    return vectorized(numbers)


def load_split_data(conformation_file, val_proportion=0.1, test_proportion=0.1,
                    filter_size=None, return_indices=False):
    from pathlib import Path
    path = Path(conformation_file)
    base_path = path.parent.absolute()

    # base_path = os.path.dirname(conformation_file)
    all_data = np.load(conformation_file)  # 2d array: num_atoms x 5

    mol_id = all_data[:, 0].astype(int)
    conformers = all_data[:, 1:]
    # Get ids corresponding to new molecules
    split_indices = np.nonzero(mol_id[:-1] - mol_id[1:])[0] + 1
    data_list = np.split(conformers, split_indices)

    # Filter based on molecule size.
    if filter_size is not None:
        # Keep only molecules <= filter_size
        data_list = [molecule for molecule in data_list
                     if molecule.shape[0] <= filter_size]

        assert len(data_list) > 0, 'No molecules left after filter.'

    # # CAREFUL! Only for first time run:
    # perm = np.random.permutation(len(data_list)).astype('int32')
    # print('Warning, currently taking a random permutation for '
    #       'train/val/test partitions, this needs to be fixed for'
    #       'reproducibility.')
    # assert not os.path.exists(os.path.join(base_path, 'geom_permutation.npy'))
    # np.save(os.path.join(base_path, 'geom_permutation.npy'), perm)
    # del perm

    perm = np.load(os.path.join(base_path, 'geom_permutation.npy'))
    data_list = [data_list[i] for i in perm]

    num_mol = len(data_list)
    val_index = int(num_mol * val_proportion)
    test_index = val_index + int(num_mol * test_proportion)
    val_data = data_list[:val_index]
    test_data = data_list[val_index:test_index]
    train_data = data_list[test_index:]
    data = {'train': train_data, 'val': val_data, 'test': test_data}
    indices = {'train': perm[test_index:], 'val': perm[:val_index],
               'test': perm[val_index:test_index]}
    return (data, indices) if return_indices else data


def fetch_heavy_atom_info(atoms, coords, masks):
    atoms = [a for a, m in zip(atoms, masks) if m]
    coords = [c for c, m in zip(coords, masks) if m]
    return atoms, coords


def get_unimolv2_latent_repr(data, model_path='', model_size='84m', output_dim=1, device='cpu', atom_repr=False,
                             pair_repr=False, model=None):
    # 分类模型，output_dim=2；回归模型，output_dim=1.
    # 模型大小，'84m'，'164m'，'310m'，'570m'，'1.1B'。
    from unimol_tools.data import DataHub
    from unimol_tools.models import UniMolV2Model
    from unimol_tools.tasks import Trainer
    task = 'repr'
    batch_size = 128
    config = {
        'data_type': 'molecule',
        'remove_hs': False,
        'model_name': 'unimolv2',
        'model_size': model_size,
        'anomaly_clean': True,
        'smiles_col': 'smiles'
    }  # 这里要把data修改成 dict of atoms and coordinates，e.g. {'atoms': ['C', 'C', 'C'], 'coordinates': [[0, 0, 0], [0, 0, 1], [0, 0, 2]]}
    datahub = DataHub(data=data,
                      task=task,
                      is_train=False,
                      **config,
                      )
    dataset = MolDataset(datahub.data['unimol_input'])
    if model is None:
        model = UniMolV2Model(output_dim=output_dim, model_size=model_size).to(device)
    if model_path:
        model.load_state_dict(torch.load(model_path, map_location=device)['model_state_dict'])
    trainer = Trainer(task=task, cuda=device, batch_size=batch_size)
    data_repr = trainer.inference(model, return_repr=True, return_atomic_reprs=atom_repr, return_pair_reprs=pair_repr,
                                  dataset=dataset)

    return data_repr




def unimol_data_collate_fn(samples):
    """
    Custom collate function for batch processing non-MOF data.

    :param samples: A list of sample data.

    :return: A tuple containing a batch dictionary and labels.
    """
    from unimol_tools.utils import pad_1d_tokens, pad_2d, pad_coords

    batch = {}
    for k in samples[0].keys():
        if k == 'atom_feat':
            v = pad_coords([s[k] for s in samples], pad_idx=0, dim=8)
        elif k == 'atom_mask':
            v = pad_1d_tokens([s[k] for s in samples], pad_idx=0)
        elif k == 'edge_feat':
            v = pad_2d([s[k] for s in samples], pad_idx=0, dim=3)
        elif k == 'shortest_path':
            v = pad_2d([s[k] for s in samples], pad_idx=0)
        elif k == 'degree':
            v = pad_1d_tokens([s[k] for s in samples], pad_idx=0)
        elif k == 'pair_type':
            v = pad_2d([s[k] for s in samples], pad_idx=0, dim=2)
        elif k == 'attn_bias':
            v = pad_2d([s[k] for s in samples], pad_idx=0)
        elif k == 'src_tokens':
            v = pad_1d_tokens([s[k] for s in samples], pad_idx=0)
        elif k == 'src_coord':
            v = pad_coords([s[k] for s in samples], pad_idx=0)
        batch[k] = v
    return batch

# =========================
# 预处理：逐个分子算表征并保存到硬盘
# =========================
def preprocess_and_save_on_disk(split_data, dataset_info, device, model_size,
                                save_dir, max_mols_per_split=None,
                                batch_size=128, source_indices=None):
    """
    split_data: dict {'train': [mol_ndarray,...], 'val': [...], 'test': [...]}
    save_dir: 形如 /.../geom/processed
    每个 split 下保存独立的 000000.npz 等。
    """
    os.makedirs(save_dir, exist_ok=True)
    id2atom = dict(zip(dataset_info['atomic_nb'], dataset_info['atom_decoder']))
    from unimol_tools.models import UniMolV2Model
    repr_model = UniMolV2Model(output_dim=1, model_size=model_size).to(device)
    repr_model.eval()

    for split, mol_list in split_data.items():
        split_dir = os.path.join(save_dir, split)
        os.makedirs(split_dir, exist_ok=True)

        if max_mols_per_split is not None:
            mol_list = mol_list[:max_mols_per_split]

        # 批量提取重原子表示，再按分子保存。
        BATCH = batch_size  # 每次最多处理这么多分子送给 UniMol
        num_mol = len(mol_list)
        print(f"[{split}] total molecules: {num_mol}")

        global_idx = 0  # 用于文件命名
        start = 0
        while start < num_mol:
            end = min(start + BATCH, num_mol)
            batch_mols = mol_list[start:end]

            # 先构造 heavy-atom 输入
            heavy_atoms_batch = []
            heavy_coords_batch = []
            aux_infos = []  # 保存每个分子的结构信息：atom_types, positions, heavy_atom_mask
            for data in batch_mols:
                atom_types = data[:, 0].astype(int)  # data 列为 [atomic_number, x, y, z]
                atoms = map_strict(atom_types, id2atom)
                positions = torch.from_numpy(data[:, -3:])  # shape [n_atoms, 3]
                atom_types_tensor = torch.from_numpy(atom_types[:, None])  # shape [n_atoms, 1]
                heavy_atom_mask = (atom_types_tensor > 1).flatten()  # H 的 atomic_nb 通常是 1，对应 idx=0

                ha, hc = fetch_heavy_atom_info(
                    atoms,
                    positions.tolist(),
                    heavy_atom_mask
                )
                heavy_atoms_batch.append(ha)
                heavy_coords_batch.append(hc)

                aux_infos.append({
                    'atom_types': atom_types_tensor.numpy(),  # [n_atoms,1]
                    'positions': positions.numpy(),  # [n_atoms,3]
                    'heavy_atom_mask': heavy_atom_mask.numpy(),  # [n_atoms]
                })

            if len(heavy_atoms_batch) == 0:
                start = end
                continue

            # data_unimol = UniMolV2Feature().transform_raw(heavy_atoms_batch, heavy_coords_batch)
            # data_unimol = unimol_data_collate_fn(data_unimol)
            # net_input = {k: v.to(device) for k, v in data_unimol.items()}
            # with torch.no_grad():
            #     outputs = repr_model(
            #         **net_input,
            #         return_repr=True
            #     )


            data_infos = {
                'atoms': heavy_atoms_batch,
                'coordinates': heavy_coords_batch,
            }



            # 调 UniMol 得到批量表征
            reprs = get_unimolv2_latent_repr(
                data_infos,
                model_size=model_size,
                output_dim=1,
                device=device,
                atom_repr=True,
                pair_repr=True,
                model=repr_model,
            )

            # reprs 是一个字典，每个 key 对应一个 list，长度 == len(batch_mols)
            # 例: reprs['reprs'], reprs['atomic_reprs'], reprs['pair_reprs'], ...
            # 不同版本 UniMol key 名可能略有不同，请根据实际打印 reprs.keys() 调整。
            # 这里做一个通用版：把 numpy/tensor 化后拆 per-mol 存 npz。
            keys_to_skip = {'atomic_symbol', 'atomic_coords'}  # 排除原子符号和坐标字段

            # 将 reprs 中每个 key 的批量拆成单样本
            per_mol_repr = [dict() for _ in range(len(batch_mols))]
            for k, vals in reprs.items():
                if k in keys_to_skip:
                    continue
                # vals 是 list，每个元素是 ndarray 或 tensor
                assert len(vals) == len(batch_mols), f"reprs[{k}] batch size mismatch"
                for i, v in enumerate(vals):
                    # 转成 numpy
                    if isinstance(v, torch.Tensor):
                        v = v.detach().cpu().numpy()
                    per_mol_repr[i][k] = v

            # 展平 pair_reprs，并生成排除自配对的 pair_diag_mask。
            for i in range(len(per_mol_repr)):
                if "pair_reprs" in per_mol_repr[i]:
                    v = per_mol_repr[i]["pair_reprs"]  # shape [n_heavy, n_heavy, d]
                    # 创建对角 mask，保留 off-diagonal
                    n = v.shape[0]
                    diag_mask = ~torch.eye(n, dtype=torch.bool).flatten().numpy()  # [n*n]
                    v = v.reshape(-1, v.shape[-1])  # [n*n, d]
                    per_mol_repr[i]["pair_reprs"] = v
                    per_mol_repr[i]["pair_diag_mask"] = diag_mask

            # 现在开始逐个保存
            for i, aux in enumerate(aux_infos):
                sample_idx = (int(source_indices[split][global_idx])
                              if source_indices is not None else global_idx)
                file_path = os.path.join(split_dir, f"{sample_idx:06d}.npz")

                # 组合要保存的字段
                save_dict = {}
                save_dict.update(aux)  # atom_types, positions, heavy_atom_mask
                if source_indices is not None:
                    save_dict["source_idx"] = np.asarray(sample_idx, dtype=np.int64)
                save_dict["num_atoms"] = np.asarray(len(aux["positions"]), dtype=np.int64)
                save_dict.update(per_mol_repr[i])  # 各种 repr

                # 全部转成 numpy（以 np.savez_compressed 友好）
                for k, v in list(save_dict.items()):
                    if isinstance(v, torch.Tensor):
                        v = v.detach().cpu().numpy()
                    save_dict[k] = np.array(v)

                np.savez_compressed(file_path, **save_dict)
                global_idx += 1

            print(f"[{split}] processed {end}/{num_mol} molecules ...")
            start = end

        print(f"[{split}] done, saved {global_idx} samples to {split_dir}")


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Precompute UniMolV2 representations for GeoLDM GEOM-Drugs data."
    )
    parser.add_argument('--cuda_id', type=int, default=0,
                        help='CUDA device id used when CUDA is available')
    parser.add_argument('--model_size', default='1.1B',
                        choices=['84m', '164m', '310m', '570m', '1.1B'],
                        help='UniMolV2 model size')
    parser.add_argument('--data_file', type=str,
                        default=str(_RELEASE_ROOT / 'pkgs/GeoLDM/data/geom/geom_drugs_1.npy'),
                        help='input GEOM-Drugs numpy file')
    parser.add_argument('--save_dir', type=str,
                        default=str(_RELEASE_ROOT / 'pkgs/GeoLDM/data/geom'),
                        help='directory where split npz files are saved')
    parser.add_argument('--val_proportion', type=float, default=0.1,
                        help='validation split proportion')
    parser.add_argument('--test_proportion', type=float, default=0.1,
                        help='test split proportion')
    parser.add_argument('--batch_size', type=int, default=128,
                        help='number of molecules per UniMolV2 inference batch')
    parser.add_argument('--max_mols_per_split', type=int, default=None,
                        help='optional debug cap for each split')
    return parser


def resolve_device(cuda_id):
    if torch.cuda.is_available():
        torch.cuda.set_device(cuda_id)
        return torch.device(f"cuda:{cuda_id}")
    return torch.device("cpu")


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    device = resolve_device(args.cuda_id)
    split_data, source_indices = load_split_data(
        args.data_file,
        val_proportion=args.val_proportion,
        test_proportion=args.test_proportion,
        return_indices=True,
    )

    preprocess_and_save_on_disk(
        split_data=split_data,
        dataset_info=geom_with_h,
        device=device,
        model_size=args.model_size,
        save_dir=args.save_dir,
        max_mols_per_split=args.max_mols_per_split,
        batch_size=args.batch_size,
        source_indices=source_indices,
    )


if __name__ == '__main__':
    main()
