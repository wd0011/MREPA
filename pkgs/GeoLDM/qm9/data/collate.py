import torch


def batch_stack(props):
    """
    Stack a list of torch.tensors so they are padded to the size of the
    largest tensor along each axis.

    Parameters
    ----------
    props : list of Pytorch Tensors
        Pytorch tensors to stack

    Returns
    -------
    props : Pytorch tensor
        Stacked pytorch tensor.

    Notes
    -----
    TODO : Review whether the behavior when elements are not tensors is safe.
    """
    if not torch.is_tensor(props[0]):
        return torch.tensor(props)
    elif props[0].dim() == 0:
        return torch.stack(props)
    else:
        return torch.nn.utils.rnn.pad_sequence(props, batch_first=True, padding_value=0)


def drop_zeros(props, to_keep):
    """
    Function to drop zeros from batches when the entire dataset is padded to the largest molecule size.

    Parameters
    ----------
    props : Pytorch tensor
        Full Dataset


    Returns
    -------
    props : Pytorch tensor
        The dataset with  only the retained information.

    Notes
    -----
    TODO : Review whether the behavior when elements are not tensors is safe.
    """
    if not torch.is_tensor(props[0]):
        return props
    elif props[0].dim() == 0:
        return props
    elif props.shape[1] == to_keep.shape[0]:
        return props[:, to_keep, ...]
    else:
        return props


class PreprocessQM9:
    def __init__(self, load_charges=True):
        self.load_charges = load_charges
        # self.with_pretrain_repr = with_pretrain_repr

    def add_trick(self, trick):
        self.tricks.append(trick)

    def collate_fn(self, batch):
        """
        Collation function that collates datapoints into the batch format for cormorant

        Parameters
        ----------
        batch : list of datapoints
            The data to be collated.

        Returns
        -------
        batch : dict of Pytorch tensors
            The collated data.
        """
        batch = {prop: batch_stack([mol[prop] for mol in batch]) for prop in batch[0].keys()}

        to_keep = (batch['charges'].sum(0) > 0)

        batch = {key: drop_zeros(prop, to_keep) for key, prop in batch.items()}
        
        # Auto-detect if batch contains precomputed representations
        has_precomputed_reprs = all(key in batch for key in ['atomic_reprs', 'pair_reprs', 'cls_repr'])

        if has_precomputed_reprs:
            # Process precomputed representations
            heavy_atom_num = torch.sum(batch['heavy_atom_mask'], dim=1)
            atom_mask_on_heavy_atom = torch.arange(batch['atomic_reprs'].shape[1]).unsqueeze(0) < heavy_atom_num.unsqueeze(1)
            batch['atomic_reprs'] = batch['atomic_reprs'][atom_mask_on_heavy_atom]

            # Edge representations
            batch['edge_reprs'] = batch['pair_reprs'][batch['pair_diag_mask']]
            
            # Pair representations
            heavy_atom_edge_num = heavy_atom_num * heavy_atom_num
            pair_mask_on_heavy_atom = torch.arange(batch['pair_reprs'].shape[1]).unsqueeze(0) < heavy_atom_edge_num.unsqueeze(1)
            batch['pair_reprs'] = batch['pair_reprs'][pair_mask_on_heavy_atom]

            # Pair mask
            heavy_atom_pair_mask = batch['heavy_atom_mask'].unsqueeze(1) * batch['heavy_atom_mask'].unsqueeze(2)
            batch['heavy_atom_pair_mask'] = heavy_atom_pair_mask.view(-1, 1)
            
            # Edge mask
            heavy_atom_edge_diag_mask = ~torch.eye(heavy_atom_pair_mask.size(1), dtype=torch.bool).unsqueeze(0)
            heavy_atom_edge_mask = heavy_atom_pair_mask * heavy_atom_edge_diag_mask
            batch['heavy_atom_edge_mask'] = heavy_atom_edge_mask

        atom_mask = batch['charges'] > 0
        batch['atom_mask'] = atom_mask

        # Obtain edges (use bool to save memory: 1 byte vs 4 bytes per element)
        batch_size, n_nodes = atom_mask.size()
        edge_mask = atom_mask.unsqueeze(1) & atom_mask.unsqueeze(2)

        # Mask diagonal
        diag_mask = ~torch.eye(n_nodes, dtype=torch.bool).unsqueeze(0)
        edge_mask = edge_mask & diag_mask

        batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

        if self.load_charges:
            batch['charges'] = batch['charges'].unsqueeze(2)
        else:
            batch['charges'] = torch.zeros(0)

        return batch
