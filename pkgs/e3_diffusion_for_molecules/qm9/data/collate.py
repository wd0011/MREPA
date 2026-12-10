import torch


REPA_NON_ATOM_ALIGNED_KEYS = {
    'atomic_reprs',
    'pair_reprs',
    'pair_diag_mask',
    'cls_repr',
    'edge_reprs',
}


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
    else:
        return props[:, to_keep, ...]


class PreprocessQM9:
    def __init__(self, load_charges=True):
        self.load_charges = load_charges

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

        batch = {
            key: prop if key in REPA_NON_ATOM_ALIGNED_KEYS else drop_zeros(prop, to_keep)
            for key, prop in batch.items()
        }

        has_precomputed_reprs = all(
            key in batch for key in ['atomic_reprs', 'pair_reprs', 'cls_repr']
        )
        if has_precomputed_reprs:
            heavy_atom_num = torch.sum(batch['heavy_atom_mask'], dim=1)
            atom_idx = torch.arange(batch['atomic_reprs'].shape[1]).unsqueeze(0)
            atom_mask_on_heavy_atom = atom_idx < heavy_atom_num.unsqueeze(1)
            batch['atomic_reprs'] = batch['atomic_reprs'][atom_mask_on_heavy_atom]

            batch['edge_reprs'] = batch['pair_reprs'][batch['pair_diag_mask']]

            heavy_atom_pair_mask = (
                batch['heavy_atom_mask'].unsqueeze(1)
                * batch['heavy_atom_mask'].unsqueeze(2)
            )
            heavy_atom_edge_diag_mask = ~torch.eye(
                heavy_atom_pair_mask.size(1), dtype=torch.bool
            ).unsqueeze(0)
            batch['heavy_atom_edge_mask'] = (
                heavy_atom_pair_mask * heavy_atom_edge_diag_mask
            )
            batch['repa_node_mask'] = batch['heavy_atom_mask'].bool()
            batch['repa_edge_mask'] = batch['heavy_atom_edge_mask'].bool()

        atom_mask = batch['charges'] > 0
        batch['atom_mask'] = atom_mask

        #Obtain edges
        batch_size, n_nodes = atom_mask.size()
        edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)

        #mask diagonal
        diag_mask = ~torch.eye(edge_mask.size(1), dtype=torch.bool).unsqueeze(0)
        edge_mask *= diag_mask

        #edge_mask = atom_mask.unsqueeze(1) * atom_mask.unsqueeze(2)
        batch['edge_mask'] = edge_mask.view(batch_size * n_nodes * n_nodes, 1)

        if self.load_charges:
            batch['charges'] = batch['charges'].unsqueeze(2)
        else:
            batch['charges'] = torch.zeros(0)
        return batch
