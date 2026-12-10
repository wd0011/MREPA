"""Validate QM9 analysis models against their saved training configuration."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

from results_analysis.representation_analysis.runners import validate_training_conditioning as core


NEW_VARIANTS = {
    'all_layer_node_only': (('node',), 'learned'),
    'all_layer_edge_only': (('edge',), 'learned'),
    'all_layer_graph_only': (('cls',), 'learned'),
    'all_layer_node_edge_cls_uniform': (('cls', 'edge', 'node'), 'uniform'),
}


def validate_new_variant(payload, variant):
    targets, weighting = NEW_VARIANTS[variant]
    if 'cls' in targets:
        # EDM stores the teacher dimension under repa_cls_z_dim; GeoLDM uses cls_z_dim.
        graph_dim_field = ('repa_cls_z_dim' if core._payload_has_field(payload, 'repa_cls_z_dim')
                           else 'cls_z_dim')
        if int(core._payload_field(payload, graph_dim_field)) <= 0:
            raise ValueError(f'{variant} requires {graph_dim_field} > 0 for graph alignment')
    actual_model = str(core._payload_field(payload, 'model')).strip()
    actual_layer = int(core._payload_field(payload, 'alignment_layer'))
    actual_targets = core.canonical_align_types(core._payload_field(payload, 'repa_align_types'))
    if core._payload_has_field(payload, 'repa_layer_weighting'):
        actual_weighting = core._payload_field(payload, 'repa_layer_weighting')
    elif weighting == 'learned':
        actual_weighting = 'learned'  # Same legacy default as the model factories.
    else:
        raise ValueError('uniform variant requires explicit repa_layer_weighting=uniform')
    if (actual_model, actual_layer, actual_targets, actual_weighting) != (
        'egnn_repa_dynamics', -1, targets, weighting
    ):
        raise ValueError(
            f'training variant mismatch for {variant}: expected egnn_repa_dynamics, '
            f'alignment_layer=-1, repa_align_types={targets}, repa_layer_weighting={weighting}; '
            f'got {actual_model}, {actual_layer}, {actual_targets}, {actual_weighting}'
        )


def main(argv=None):
    parser = core.build_parser()
    for action in parser._actions:
        if action.dest == 'expected_variant':
            action.choices = sorted(set(core.VARIANT_CONTRACTS) | set(NEW_VARIANTS))
    args = parser.parse_args(argv)
    is_new = args.expected_variant in NEW_VARIANTS
    try:
        validated = core.validate_paths(
            args.args_pickle, args.expected_conditioning,
            expected_dataset_cohort=args.expected_dataset_cohort,
            expected_variant=None if is_new else args.expected_variant,
            legacy_none_align_types_as_full=args.legacy_none_align_types_as_full,
            legacy_missing_align_types_as_node_edge=args.legacy_missing_align_types_as_node_edge,
        )
        if is_new or args.expected_variant == 'all_layer_node_edge_cls':
            for path in validated:
                with Path(path).open('rb') as handle:
                    payload = pickle.load(handle)
                if is_new:
                    validate_new_variant(payload, args.expected_variant)
                elif (core._payload_has_field(payload, 'repa_layer_weighting')
                      and core._payload_field(payload, 'repa_layer_weighting') != 'learned'):
                    raise ValueError('full variant requires repa_layer_weighting=learned; '
                                     'use all_layer_node_edge_cls_uniform for uniform weights')
    except (OSError, EOFError, pickle.PickleError, TypeError, ValueError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1
    print(f'Validated training conditioning {core.canonical_conditioning(args.expected_conditioning)} '
          f'and variant {args.expected_variant} for {len(validated)} args.pickle file(s).')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
