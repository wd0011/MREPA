"""GeoLDM representation extraction entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from results_analysis.representation_analysis.extractors.edm_geoldm_common import (
    add_common_extraction_args,
    extract_edm_style,
    preflight_edm_style,
)
from results_analysis.representation_analysis.extractors.common import write_smoke_extraction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-output", type=Path, default=None)
    add_common_extraction_args(parser)
    args = parser.parse_args(argv)
    if args.smoke_output is not None:
        write_smoke_extraction("geoldm", "heavy_offdiag_ordered", args.smoke_output, split=args.split)
        print(f"Wrote GeoLDM smoke extraction to {args.smoke_output}")
        return 0
    if args.package_root is None:
        args.package_root = Path("pkgs/GeoLDM")
    runner = preflight_edm_style if args.checkpoint is None else extract_edm_style
    runner(
        backbone="geoldm",
        cli_args=args,
        model_builder="geoldm",
        edge_scope="heavy_offdiag_ordered",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
