"""Command-line entry point for the isolated TEP workflow."""

from __future__ import annotations

import argparse

from .denoising import denoisingTyger
from .double_denoising import denoisingTyger_double
from .config import DEFAULT_NOISE_SCALE
from .models import MODELS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Denoise a RARE MAT acquisition through Tyger TEP."
    )
    parser.add_argument("input", help="Path to the input .mat acquisition")
    parser.add_argument("--echo", choices=("single", "odd", "even", "all"), default="single")
    parser.add_argument("--model", choices=MODELS, default="329m")
    parser.add_argument("--output-field", default="image3D_den")
    parser.add_argument("--output-k-field", default="kSpace3D_den")
    parser.add_argument("--noise-scale", type=float, default=DEFAULT_NOISE_SCALE)
    parser.add_argument("--exclude-noise", type=int, action="append", default=[])
    parser.add_argument("--rerun-tyger", action="store_true")
    parser.add_argument("--no-q-correction", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    common = {
        "exclude_noise": tuple(args.exclude_noise),
        "rerun_tyger": args.rerun_tyger,
        "model": args.model,
        "q_correction": not args.no_q_correction,
        "noise_scale": args.noise_scale,
    }
    if args.echo == "single":
        denoisingTyger(
            args.input,
            args.output_field,
            args.output_k_field,
            **common,
        )
    else:
        denoisingTyger_double(
            args.input,
            args.output_field,
            args.output_k_field,
            args.echo,
            **common,
        )


if __name__ == "__main__":
    main()
