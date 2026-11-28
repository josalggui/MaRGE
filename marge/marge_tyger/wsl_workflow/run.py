"""Command-line entry point for the isolated WSL workflow."""

from __future__ import annotations

import argparse

from .config import SNRAWARE_SIGMA_FACTOR, WslSettings
from .denoising import denoisingTyger
from .models import MODELS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Denoise one RARE MAT acquisition through Tyger in WSL."
    )
    parser.add_argument("input", help="Path to the input .mat acquisition")
    parser.add_argument("--model", choices=MODELS, default="large")
    parser.add_argument("--output-field", default="image3D_den")
    parser.add_argument("--output-k-field", default="kSpace3D_den")
    parser.add_argument("--noise-scale", type=float, default=SNRAWARE_SIGMA_FACTOR)
    parser.add_argument("--exclude-noise", type=int, action="append", default=[])
    parser.add_argument("--no-q-correction", action="store_true")
    parser.add_argument("--distro", default=None, help="WSL distribution name")
    parser.add_argument("--tyger", default=None, help="Tyger executable inside WSL")
    parser.add_argument("--yml", default=None, help="WSL path to a custom Tyger YAML")
    return parser


def main() -> None:
    args = _parser().parse_args()
    defaults = WslSettings.from_environment()
    settings = WslSettings(
        distribution=defaults.distribution if args.distro is None else args.distro,
        tyger_executable=(
            defaults.tyger_executable if args.tyger is None else args.tyger
        ),
        denoising_yml=defaults.denoising_yml if args.yml is None else args.yml,
    )
    denoisingTyger(
        args.input,
        args.output_field,
        args.output_k_field,
        noise_scale=args.noise_scale,
        exclude_noise=tuple(args.exclude_noise),
        model=args.model,
        q_correction=not args.no_q_correction,
        settings=settings,
    )


if __name__ == "__main__":
    main()
