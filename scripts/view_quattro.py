#!/usr/bin/env python
"""Launch Chroma's interactive GPU 3D viewer on the Quattro 200P OTA and/or 4-element coma corrector."""

import argparse

from telescope_sim.analysis.visualize import export_web_viewer_html, launch_chroma_viewer
from telescope_sim.geometry.train import OpticalTrain
from telescope_sim.instruments.coma_corrector import (
    ComaCorrectorConfig,
    add_coma_corrector_to_train,
)
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p


def main():
    parser = argparse.ArgumentParser(
        description="View the Quattro 200P OTA and/or 4-element coma corrector in Chroma's GPU viewer."
    )
    parser.add_argument(
        "--coma-corrector",
        action="store_true",
        help="Include the 4-element GPU coma corrector installed in the 2\" focuser",
    )
    parser.add_argument(
        "--imaging-train",
        action="store_true",
        help="Include full imaging train: 4-element CC + 17.5mm flocked M48 spacer + ZWO 7x2\" EFW + ASI2600MM + Ogma Z'Tilter",
    )
    parser.add_argument(
        "--filter",
        type=str,
        default="L",
        help="Active Antlia filter slot for --imaging-train (L, R, G, B, SII, Ha, OIII, open; default: L)",
    )
    parser.add_argument(
        "--no-hood",
        action="store_true",
        help="Disable the default-on 12\" flocked lens hood",
    )
    parser.add_argument(
        "--cc-only",
        action="store_true",
        help="View only the 4-element coma corrector assembly by itself",
    )
    parser.add_argument(
        "--no-barrel",
        action="store_true",
        help="Hide the coma corrector outer 2\" barrel (and spacers) to inspect the 4 glass elements",
    )
    parser.add_argument(
        "--focuser-travel",
        type=float,
        default=None,
        help="Focuser drawtube travel in mm (default: 15.0 bare, or nominal focus with --coma-corrector)",
    )
    parser.add_argument(
        "--insertion-offset",
        type=float,
        default=0.0,
        help="Coma corrector insertion offset into drawtube in mm (+ = deeper, default: 0.0)",
    )
    parser.add_argument(
        "--backfocus-offset",
        type=float,
        default=0.0,
        help="Coma corrector backfocus offset from 55.0 mm in mm (default: 0.0)",
    )
    parser.add_argument(
        "--no-tube",
        action="store_true",
        help="Hide the outer OTA tube for unobstructed internal view",
    )
    parser.add_argument(
        "--tube-alpha",
        type=int,
        default=0xCC,
        help="Chroma tube transparency byte 0..255 (0=opaque, 255=invisible, default: 204)",
    )
    parser.add_argument(
        "--export-html",
        type=str,
        default=None,
        help="Export a standalone Three.js interactive 3D HTML viewer to this path instead of launching Chroma's window",
    )
    parser.add_argument("--width", type=int, default=1280, help="Window width in pixels")
    parser.add_argument("--height", type=int, default=900, help="Window height in pixels")
    args = parser.parse_args()

    cc_cfg = ComaCorrectorConfig(
        insertion_offset_mm=args.insertion_offset,
        backfocus_offset_mm=args.backfocus_offset,
        include_barrel=not args.no_barrel,
        include_spacers=not args.no_barrel,
    )

    if args.cc_only:
        train = OpticalTrain()
        add_coma_corrector_to_train(train, config=cc_cfg)
        train.build(update_bvh_cache=False)
    elif args.imaging_train:
        kwargs = dict(
            include_tube=not args.no_tube,
            include_lens_hood=not args.no_hood,
            tube_alpha_hex=args.tube_alpha,
        )
        if args.focuser_travel is not None:
            kwargs["focuser_travel_mm"] = args.focuser_travel
        cfg = Quattro200PConfig.with_imaging_train(
            active_filter=args.filter,
            corrector=cc_cfg,
            **kwargs,
        )
        train = build_quattro200p(cfg, build_bvh=True)
    elif args.coma_corrector:
        kwargs = dict(
            include_tube=not args.no_tube,
            include_lens_hood=not args.no_hood,
            tube_alpha_hex=args.tube_alpha,
        )
        if args.focuser_travel is not None:
            kwargs["focuser_travel_mm"] = args.focuser_travel
        cfg = Quattro200PConfig.with_coma_corrector(cc_cfg, **kwargs)
        train = build_quattro200p(cfg, build_bvh=True)
    else:
        cfg = Quattro200PConfig(
            include_tube=not args.no_tube,
            include_lens_hood=not args.no_hood,
            focuser_travel_mm=15.0 if args.focuser_travel is None else args.focuser_travel,
            tube_alpha_hex=args.tube_alpha,
        )
        train = build_quattro200p(cfg, build_bvh=True)

    print(train.summary())
    if args.export_html:
        out = export_web_viewer_html(train, args.export_html)
        print(f"Saved interactive 3D web viewer to {out}")
    else:
        launch_chroma_viewer(train, size=(args.width, args.height))


if __name__ == "__main__":
    main()
