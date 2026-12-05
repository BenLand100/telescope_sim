#!/usr/bin/env python
"""Launch Chroma's interactive GPU 3D viewer on the Sky-Watcher Quattro 200P OTA."""

import argparse

from telescope_sim.analysis.visualize import launch_chroma_viewer
from telescope_sim.instruments.quattro200p import Quattro200PConfig, build_quattro200p


def main():
    parser = argparse.ArgumentParser(description="View the Quattro 200P OTA in Chroma's GPU viewer.")
    parser.add_argument("--focuser-travel", type=float, default=15.0, help="Focuser drawtube travel in mm (default: 15.0)")
    parser.add_argument("--no-tube", action="store_true", help="Hide the outer OTA tube for unobstructed internal view")
    parser.add_argument("--tube-alpha", type=int, default=0xCC, help="Chroma tube transparency byte 0..255 (0=opaque, 255=invisible, default: 204)")
    parser.add_argument("--width", type=int, default=1280, help="Window width in pixels")
    parser.add_argument("--height", type=int, default=900, help="Window height in pixels")
    args = parser.parse_args()

    cfg = Quattro200PConfig(
        include_tube=not args.no_tube,
        focuser_travel_mm=args.focuser_travel,
        tube_alpha_hex=args.tube_alpha,
    )
    train = build_quattro200p(cfg, build_bvh=True)
    print(train.summary())
    launch_chroma_viewer(train, size=(args.width, args.height))


if __name__ == "__main__":
    main()
