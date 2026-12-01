#!/usr/bin/env python3

"""Prepare a local Gaia DR4 epoch-astrometry VOTable for a fit.

The public prerelease is distributed as VOTables. For now, this script checks
and summarizes a local file rather than querying an archive endpoint.
"""
from pathlib import Path
from orbit_model import load_dr4_votable
import argparse
import numpy as np


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("votable", help = "Native Gaia DR4 epoch-astrometry VOTable")
    parser.add_argument("source_id", type = int)
    parser.add_argument("--output", help = "Optional compressed normalized .npz cache")
    args = parser.parse_args()
    data = load_dr4_votable(args.votable, args.source_id)
    print(f"Kept {len(data['time_jd'])} AGIS-used AL CCD measurements")
    print(f"Time span: {data['time_jd'].min():.6f} to {data['time_jd'].max():.6f} JD(TCB)")
    print(f"Reference point: RA={data['ra0_deg']:.9f} deg, Dec={data['dec0_deg']:.9f} deg")
    print(
        f"Published AGIS source excess noise: {data['source_excess_noise_mas']:.5g} mas (stored, not used in orbit likelihood)"
    )
    if args.output:

        out = Path(args.output)
        np.savez_compressed(out, **data)
        print(f"Wrote normalized cache: {out}")


if __name__ == "__main__":

    main()
