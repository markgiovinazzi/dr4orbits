#!/usr/bin/env python3

"""Download and cache native Gaia DR4 epoch astrometry for one source."""
from orbit_model import download_epoch_astrometry, load_dr4_votable
import argparse


def main():

    parser = argparse.ArgumentParser(
        description = "Download one native Gaia DR4 epoch-astrometry VOTable into epoch_astrometry/.")
    parser.add_argument("source_id", type = int, help = "Gaia DR4 source ID")
    args = parser.parse_args()
    path = download_epoch_astrometry(args.source_id)
    data = load_dr4_votable(path, args.source_id)
    print(f"Epoch-astrometry file: {path}")
    print(f"Kept {len(data['time_jd'])} AGIS-used AL CCD measurements")
    print(f"Time span: {data['time_jd'].min():.6f} to {data['time_jd'].max():.6f} JD(TCB)")
    print(f"Reference point: RA={data['ra0_deg']:.9f} deg, Dec={data['dec0_deg']:.9f} deg")
    print(
        f"Published AGIS source excess noise: {data['source_excess_noise_mas']:.5g} mas (stored, not used in orbit likelihood)"
    )


if __name__ == "__main__":

    main()
