#!/usr/bin/env python3

"""Check a native Gaia DR4 epoch-astrometry VOTable before an orbit fit."""
from orbit_model import gaia_epoch_preflight, load_dr4_votable
import argparse


def main():

    parser = argparse.ArgumentParser(
        description = "Validate a native DR4 VOTable and solve its linear AL astrometry.")
    parser.add_argument("votable", help = "Native Gaia DR4 epoch-astrometry VOTable")
    parser.add_argument("source_id", type = int, help = "DR4 source_id within the VOTable")
    parser.add_argument("--reference-epoch-jd", type = float, default = 2457936.875,
                        help = "Fit reference epoch in JD(TCB); default is Gaia DR4 J2017.5")
    parser.add_argument("--fit-colour-offset", action = "store_true",
                        help = "Also solve an unconstrained pseudo-colour offset diagnostic")
    args = parser.parse_args()

    astrometry = load_dr4_votable(args.votable, args.source_id, agis_only = True)
    result = gaia_epoch_preflight(astrometry, args.reference_epoch_jd,
                                  fit_colour_offset = args.fit_colour_offset)

    print("Native DR4 epoch-astrometry preflight")
    print(f"source_id: {result['source_id']}")
    for name, value in result["summary"].items():

        print(f"{name}: {value}")
    print(f"reference_epoch_jd: {result['reference_epoch_jd']:.6f}")
    print(f"n_ccd in linear fit: {result['n_ccd']}")
    print(f"rank: {result['rank']}")
    print(f"chi2 / dof: {result['chi2']:.3f} / {result['dof']}")
    print(f"reduced chi2: {result['reduced_chi2']:.5f}")
    print(f"F2: {result['f2']:.5f}")
    print(f"AL residual RMS [mas]: {result['rms_residual_mas']:.6f}")
    print("\nLinear single-star solution")
    for name, value, error in zip(result["parameter_names"], result["parameters"],
                                  result["parameter_errors"]):
        print(f"{name}: {value:.9g} +/- {error:.4g}")
    if args.fit_colour_offset:

        print("\nThe pseudo-colour coefficient is unconstrained here; compare it "
              "qualitatively with Gaia's constrained six-parameter solution.")


if __name__ == "__main__":

    main()
