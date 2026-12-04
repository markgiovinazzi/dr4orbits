#!/usr/bin/env python3

"""Download valid single-lined Gaia DR4 epoch radial velocities."""

from astropy.table import Table
from astropy.time import Time
from astroquery.gaia import Gaia
from pathlib import Path
import argparse
import tempfile

import matplotlib
import numpy as np

matplotlib.use("Agg")  # write plots without requiring an interactive display
import matplotlib.pyplot as plt


GAIA_TIME_OFFSET_JD = 2455197.5
RETRIEVAL_TYPE = "EPOCH_PARAMETERS_RVS_SINGLE"


def _as_table(product):

    if isinstance(product, Table):

        return product
    if hasattr(product, "to_table"):

        return product.to_table(use_names_over_ids = True)
    if isinstance(product, (str, Path)):

        return Table.read(product)
    raise TypeError(f"Unsupported Gaia product type: {type(product)!r}")


def _find_epoch_rv_table(products):

    required_columns = {
        "obs_time_rv",
        "radial_velocity",
        "radial_velocity_error",
        "rv_validity_flag",
    }
    for product_group in products.values():

        if not isinstance(product_group, (list, tuple)):

            product_group = [product_group]
        for product in product_group:

            table = _as_table(product)
            if required_columns.issubset(table.colnames):

                return table
    columns = sorted({column for group in products.values()
                      for product in (group if isinstance(group, (list, tuple)) else [group])
                      for column in _as_table(product).colnames})
    raise ValueError(
        "The Gaia download did not contain a single-lined epoch-RV table. "
        f"Available columns: {', '.join(columns) if columns else 'none'}")


def _filled_array(column, fill_value, dtype = None):

    values = np.ma.filled(np.ma.asarray(column), fill_value)
    return np.asarray(values, dtype = dtype)


def _write_rv_file(path, source_id, bjd_tcb, rv_mps, rv_error_mps):

    header = "\n".join((
        "Gaia DR4 single-lined epoch radial velocities",
        f"source_id = {source_id}",
        "Only finite rows with rv_validity_flag = true are included.",
        "Times are BJD(TCB): obs_time_rv + 2455197.5.",
        "Columns: BJD_TCB  RV_m_per_s  RV_uncertainty_m_per_s  instrument_ID",
        "instrument_ID 0 = Gaia",
    ))
    data = np.column_stack((bjd_tcb, rv_mps, rv_error_mps,
                            np.zeros(len(bjd_tcb), dtype = int)))
    np.savetxt(path, data, fmt = ("%.10f", "%.6f", "%.6f", "%d"),
               header = header)


def _write_timeseries_plot(path, source_id, bjd_tcb, rv_mps, rv_error_mps):

    decimal_year = Time(bjd_tcb, format = "jd", scale = "tcb").decimalyear
    figure, axis = plt.subplots(figsize = (8, 4.5), constrained_layout = True)
    axis.errorbar(decimal_year, rv_mps, yerr = rv_error_mps, fmt = "o",
                  color = "tab:blue", ecolor = "tab:blue", markersize = 4,
                  elinewidth = 1, capsize = 2)
    axis.set_xlabel("decimal year")
    axis.set_ylabel("radial velocity [m/s]")
    axis.set_title(f"Gaia DR4 epoch RVs: {source_id}")
    axis.grid(alpha = 0.3)
    figure.savefig(path, dpi = 180)
    plt.close(figure)


def _download_one(source_id, rv_path, plot_path):

    with tempfile.TemporaryDirectory(prefix = "gaia_rvs_") as temporary_directory:

        download_directory = Path(temporary_directory) / "download"
        archive_path = download_directory / "epoch_rvs.zip"
        products = Gaia.load_data(
            ids = [source_id],
            data_release = "Gaia DR4",
            data_structure = "DATAMODEL_STANDARD",
            retrieval_type = RETRIEVAL_TYPE,
            linking_parameter = "SOURCE_ID",
            format = "votable",
            output_file = archive_path,
            overwrite_output_file = True,
            avoid_datatype_check = True,
        )
        table = _find_epoch_rv_table(products)

        time_offset = _filled_array(table["obs_time_rv"], np.nan, dtype = float)
        radial_velocity = _filled_array(table["radial_velocity"], np.nan, dtype = float)
        radial_velocity_error = _filled_array(
            table["radial_velocity_error"], np.nan, dtype = float)
        validity = _filled_array(table["rv_validity_flag"], False, dtype = bool)
        keep = validity & np.isfinite(time_offset) & np.isfinite(radial_velocity) \
            & np.isfinite(radial_velocity_error) & (radial_velocity_error > 0.0)

        if not np.any(keep):

            raise ValueError(
                f"Gaia returned {len(table)} epoch rows for source_id {source_id}, "
                "but none have a valid finite radial velocity.")

        bjd_tcb = time_offset[keep] + GAIA_TIME_OFFSET_JD
        rv_mps = 1000.0 * radial_velocity[keep]
        rv_error_mps = 1000.0 * radial_velocity_error[keep]
        order = np.argsort(bjd_tcb)
        bjd_tcb = bjd_tcb[order]
        rv_mps = rv_mps[order]
        rv_error_mps = rv_error_mps[order]
        if rv_path is not None:

            _write_rv_file(rv_path, source_id, bjd_tcb, rv_mps, rv_error_mps)
        if plot_path is not None:

            _write_timeseries_plot(plot_path, source_id, bjd_tcb, rv_mps, rv_error_mps)

        n_astrometric_corrections = 0
        if "radial_velocity_status" in table.colnames:

            status = _filled_array(table["radial_velocity_status"], 0, dtype = np.int64)
            n_astrometric_corrections = np.count_nonzero(
                keep & ((status & (1 << 54)) != 0))

    return {
        "n_total": len(table),
        "n_retained": np.count_nonzero(keep),
        "time_start": bjd_tcb[0],
        "time_end": bjd_tcb[-1],
        "n_astrometric_corrections": n_astrometric_corrections,
    }


def main():

    parser = argparse.ArgumentParser(
        description = "Download Gaia DR4 epoch-RV series in the fitter's four-column RV format.")
    parser.add_argument("source_ids", type = int, nargs = "+", help = "One or more Gaia DR4 source IDs")
    parser.add_argument(
        "--output", type = Path, default = None,
        help = "RV output path for one source; default is data/gaia_rvs_<source_id>.txt")
    parser.add_argument("--overwrite", action = "store_true",
                        help = "Replace existing output files")
    parser.add_argument("--no-plot", action = "store_true",
                        help = "Write the RV file without its time-series plot")
    parser.add_argument("--no-rv-file", action = "store_true",
                        help = "Write plots only, without RV text files")
    args = parser.parse_args()

    if args.output is not None and len(args.source_ids) != 1:

        parser.error("--output can only be used with one source ID")
    if args.output is not None and args.no_rv_file:

        parser.error("--output cannot be used with --no-rv-file")
    if args.no_plot and args.no_rv_file:

        parser.error("--no-plot and --no-rv-file would produce no output")

    failures = []
    for source_id in args.source_ids:

        rv_path = None
        if not args.no_rv_file:

            rv_path = (args.output or Path("data") / f"gaia_rvs_{source_id}.txt").resolve()
        plot_path = None
        if not args.no_plot:

            base_path = rv_path or (Path("data") / f"gaia_rvs_{source_id}.txt").resolve()
            plot_path = base_path.with_name(f"{base_path.stem}_timeseries.png")
        output_paths = [path for path in (rv_path, plot_path) if path is not None]
        existing_paths = [path for path in output_paths if path.exists()]
        if existing_paths and not args.overwrite:

            failures.append(
                f"{source_id}: output already exists ({', '.join(str(path) for path in existing_paths)})")
            continue
        for path in output_paths:

            path.parent.mkdir(parents = True, exist_ok = True)
        try:

            result = _download_one(source_id, rv_path, plot_path)
        except Exception as error:

            failures.append(f"{source_id}: {error}")
            continue
        if rv_path is not None:

            print(f"Wrote {rv_path}")
        if plot_path is not None:

            print(f"Wrote {plot_path}")
        print(f"{source_id}: {result['n_total']} epoch-RV rows, {result['n_retained']} retained")
        print(f"Time span: {result['time_start']:.6f} to {result['time_end']:.6f} BJD(TCB)")
        if rv_path is not None:

            print("Instrument ID: 0 (Gaia)")
        if result["n_astrometric_corrections"]:

            print(
                "Warning: "
                f"{result['n_astrometric_corrections']} retained row(s) have Gaia's astrometric-motion "
                "correction flag. Inspect these before using them in an independent orbit fit.")

    if failures:

        raise RuntimeError("Some Gaia downloads were not written:\n" + "\n".join(failures))


if __name__ == "__main__":

    main()
