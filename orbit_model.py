"""Orbit-model functions for Gaia AL astrometry and RV fits."""
from __future__ import annotations
from inspect import signature
from os import chdir, getcwd
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from astropy import units as u
from astropy.coordinates import get_body_barycentric
from astropy.io.votable import parse as parse_votable
from astropy.table import Table
from astropy.time import Time
import configparser
import difflib
import re
import numpy as np

DAYS_PER_YEAR = 365.25  # Julian year, exact by definition
AU_PER_DAY_MPS = 1.495978707e11 / 86400.0
EPOCH_ASTROMETRY_DIRECTORY = Path(__file__).resolve().parent / "epoch_astrometry"


# Keep the allowed configuration names in one place so typos fail early.
CONFIG_OPTIONS = {
    "system": {"n_companions", "reference_epoch_jd"},
    "gaia": {"source_id", "astrometric_target", "photocenter_model",
             "astrometric_companion_index", "secondary_flux_fraction",
             "free_scale_min", "free_scale_max", "epoch_uncertainty_scale"},
    "files": {"rv_file", "relative_astrometry_file", "absolute_astrometry_file"},
    "absolute_astrometry": {"format", "frame", "astrometric_target",
                             "photocenter_model", "secondary_flux_fraction",
                             "astrometric_companion_index", "free_scale_min",
                             "free_scale_max", "reference_ra_deg", "reference_dec_deg"},
    "priors": {"primary_mass_prior", "primary_mass_m1", "primary_mass_m2",
               "parallax_prior", "catalog_parallax_mas", "catalog_parallax_error_mas",
               "parallax_nsigma", "parallax_m1", "parallax_m2",
               "astrometric_jitter_min_mas", "astrometric_jitter_max_mas"},
    "initialization": {"m1", "m2", "period_years", "incl_deg", "sqrt_e_sin_omega",
                       "sqrt_e_cos_omega", "longitude_of_node_deg",
                       "t_peri_offset_years", "parallax_mas", "dra_ref_mas",
                       "ddec_ref_mas", "pmra_masyr", "pmdec_masyr",
                       "gaia_astrometric_jitter_mas", "absolute_astrometric_jitter_mas",
                       "gaia_photocenter_scale", "absolute_photocenter_scale",
                       "rv_jitter_mps"},
    "mcmc": {"mcmc_nwalkers", "mcmc_nsteps", "mcmc_burnin", "mcmc_thin",
             "mcmc_processes"},
}
REQUIRED_CONFIG_SECTIONS = frozenset(CONFIG_OPTIONS)


# Required columns for the Gaia DR4 epoch-astrometry input.
DR4_EPOCH_REQUIRED_COLUMNS = (
    "transit_id", "agis_source_excess_noise",
    "obs_time_tcb", "obs_time_bary_corr", "scan_pos_angle",
    "parallax_factor_al", "parallax_factor_ac", "colour_factor_al",
    "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al",
)
DR4_EPOCH_REQUIRED_METADATA = ("source_id", "ra0", "dec0")
DR4_EPOCH_UNIT_EXPECTATIONS = {
    "obs_time_tcb": u.ns,
    "obs_time_bary_corr": u.ns,
    "scan_pos_angle": u.deg,
    "centroid_pos_al": u.mas,
    "centroid_pos_error_al": u.mas,
}


def read_ini(path):

    config = configparser.ConfigParser(comment_prefixes = ("#", ),
                                       inline_comment_prefixes = ("#", ))
    if not config.read(path):

        raise FileNotFoundError(f"Could not read config file: {path}")
    validate_config(config)
    return config


def validate_config(config):
    """Check required configuration sections and option names."""

    present = set(config.sections())
    missing = sorted(REQUIRED_CONFIG_SECTIONS - present)
    if missing:

        raise ValueError(f"Configuration is missing required section(s): {', '.join(missing)}")
    unknown_sections = sorted(present - REQUIRED_CONFIG_SECTIONS)
    if unknown_sections:

        raise ValueError(f"Unknown configuration section(s): {', '.join(unknown_sections)}")
    for section, allowed in CONFIG_OPTIONS.items():

        missing_options = sorted(allowed - set(config[section]))
        if missing_options:

            raise ValueError(
                f"Configuration section [{section}] is missing required option(s): "
                f"{', '.join(missing_options)}. Copy configs/template.ini and set inactive options to None.")
        for option in config[section]:

            if option in allowed:

                continue
            suggestion = difflib.get_close_matches(option, sorted(allowed), n = 1)
            hint = f" Did you mean {suggestion[0]!r}?" if suggestion else ""
            raise ValueError(f"Unknown option [{section}] {option!r}.{hint}")
    validate_config_values(config)


def validate_config_values(config):
    """Reject unsupported active-mode values before loading data or sampling."""

    n_companions = config["system"].getint("n_companions")
    if n_companions < 1:

        raise ValueError("[system] n_companions must be at least one")
    gaia = config["gaia"]
    gaia_epoch_uncertainty_scale(gaia)
    gaia_source_id = config_value_or_none(gaia, "source_id")
    if gaia_source_id is not None:

        try:

            if int(gaia_source_id) <= 0:

                raise ValueError
        except ValueError as exc:

            raise ValueError("[gaia] source_id must be a positive Gaia DR4 source ID or None") from exc

    absolute_file = config_value_or_none(config["files"], "absolute_astrometry_file")
    if absolute_file is not None:

        absolute = config["absolute_astrometry"]
        if absolute.get("format").strip().lower() not in ("radec", "radec_correlated"):

            raise ValueError(
                "[absolute_astrometry] format must be radec or radec_correlated when a file is supplied")
        if absolute.get("frame").strip().lower() != "icrs":

            raise ValueError("[absolute_astrometry] frame must be ICRS when a file is supplied")
    for section_name, active in (("gaia", gaia_source_id is not None),
                                 ("absolute_astrometry", absolute_file is not None)):
        if not active:

            continue
        section = config[section_name]
        target = section.get("astrometric_target").strip().lower()
        if target not in ("primary", "secondary", "photocenter"):

            raise ValueError(
                f"[{section_name}] astrometric_target must be primary, secondary, or photocenter")
        if target == "photocenter":

            model = section.get("photocenter_model").strip().lower()
            if model not in ("primary", "flux_weighted", "free_scale"):

                raise ValueError(
                    f"[{section_name}] photocenter_model must be primary, flux_weighted, or free_scale")
            if model == "flux_weighted":

                secondary_flux_fractions(section, n_companions)
            if model == "free_scale":

                free_scale_bounds(section)
        if target == "secondary":

            index = config_value_or_none(section, "astrometric_companion_index")
            if index is None:

                raise ValueError(
                    f"[{section_name}] astrometric_companion_index is required for secondary astrometry")
            try:
                index = int(index)
            except ValueError as exc:
                raise ValueError(
                    f"[{section_name}] astrometric_companion_index must be an integer") from exc
            if not 0 <= index < n_companions:

                raise ValueError(
                    f"[{section_name}] astrometric_companion_index is outside the companion range")


def config_value_or_none(section, option):
    """Return an explicitly optional INI value, mapping ``None`` to ``None``.

    Optional inputs are written as ``option = None`` rather than being
    commented out or omitted. The strict config validator requires every
    listed option to be written explicitly.
    """
    value = section.get(option, fallback = None)
    if value is None:
        return None
    value = value.strip()
    if not value:
        raise ValueError(f"[{section.name}] {option} must be a value or None, not blank")
    return None if value.lower() == "none" else value


def config_float_or_none(section, option):
    """Return a floating-point INI value, preserving the explicit ``None`` sentinel."""

    value = config_value_or_none(section, option)
    return None if value is None else float(value)


def gaia_epoch_uncertainty_scale(gaia_config):
    """Return the positive multiplicative scale for Gaia AL formal errors."""

    scale = gaia_config.getfloat("epoch_uncertainty_scale")
    if not np.isfinite(scale) or scale <= 0.0:

        raise ValueError("[gaia] epoch_uncertainty_scale must be a positive finite number")
    return scale


def _xml_timesys(path):
    """Return the VOTable TIMESYS origin and scale for native DR4 data."""

    with open(path, encoding = "utf-8") as handle:
        head = handle.read(65536)
    match = re.search(r'timeorigin="([0-9.+-]+)"', head)
    if match is None:

        raise ValueError("Could not find TIMESYS timeorigin in VOTable")
    scale_match = re.search(r'<TIMESYS\b[^>]*\btimescale="([^"]+)"', head,
                            flags = re.IGNORECASE)
    if scale_match is None:

        raise ValueError("Could not find TIMESYS timescale in VOTable")
    return float(match.group(1)), scale_match.group(1).upper()


def _xml_time_origin(path):
    """Return the VOTable TIMESYS origin in JD(TCB)."""

    return _xml_timesys(path)[0]


def _votable_parameters(path):
    """Read scalar metadata stored as VOTable PARAM elements."""

    document = parse_votable(path)
    values = {}
    for resource in document.resources:

        for table in resource.tables:

            for parameter in table.params:

                values[parameter.name] = parameter.value
    return values


def _validate_dr4_votable(table, metadata, path, time_scale):
    """Check the public DR4 raw epoch-astrometry contract before fitting."""

    missing = sorted(set(DR4_EPOCH_REQUIRED_COLUMNS) - set(table.colnames))
    missing += sorted(name for name in DR4_EPOCH_REQUIRED_METADATA
                      if name not in table.colnames and name not in metadata)
    if missing:

        present = ", ".join(table.colnames)
        raise ValueError(
            f"{path} is not a supported native DR4 epoch-astrometry VOTable. "
            f"Missing required column(s): {', '.join(missing)}. Present: {present}")
    if time_scale != "TCB":

        raise ValueError(
            f"{path} has TIMESYS timescale={time_scale!r}; DR4 epoch astrometry "
            "must be read as TCB.")
    for name, expected_unit in DR4_EPOCH_UNIT_EXPECTATIONS.items():

        unit = table[name].unit
        if unit is None or not u.Unit(unit).is_equivalent(expected_unit):

            raise ValueError(
                f"{path} column {name!r} has unit {unit!r}; expected a unit "
                f"compatible with {expected_unit}.")


def _scalar_or_nan(value):
    """Turn a possibly masked VOTable scalar into a float without warnings."""

    scalar = np.ma.asarray(value)
    if np.ma.is_masked(scalar):

        return np.nan
    return float(scalar)


def load_dr4_votable(path, source_id, agis_only = True):
    """Flatten a native DR4 epoch-astrometry VOTable to one AL CCD per row.

    Gaia provides one row per FoV transit, with arrays of CCD measurements.
    The returned dictionary always has scalar NumPy arrays, which are the only
    format used below. Times are barycentric JD(TCB): obs_time_tcb plus the
    one barycentric correction published for the transit.
    """
    path = Path(path)
    raw = Table.read(path, format = "votable")
    metadata = _votable_parameters(path)
    time_origin, time_scale = _xml_timesys(path)
    _validate_dr4_votable(raw, metadata, path, time_scale)
    if "source_id" in raw.colnames:

        rows = raw[np.asarray(raw["source_id"], dtype = np.int64) == int(source_id)]
        if len(rows) == 0:

            ids = ", ".join(str(int(x)) for x in np.unique(raw["source_id"]))
            raise ValueError(f"source_id {source_id} is not in {path}. Available: {ids}")
    else:

        file_source_id = int(metadata["source_id"])
        if file_source_id != int(source_id):

            raise ValueError(
                f"source_id {source_id} is not in {path}. Available: {file_source_id}")
        rows = raw

    out = {
        name: []
        for name in ("time_jd", "al_mas", "al_err_mas", "scan_rad", "parallax_factor_al",
                     "parallax_factor_ac", "colour_factor_al", "used", "transit_id")
    }
    ra0 = (_scalar_or_nan(rows[0]["ra0"]) if "ra0" in raw.colnames else
           _scalar_or_nan(metadata["ra0"]))
    dec0 = (_scalar_or_nan(rows[0]["dec0"]) if "dec0" in raw.colnames else
            _scalar_or_nan(metadata["dec0"]))
    source_excess = _scalar_or_nan(rows[0]["agis_source_excess_noise"])

    for row in rows:
        time_ns = np.ma.asarray(row["obs_time_tcb"], dtype = float).filled(np.nan)
        al = np.ma.asarray(row["centroid_pos_al"], dtype = float).filled(np.nan)
        err = np.ma.asarray(row["centroid_pos_error_al"], dtype = float).filled(np.nan)
        scan = np.ma.asarray(row["scan_pos_angle"], dtype = float).filled(np.nan)
        colour = np.ma.asarray(row["colour_factor_al"], dtype = float).filled(np.nan)
        used = np.ma.asarray(row["used_by_agis_al"], dtype = bool).filled(False)
        n = len(time_ns)
        if not all(len(x) == n for x in (al, err, scan, colour, used)):
            raise ValueError(f"Misaligned CCD arrays in transit {row['transit_id']}")
        correction_ns = _scalar_or_nan(row["obs_time_bary_corr"])
        pf = _scalar_or_nan(row["parallax_factor_al"])
        # AC factors are kept for the two-dimensional plotting display.
        pf_ac = _scalar_or_nan(row["parallax_factor_ac"])

        out["time_jd"].append(time_origin + (time_ns + correction_ns) / 86400e9)
        out["al_mas"].append(al)
        out["al_err_mas"].append(err)
        out["scan_rad"].append(np.deg2rad(scan))
        out["parallax_factor_al"].append(np.full(n, pf))
        out["parallax_factor_ac"].append(np.full(n, pf_ac))
        out["colour_factor_al"].append(colour)
        out["used"].append(used)
        out["transit_id"].append(np.full(n, int(row["transit_id"]), dtype = np.int64))

    for key in out:
        out[key] = np.concatenate(out[key])
    good = (np.isfinite(out["time_jd"]) & np.isfinite(out["al_mas"])
            & np.isfinite(out["al_err_mas"]) & np.isfinite(out["scan_rad"])
            & np.isfinite(out["parallax_factor_al"]) & (out["al_err_mas"] > 0))
    n_ccd_total = len(out["time_jd"])
    n_ccd_finite = int(np.count_nonzero(good))
    n_ccd_used_by_agis = int(np.count_nonzero(out["used"] & good))
    if agis_only:
        good &= out["used"]
    for key in out:
        out[key] = out[key][good]
    order = np.argsort(out["time_jd"])
    for key in out:
        out[key] = out[key][order]
    out.update(ra0_deg = ra0,
               dec0_deg = dec0,
               source_excess_noise_mas = source_excess,
               source_id = int(source_id),
               time_scale = time_scale,
               input_format = "dr4_votable",
               n_transits = len(rows),
               n_ccd_total = n_ccd_total,
               n_ccd_finite = n_ccd_finite,
               n_ccd_used_by_agis = n_ccd_used_by_agis,
               n_ccd_retained = len(out["time_jd"]),
               timesys_origin_jd_tcb = time_origin)
    return out


def gaia_epoch_preflight(astrometry, reference_epoch_jd = 2457936.875,
                         fit_colour_offset = False):
    """Summarise and linearly fit a native Gaia AL time series.

    This checks the input data, not the orbital likelihood. It
    solves the five standard tangent-plane terms (and optionally the
    pseudo-colour offset used in Gaia's six-parameter solution) using exactly
    the CCD rows supplied by :func:`load_dr4_votable`.
    """
    required = ("time_jd", "al_mas", "al_err_mas", "scan_rad",
                "parallax_factor_al")
    missing = sorted(set(required) - set(astrometry))
    if missing:
        raise ValueError(f"Astrometry is missing preflight input(s): {', '.join(missing)}")
    if fit_colour_offset and "colour_factor_al" not in astrometry:
        raise ValueError("A pseudo-colour fit requires colour_factor_al")

    dt = (astrometry["time_jd"] - reference_epoch_jd) / DAYS_PER_YEAR
    sin_scan = np.sin(astrometry["scan_rad"])
    cos_scan = np.cos(astrometry["scan_rad"])
    columns = [sin_scan, cos_scan, astrometry["parallax_factor_al"],
               dt * sin_scan, dt * cos_scan]
    names = ["dra_ref_mas", "ddec_ref_mas", "parallax_mas",
             "pmra_masyr", "pmdec_masyr"]
    if fit_colour_offset:
        columns.append(astrometry["colour_factor_al"])
        names.append("pseudocolour_offset")
    design = np.column_stack(columns)
    error = astrometry["al_err_mas"]
    weighted_design = design / error[:, None]
    weighted_data = astrometry["al_mas"] / error
    parameters, _, rank, _ = np.linalg.lstsq(weighted_design, weighted_data, rcond = None)
    normal = weighted_design.T @ weighted_design
    covariance = np.linalg.pinv(normal)
    residual = astrometry["al_mas"] - design @ parameters
    chi2 = float(np.sum((residual / error)**2))
    dof = len(residual) - len(parameters)
    reduced_chi2 = chi2 / dof if dof > 0 else np.nan
    f2 = (np.sqrt(9.0 * dof / 2.0)
          * (reduced_chi2**(1.0 / 3.0) + 2.0 / (9.0 * dof) - 1.0)
          if dof > 0 else np.nan)
    return {
        "source_id": astrometry.get("source_id"),
        "reference_epoch_jd": reference_epoch_jd,
        "fit_colour_offset": fit_colour_offset,
        "parameter_names": names,
        "parameters": parameters,
        "parameter_errors": np.sqrt(np.diag(covariance)),
        "rank": int(rank),
        "n_ccd": len(residual),
        "chi2": chi2,
        "dof": int(dof),
        "reduced_chi2": reduced_chi2,
        "f2": f2,
        "rms_residual_mas": float(np.sqrt(np.mean(residual**2))),
        "summary": {
            key: astrometry[key]
            for key in ("input_format", "time_scale", "timesys_origin_jd_tcb",
                        "n_transits", "n_ccd_total", "n_ccd_finite",
                        "n_ccd_used_by_agis", "n_ccd_retained")
            if key in astrometry
        },
    }


def gaia_input_warnings(astrometry, uncertainty_scale = 1.0):
    """Return short, non-fatal warnings about a loaded Gaia AL data set."""

    warnings = []
    n_ccd = len(astrometry["time_jd"])
    if n_ccd == 0:

        raise ValueError("No usable Gaia AL CCD measurements remain after input filtering")
    transit_id = astrometry.get("transit_id")
    n_transits = len(np.unique(transit_id)) if transit_id is not None else n_ccd
    if n_transits < 5:

        warnings.append(f"only {n_transits} Gaia transit(s) were retained")
    n_finite = astrometry.get("n_ccd_finite")
    n_retained = astrometry.get("n_ccd_retained", n_ccd)
    if n_finite and n_retained / n_finite < 0.5:

        warnings.append(
            f"only {n_retained}/{n_finite} finite Gaia CCD measurements were retained after filtering")
    errors = uncertainty_scale * astrometry["al_err_mas"]
    error_ratio = np.nanmax(errors) / np.nanmin(errors)
    if error_ratio > 100.0:

        warnings.append(
            f"Gaia AL formal uncertainties span a factor of {error_ratio:.0f}")
    source_excess = astrometry.get("source_excess_noise_mas", np.nan)
    if np.isfinite(source_excess) and source_excess > 3.0 * np.median(errors):

        warnings.append(
            "Gaia source excess noise is large relative to the median formal AL uncertainty")
    return warnings


def gaia_residual_diagnostics(astrometry, residual_mas, jitter_mas,
                              uncertainty_scale = 1.0):
    """Summarise best-fit Gaia AL residuals without changing the likelihood."""

    residual_mas = np.asarray(residual_mas, dtype = float)
    formal_error = np.asarray(astrometry["al_err_mas"], dtype = float)
    scaled_formal_error = uncertainty_scale * formal_error
    effective_error = np.hypot(scaled_formal_error, jitter_mas)
    normalized = residual_mas / effective_error
    abs_normalized = np.abs(normalized)
    transit_id = np.asarray(astrometry.get("transit_id", np.arange(len(residual_mas))))
    transit_rms = np.array([
        np.sqrt(np.mean(normalized[transit_id == transit]**2))
        for transit in np.unique(transit_id)
    ])
    diagnostics = {
        "n_ccd": len(residual_mas),
        "n_transits": len(transit_rms),
        "median_formal_error_mas": float(np.median(formal_error)),
        "epoch_uncertainty_scale": float(uncertainty_scale),
        "median_scaled_formal_error_mas": float(np.median(scaled_formal_error)),
        "gaia_jitter_mas": float(jitter_mas),
        "jitter_to_median_scaled_formal_error": float(
            jitter_mas / np.median(scaled_formal_error)),
        "rms_residual_mas": float(np.sqrt(np.mean(residual_mas**2))),
        "rms_normalized_residual": float(np.sqrt(np.mean(normalized**2))),
        "median_abs_normalized_residual": float(np.median(abs_normalized)),
        "fraction_abs_normalized_gt_3": float(np.mean(abs_normalized > 3.0)),
        "fraction_abs_normalized_gt_5": float(np.mean(abs_normalized > 5.0)),
        "median_transit_rms": float(np.median(transit_rms)),
        "max_transit_rms": float(np.max(transit_rms)),
    }
    warnings = []
    if diagnostics["jitter_to_median_scaled_formal_error"] >= 1.0:

        warnings.append(
            "fitted Gaia jitter is at least the median formal AL uncertainty; "
            "the Gaussian jitter term may be absorbing additional scatter")
    if diagnostics["fraction_abs_normalized_gt_5"] > 0.01:

        warnings.append(
            "more than 1% of Gaia AL residuals are farther than 5 effective sigma from the model")
    if diagnostics["max_transit_rms"] > 3.0:

        warnings.append(
            "at least one Gaia transit has a normalized CCD residual RMS above 3")
    return diagnostics, warnings


def load_flat_al_table(path):
    """Load a flattened along-scan astrometry table.

    Expected columns: BJD(TCB), AL [mas], AL error [mas], parallax factor,
    scan angle [deg], and optional outlier flag (1 means reject). Whitespace
    and comma-separated files are both accepted; lines beginning with # are
    comments.
    """
    data = np.genfromtxt(path, comments = "#", delimiter = None)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 5:
        # Retry comma-separated input.
        data = np.genfromtxt(path, comments = "#", delimiter = ",")
        if data.ndim == 1:
            data = data[None, :]
    if data.shape[1] < 5:
        raise ValueError("Flattened AL astrometry needs at least five columns")
    if np.any(data[:, 0] < 2_000_000.0):

        raise ValueError("Flattened AL epochs must be full BJD(TCB), not MJD or reduced JD")
    used = np.ones(len(data), dtype = bool) if data.shape[1] < 6 else data[:, 5] == 0
    good = np.isfinite(data[:, :5]).all(axis = 1) & (data[:, 2] > 0) & used
    data = data[good]
    return dict(time_jd = data[:, 0],
                al_mas = data[:, 1],
                al_err_mas = data[:, 2],
                parallax_factor_al = data[:, 3],
                parallax_factor_ac = np.full(len(data), np.nan),
                scan_rad = np.deg2rad(data[:, 4]),
                used = np.ones(len(data), dtype = bool),
                transit_id = np.arange(len(data)),
                ra0_deg = np.nan,
                dec0_deg = np.nan,
                source_excess_noise_mas = np.nan,
                source_id = None,
                time_scale = "TCB",
                input_format = "flat_al")


def epoch_astrometry_path(source_id):
    """Return the local native-DR4 cache path for one Gaia source."""

    return EPOCH_ASTROMETRY_DIRECTORY / f"EPOCH_ASTROMETRY_Gaia_DR4_{int(source_id)}.xml"


def download_epoch_astrometry(source_id):
    """Fetch one native DR4 epoch-astrometry VOTable into the local cache."""

    destination = epoch_astrometry_path(source_id)
    if destination.exists():

        return destination
    try:

        from astroquery.gaia import Gaia
    except ImportError as exc:

        raise ImportError(
            "Gaia epoch astrometry is not cached. Install astroquery with "
            "'python3 -m pip install astroquery' and try again.") from exc
    EPOCH_ASTROMETRY_DIRECTORY.mkdir(exist_ok = True)
    print(f"Downloading Gaia DR4 epoch astrometry for source {source_id}.")
    with TemporaryDirectory(dir = EPOCH_ASTROMETRY_DIRECTORY) as temporary_directory:

        download_directory = Path(temporary_directory)
        request = dict(
            ids = [int(source_id)],
            data_release = "Gaia DR4",
            data_structure = "DATAMODEL_STANDARD",
            retrieval_type = "EPOCH_ASTROMETRY",
            linking_parameter = "SOURCE_ID",
            format = "votable",
        )
        previous_directory = getcwd()
        try:

            chdir(download_directory)
            if "dump_to_file" in signature(Gaia.load_data).parameters:

                Gaia.load_data(**request, dump_to_file = True)
            else:

                Gaia.load_data(**request,
                               output_file = download_directory / "epoch_astrometry.zip",
                               overwrite_output_file = True)
        finally:

            chdir(previous_directory)
        for archive in download_directory.rglob("*.zip"):

            with ZipFile(archive) as contents:

                contents.extractall(archive.parent)
        products = list(download_directory.rglob("*.xml"))
        if len(products) != 1:

            names = ", ".join(path.name for path in products) or "none"
            raise RuntimeError(
                f"Expected one Gaia epoch-astrometry XML product for source {source_id}; found {names}. "
                "The Gaia archive may not have returned the epoch product yet.")
        move(products[0], destination)
    print(f"Cached Gaia epoch astrometry at {destination}.")
    return destination


def load_epoch_astrometry(config):
    """Load cached or newly downloaded native Gaia DR4 epoch astrometry."""

    source_id = config_value_or_none(config["gaia"], "source_id")
    if source_id is None:

        return None
    path = download_epoch_astrometry(int(source_id))
    return load_dr4_votable(path, int(source_id), agis_only = True)


def load_rv_file(path):
    """Read BJD(TCB), RV [m/s], uncertainty [m/s], and instrument ID."""

    data = np.genfromtxt(path, comments = "#", delimiter = None)
    if data.ndim == 1:

        data = data[None, :]
    if data.shape[1] < 4:

        data = np.genfromtxt(path, comments = "#", delimiter = ",")
        if data.ndim == 1:

            data = data[None, :]
    if data.shape[1] < 4:

        raise ValueError("RV file needs four columns: BJD RV RV_error instrument_ID")
    if not np.isfinite(data[:, :3]).all() or np.any(data[:, 2] <= 0):

        raise ValueError("RV file has nonfinite values or nonpositive errors")
    if np.any(data[:, 0] < 2_000_000.0):

        raise ValueError("RV epochs must be full BJD(TCB), not reduced JD or MJD")
    inst = data[:, 3].astype(int)
    if not np.allclose(inst, data[:, 3]) or np.min(inst) != 0:

        raise ValueError("RV instrument IDs must be sequential integers beginning at 0")
    unique = np.unique(inst)
    if not np.array_equal(unique, np.arange(unique.size)):

        raise ValueError("RV instrument IDs must have no gaps")
    order = np.argsort(data[:, 0])
    return dict(time_jd = data[order, 0],
                rv_mps = data[order, 1],
                rv_err_mps = data[order, 2],
                inst = inst[order],
                ninst = unique.size)


def load_relative_astrometry(path, n_companions):
    """Read resolved relative astrometry for one or more companions.

    Each row is decimal year, separation [arcsec], separation uncertainty
    [arcsec], position angle [deg], PA uncertainty [deg], separation--PA
    correlation, and a zero-based companion index. Position angle is east of
    north and the separation vector is primary to companion.
    """
    data = np.genfromtxt(path, comments = "#", delimiter = None)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 7:
        data = np.genfromtxt(path, comments = "#", delimiter = ",")
        if data.ndim == 1:
            data = data[None, :]
    if data.ndim != 2 or data.shape[1] < 7:
        raise ValueError("Relative-astrometry file needs seven columns")
    data = data[:, :7]
    if not np.isfinite(data).all():
        raise ValueError("Relative-astrometry file has nonfinite values")
    if np.any(data[:, 1] < 0) or np.any(data[:, 2] <= 0) or np.any(data[:, 4] <= 0):
        raise ValueError("Relative astrometry needs nonnegative separations and positive errors")
    if np.any(np.abs(data[:, 5]) >= 1.0):
        raise ValueError("Relative-astrometry separation--PA correlations must lie inside (-1, 1)")
    companion_index = data[:, 6].astype(int)
    if not np.allclose(data[:, 6], companion_index):
        raise ValueError("Relative-astrometry companion indices must be integers")
    if np.any(companion_index < 0) or np.any(companion_index >= n_companions):
        raise ValueError(
            f"Relative-astrometry companion indices must run from 0 to {n_companions - 1}")
    order = np.argsort(data[:, 0])
    data = data[order]
    companion_index = companion_index[order]
    return dict(decimal_year = data[:, 0],
                time_jd = 2451545.0 + (data[:, 0] - 2000.0) * DAYS_PER_YEAR,
                sep_arcsec = data[:, 1],
                sep_err_arcsec = data[:, 2],
                pa_deg = np.mod(data[:, 3], 360.0),
                pa_err_deg = data[:, 4],
                sep_pa_corr = data[:, 5],
                companion_index = companion_index)


def load_absolute_astrometry(path, absolute_config):
    """Load unresolved absolute RA/Dec astrometry into a fixed tangent plane.

    All epochs must be full BJD(TCB), matching the Gaia epoch-astrometry
    reader. The ``radec`` layout expects BJD(TCB), RA [deg], Dec [deg],
    sigma(RA*cos(Dec)) [mas], and sigma(Dec) [mas], then ignores later
    columns. ``radec_correlated`` additionally reads an RA/Dec correlation
    coefficient from the sixth column.
    Coordinates must be ICRS-like absolute RA/Dec;
    their constant zero point is absorbed by the fitted reference offsets.
    """
    kind = absolute_config.get("format").strip().lower()
    frame = absolute_config.get("frame").strip().lower()
    if kind not in ("radec", "radec_correlated"):

        raise ValueError("absolute_astrometry format must be radec or radec_correlated")
    if frame != "icrs":
        raise ValueError("absolute_astrometry frame must currently be ICRS")

    data = np.genfromtxt(path, comments = "#", delimiter = None)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[1] < 5:
        data = np.genfromtxt(path, comments = "#", delimiter = ",")
        if data.ndim == 1:
            data = data[None, :]
    if data.ndim != 2 or data.shape[1] < 5:
        raise ValueError("Absolute astrometry needs at least five columns")
    if not np.isfinite(data[:, :5]).all() or np.any(data[:, 3:5] <= 0.0):
        raise ValueError("Absolute astrometry has nonfinite values or nonpositive errors")
    if np.any(data[:, 0] < 2_000_000.0):
        raise ValueError("Absolute-astrometry epochs must be full BJD(TCB), not MJD or reduced JD")
    correlation = np.zeros(len(data))
    if kind == "radec_correlated":

        if data.shape[1] < 6:

            raise ValueError("radec_correlated absolute astrometry needs an RA/Dec correlation column")
        correlation = data[:, 5]
        if not np.isfinite(correlation).all() or np.any(np.abs(correlation) >= 1.0):
            raise ValueError("Absolute-astrometry RA/Dec correlations must lie inside (-1, 1)")

    order = np.argsort(data[:, 0])
    data = data[order]
    correlation = correlation[order]
    time_jd = data[:, 0]
    ra_ref = config_float_or_none(absolute_config, "reference_ra_deg")
    dec_ref = config_float_or_none(absolute_config, "reference_dec_deg")
    if ra_ref is None:
        # Circular mean keeps the tangent reference near the observed points.
        ra_ref = np.rad2deg(np.angle(np.mean(np.exp(1j * np.deg2rad(data[:, 1]))))) % 360.0
    if dec_ref is None:
        dec_ref = np.mean(data[:, 2])
    cos_dec_ref = np.cos(np.deg2rad(dec_ref))
    dra = (np.mod(data[:, 1] - ra_ref + 180.0, 360.0) - 180.0) * cos_dec_ref * 3.6e6
    ddec = (data[:, 2] - dec_ref) * 3.6e6

    xyz = get_body_barycentric("earth", Time(time_jd, format = "jd", scale = "tcb")).xyz.to_value("au")
    ra_rad, dec_rad = np.deg2rad([ra_ref, dec_ref])
    x, y, z = xyz
    parallax_factor_ra = x * np.sin(ra_rad) - y * np.cos(ra_rad)
    parallax_factor_dec = (x * np.cos(ra_rad) * np.sin(dec_rad) +
                           y * np.sin(ra_rad) * np.sin(dec_rad) - z * np.cos(dec_rad))
    return dict(time_jd = time_jd,
                decimal_year = 2000.0 + (time_jd - 2451545.0) / DAYS_PER_YEAR,
                dra_mas = dra,
                ddec_mas = ddec,
                ra_err_mas = data[:, 3],
                dec_err_mas = data[:, 4],
                ra_dec_corr = correlation,
                parallax_factor_ra = parallax_factor_ra,
                parallax_factor_dec = parallax_factor_dec,
                ra_ref_deg = ra_ref,
                dec_ref_deg = dec_ref,
                input_format = kind,
                frame = "ICRS")


def kepler(Marr, eccarr):
    """Solve Kepler's equation with third-order Newton corrections."""

    Marr, eccarr = np.broadcast_arrays(np.asarray(Marr, dtype = float),
                                       np.asarray(eccarr, dtype = float))
    Marr = np.atleast_1d(Marr)
    eccarr = np.atleast_1d(eccarr)

    conv = 1.0e-12  # convergence criterion
    k = 0.85

    Earr = Marr + np.sign(np.sin(Marr)) * k * eccarr  # first guess at E
    # fiarr should go to zero when converges
    fiarr = Earr - eccarr * np.sin(Earr) - Marr
    convd = np.where(np.abs(fiarr) > conv)[0]  # which indices have not converged
    nd = len(convd)  # number of unconverged elements
    count = 0

    while nd > 0:  # while unconverged elements exist
        count += 1

        M = Marr[convd]  # just the unconverged elements ...
        ecc = eccarr[convd]
        E = Earr[convd]

        fi = Earr[convd] - ecc * np.sin(E) - M  # should go to 0
        fip = 1 - ecc * np.cos(E)  # d/dE(fi)
        fipp = ecc * np.sin(E)  # d/dE(d/dE(fi))
        fippp = 1 - fip  # d/dE(d/dE(d/dE(fi)))

        # first, second, and third order corrections to E
        d1 = -fi / fip
        d2 = -fi / (fip + d1 * fipp / 2.0)
        d3 = -fi / (fip + d2 * fipp / 2.0 + d2 * d2 * fippp / 6.0)
        E = E + d3
        Earr[convd] = E
        fiarr = Earr - eccarr * np.sin(Earr) - Marr  # how well did we do?
        convd = np.abs(fiarr) > conv  # test for convergence
        nd = np.sum(convd)

    if Earr.size > 1:

        return Earr
    return Earr[0]


def primary_orbit(time_jd, m1, m2, period_years, incl, eccentricity, omega, omega_node, t_peri_jd,
                  parallax_mas):
    """Primary-star RA*, Dec reflex [mas] and RV [m/s] for a dark companion.

    Orbital angles describe the luminous primary's reflex orbit. This keeps
    the AL and RV signs tied to the same body.
    """
    period_days = period_years * DAYS_PER_YEAR
    total_mass = m1 + m2
    relative_a_au = (total_mass * period_years**2)**(1.0 / 3.0)
    primary_a_au = relative_a_au * m2 / total_mass
    primary_a_mas = primary_a_au * parallax_mas

    # Mean anomaly is zero at periastron, so this is T_peri (not a transit
    # or conjunction time).
    mean_anomaly = 2.0 * np.pi * (np.asarray(time_jd) - t_peri_jd) / period_days
    eccentric_anomaly = kepler(mean_anomaly, eccentricity)
    x = np.cos(eccentric_anomaly) - eccentricity
    y = np.sqrt(1.0 - eccentricity**2) * np.sin(eccentric_anomaly)
    # Omega is the conventional longitude of ascending node: measured
    # eastward from North, matching the position-angle convention of relative
    # astrometry. In the Thiele--Innes equations below A/F are North and
    # B/G are East, so no additional 90-degree rotation is required.
    co, so = np.cos(omega_node), np.sin(omega_node)
    cw, sw = np.cos(omega), np.sin(omega)
    ci = np.cos(incl)
    A = co * cw - so * sw * ci
    B = so * cw + co * sw * ci
    F = -co * sw - so * cw * ci
    G = -so * sw + co * cw * ci
    # Gaia's local sky convention is (East, North) = (alpha-star, delta).
    # In the standard Thiele-Innes construction A/F belong to the North
    # coordinate and B/G to the East coordinate. This ordering also matches
    # Orbitize's DR4 convention (x=North, y=East).
    ddec = primary_a_mas * (A * x + F * y)
    dra = primary_a_mas * (B * x + G * y)

    true_anomaly = 2.0 * np.arctan2(
        np.sqrt(1.0 + eccentricity) * np.sin(eccentric_anomaly / 2.0),
        np.sqrt(1.0 - eccentricity) * np.cos(eccentric_anomaly / 2.0))
    semiamp = (2.0 * np.pi * primary_a_au * np.sin(incl) /
               (period_days * np.sqrt(1.0 - eccentricity**2)) * AU_PER_DAY_MPS)
    rv = semiamp * (np.cos(true_anomaly + omega) + eccentricity * np.cos(omega))
    return dra, ddec, rv, primary_a_au


def relative_orbit(time_jd, m1, m2, period_years, incl, eccentricity, omega, omega_node, t_peri_jd,
                   parallax_mas):
    """Return the primary-to-companion separation in RA*, Dec [mas]."""
    dra_primary, ddec_primary, _, _ = primary_orbit(time_jd, m1, m2, period_years, incl,
                                                    eccentricity, omega, omega_node, t_peri_jd,
                                                    parallax_mas)
    # The primary's barycentric vector is -(m2 / total_mass) times the
    # primary-to-companion relative vector.
    scale = -(m1 + m2) / m2
    return scale * dra_primary, scale * ddec_primary


def core_parameter_count(n_companions):
    """Number of orbital and parallax coordinates before shared nuisance terms."""

    if n_companions < 1:

        raise ValueError("n_companions must be at least one")
    return 2 + 7 * n_companions  # true primary mass, one 7-vector per companion, parallax


def companion_start(index):
    """Starting theta index of companion ``index`` in the Jacobi ordering."""

    return 1 + 7 * index


def companion_theta_names(index):
    """Sampled-name convention for one companion's Keplerian block."""

    return [f"m2_{index}", f"period_{index}", f"incl_{index}",
            f"sqrt_e_sin_omega_{index}", f"sqrt_e_cos_omega_{index}",
            f"Omega_{index}", f"t_peri_offset_{index}"]


def system_primary_orbit(time_jd, p, t_peri_jd, return_components = False):
    """Additive Jacobi primary reflex orbit for an ordered companion system.

    Companions must be ordered from inner to outer. Orbit ``i`` is a two-body
    Kepler problem between companion ``i`` and the barycentre of the host plus
    every inner companion. The primary's observed motion is the sum of its
    reflex contributions from these Jacobi orbits. This is the standard
    additive-Keplerian approximation. It does not include N-body interactions.
    """
    shape = np.asarray(time_jd, dtype = float).shape
    dra_total = np.zeros(shape, dtype = float)
    ddec_total = np.zeros(shape, dtype = float)
    rv_total = np.zeros(shape, dtype = float)
    components = []
    interior_mass = p["m1"]
    for companion, tperi in zip(p["companions"], t_peri_jd):
        dra, ddec, rv, primary_a = primary_orbit(
            time_jd, interior_mass, companion["m2"], companion["period_years"],
            companion["incl"], companion["ecc"], companion["omega"], companion["Omega"],
            tperi, p["parallax"])
        dra_total += dra
        ddec_total += ddec
        rv_total += rv
        components.append(dict(dra_primary = dra, ddec_primary = ddec,
                               rv_primary = rv, primary_a_au = primary_a,
                               interior_mass = interior_mass))
        interior_mass += companion["m2"]
    if return_components:
        return dra_total, ddec_total, rv_total, components
    return dra_total, ddec_total, rv_total


def system_relative_orbits(time_jd, p, t_peri_jd):
    """Primary-to-each-companion offsets for a Jacobi companion hierarchy."""

    _dra, _ddec, _rv, components = system_primary_orbit(
        time_jd, p, t_peri_jd, return_components = True)
    offsets = []
    inner_primary_dra = np.zeros_like(np.asarray(time_jd, dtype = float))
    inner_primary_ddec = np.zeros_like(np.asarray(time_jd, dtype = float))
    for companion, contribution in zip(p["companions"], components):

        # The Jacobi separation is companion-minus-interior-barycentre. To
        # refer it to the primary, subtract the primary's motion within that
        # interior subsystem (the sum of the preceding reflex terms).
        mass_fraction = companion["m2"] / (contribution["interior_mass"] + companion["m2"])
        jacobi_dra = -contribution["dra_primary"] / mass_fraction
        jacobi_ddec = -contribution["ddec_primary"] / mass_fraction
        offsets.append((jacobi_dra - inner_primary_dra,
                        jacobi_ddec - inner_primary_ddec))
        inner_primary_dra += contribution["dra_primary"]
        inner_primary_ddec += contribution["ddec_primary"]
    return offsets


def relative_astrometry_model(relative_astrometry, p, t_peri_jd):
    """Predict separation [arcsec] and PA east of north [deg]."""

    offsets = system_relative_orbits(relative_astrometry["time_jd"], p, t_peri_jd)
    index = relative_astrometry["companion_index"]
    dra = np.empty_like(relative_astrometry["time_jd"], dtype = float)
    ddec = np.empty_like(dra)
    for companion_index, (candidate_dra, candidate_ddec) in enumerate(offsets):

        take = index == companion_index
        dra[take] = candidate_dra[take]
        ddec[take] = candidate_ddec[take]
    separation = np.hypot(dra, ddec) / 1000.0
    position_angle = np.mod(np.rad2deg(np.arctan2(dra, ddec)), 360.0)
    return separation, position_angle


def relative_astrometry_loglike(relative_astrometry, p, t_peri_jd):
    """Native correlated Gaussian likelihood in separation and position angle."""

    if relative_astrometry is None:

        return 0.0
    model_sep, model_pa = relative_astrometry_model(relative_astrometry, p, t_peri_jd)
    delta_sep = relative_astrometry["sep_arcsec"] - model_sep
    delta_pa = np.mod(relative_astrometry["pa_deg"] - model_pa + 180.0, 360.0) - 180.0
    sep_err = relative_astrometry["sep_err_arcsec"]
    pa_err = relative_astrometry["pa_err_deg"]
    correlation = relative_astrometry["sep_pa_corr"]
    one_minus_rho_squared = 1.0 - correlation**2
    z_sep = delta_sep / sep_err
    z_pa = delta_pa / pa_err
    chi_squared = ((z_sep**2 - 2.0 * correlation * z_sep * z_pa + z_pa**2) / one_minus_rho_squared)
    normalization = np.log((2.0 * np.pi)**2 * sep_err**2 * pa_err**2 * one_minus_rho_squared)
    return -0.5 * np.sum(chi_squared + normalization)


def astrometric_orbit_uses_free_scale(target_config):
    """Whether one astrometric data set needs a sampled photocenter scale."""

    target = target_config.get("astrometric_target", "photocenter").strip().lower()
    mode = photocenter_model(target_config)
    return target == "photocenter" and mode == "free_scale"


def photocenter_model(target_config):
    """Read the configured photocenter model."""

    return target_config.get("photocenter_model", "primary").strip().lower()


def free_scale_bounds(target_config):
    """Read the uniform bounds for an optional signed photocenter scale."""

    low = target_config.getfloat("free_scale_min")
    high = target_config.getfloat("free_scale_max")
    if not low < high:

        raise ValueError("free_scale_min must be smaller than free_scale_max")
    return low, high


def astrometric_jitter_bounds(priors):
    """Shared log-uniform support for every active astrometric jitter term."""

    low = priors.getfloat("astrometric_jitter_min_mas")
    high = priors.getfloat("astrometric_jitter_max_mas")
    if not (0.0 < low < high):

        raise ValueError("astrometric_jitter_min_mas must be positive and smaller than max")
    return low, high


def secondary_flux_fractions(target_config, n_companions):
    """Read one total-system light fraction for each companion.

    For one companion, the established scalar syntax remains valid. For a
    multi-companion unresolved system, write a comma-separated list in inner
    to outer order, e.g. ``0.03, 0.01``. The remaining light is assigned to
    the primary.
    """
    value = config_value_or_none(target_config, "secondary_flux_fraction")
    if value is None:
        raise ValueError("flux_weighted photocenter model requires secondary_flux_fraction")
    try:
        fractions = np.array([float(part.strip()) for part in value.split(",")], dtype = float)
    except ValueError as exc:
        raise ValueError("secondary_flux_fraction must be a comma-separated list of numbers") from exc
    if len(fractions) != n_companions or np.any(fractions < 0.0) or np.sum(fractions) > 1.0:
        raise ValueError(
            "secondary_flux_fraction needs one nonnegative total-light fraction per companion "
            "and their sum must not exceed one")
    return fractions


def astrometric_orbit(time_jd, p, t_peri_jd, target_config, scale_parameter = None):
    """Return the orbit measured by one astrometric data set in RA*, Dec [mas].

    ``astrometric_target`` selects a resolved primary or secondary component,
    or an unresolved photocenter. For the latter, ``photocenter_model`` can
    be ``primary`` (a dark companion), ``flux_weighted`` (a supplied secondary
    light fraction in this data set's bandpass), or ``free_scale``. The free
    scale is phenomenological: it multiplies the primary reflex
    orbit without asserting a flux ratio.
    """
    dra_primary, ddec_primary, _ = system_primary_orbit(time_jd, p, t_peri_jd)
    target = target_config.get("astrometric_target", "photocenter").strip().lower()
    if target == "primary":
        return dra_primary, ddec_primary
    elif target == "secondary":
        index = config_value_or_none(target_config, "astrometric_companion_index")
        if index is None:
            raise ValueError("secondary astrometry requires astrometric_companion_index")
        try:
            index = int(index)
        except ValueError as exc:
            raise ValueError("astrometric_companion_index must be an integer") from exc
        offsets = system_relative_orbits(time_jd, p, t_peri_jd)
        if not 0 <= index < len(offsets):
            raise ValueError("astrometric_companion_index is outside the configured companion range")
        return dra_primary + offsets[index][0], ddec_primary + offsets[index][1]
    elif target == "photocenter":
        mode = photocenter_model(target_config)
        if mode == "primary":
            return dra_primary, ddec_primary
        elif mode == "flux_weighted":
            dra, ddec = dra_primary.copy(), ddec_primary.copy()
            for beta, (relative_dra, relative_ddec) in zip(
                    secondary_flux_fractions(target_config, len(p["companions"])),
                    system_relative_orbits(time_jd, p, t_peri_jd)):
                dra += beta * relative_dra
                ddec += beta * relative_ddec
            return dra, ddec
        elif mode == "free_scale":
            if scale_parameter is None or scale_parameter not in p:
                raise ValueError("free_scale requires its sampled photocenter-scale parameter")
            return p[scale_parameter] * dra_primary, p[scale_parameter] * ddec_primary
        else:
            raise ValueError("photocenter_model must be primary, flux_weighted, or free_scale")
    else:
        raise ValueError("astrometric_target must be primary, secondary, or photocenter")


def absolute_astrometry_model(absolute_astrometry, p, t_peri_jd, absolute_config, reference_epoch_jd):
    """Predict unresolved absolute tangent-plane positions in mas."""

    dt = (absolute_astrometry["time_jd"] - reference_epoch_jd) / DAYS_PER_YEAR
    dra_orbit, ddec_orbit = astrometric_orbit(
        absolute_astrometry["time_jd"], p, t_peri_jd, absolute_config,
        scale_parameter = "absolute_photocenter_scale")
    dra = (p["dra_ref"] + p["pmra"] * dt +
           p["parallax"] * absolute_astrometry["parallax_factor_ra"] + dra_orbit)
    ddec = (p["ddec_ref"] + p["pmdec"] * dt +
            p["parallax"] * absolute_astrometry["parallax_factor_dec"] + ddec_orbit)
    return dra, ddec


def absolute_astrometry_loglike(absolute_astrometry, p, t_peri_jd, absolute_config,
                                reference_epoch_jd):
    """Correlated 2-D Gaussian likelihood for unresolved absolute astrometry."""
    if absolute_astrometry is None:

        return 0.0
    model_ra, model_dec = absolute_astrometry_model(absolute_astrometry, p, t_peri_jd,
                                                    absolute_config, reference_epoch_jd)
    jitter = p["absolute_astrometric_jitter"]
    ra_measurement_err = absolute_astrometry["ra_err_mas"]
    dec_measurement_err = absolute_astrometry["dec_err_mas"]
    ra_variance = ra_measurement_err**2 + jitter**2
    dec_variance = dec_measurement_err**2 + jitter**2
    correlation = absolute_astrometry["ra_dec_corr"]
    # Jitter is an independent per-coordinate variance. It must not also
    # inflate the measured RA/Dec covariance encoded by ``correlation``.
    covariance = correlation * ra_measurement_err * dec_measurement_err
    determinant = ra_variance * dec_variance - covariance**2
    delta_ra = absolute_astrometry["dra_mas"] - model_ra
    delta_dec = absolute_astrometry["ddec_mas"] - model_dec
    chi_squared = ((dec_variance * delta_ra**2 - 2.0 * covariance * delta_ra * delta_dec +
                    ra_variance * delta_dec**2) / determinant)
    normalization = np.log((2.0 * np.pi)**2 * determinant)
    return -0.5 * np.sum(chi_squared + normalization)


def unpack_theta(theta, ninst, fit_gaia_al = True, fit_absolute_astrometry = False,
                 fit_gaia_free_scale = False, fit_absolute_free_scale = False,
                 n_companions = 1):
    """Unpack a primary plus ordered additive-Keplerian companion blocks."""
    theta = np.asarray(theta, dtype = float)
    core_count = core_parameter_count(n_companions)
    names = ["m1"]
    for index in range(n_companions):

        names += companion_theta_names(index)
    names += ["parallax"]
    if fit_gaia_al or fit_absolute_astrometry:

        names += ["dra_ref", "ddec_ref", "pmra", "pmdec"]
    if fit_gaia_al:

        names += ["gaia_astrometric_jitter"]
    if fit_absolute_astrometry:

        names += ["absolute_astrometric_jitter"]
    if fit_gaia_free_scale:

        names += ["gaia_photocenter_scale"]
    if fit_absolute_free_scale:

        names += ["absolute_photocenter_scale"]
    needed = len(names) + ninst
    if len(theta) != needed:

        raise ValueError(f"Expected {needed} parameters, got {len(theta)}")
    values = dict(zip(names, theta[:len(names)]))
    values["rv_jitter"] = theta[len(names):]
    companions = []
    for index in range(n_companions):

        companion = dict(
            m2 = values[f"m2_{index}"],
            period_years = values[f"period_{index}"],
            incl = values[f"incl_{index}"],
            sqrt_e_sin_omega = values[f"sqrt_e_sin_omega_{index}"],
            sqrt_e_cos_omega = values[f"sqrt_e_cos_omega_{index}"],
            Omega = values[f"Omega_{index}"],
            t_peri_offset_years = values[f"t_peri_offset_{index}"],
        )
        companion["ecc"] = companion["sqrt_e_sin_omega"]**2 + companion["sqrt_e_cos_omega"]**2
        companion["omega"] = np.mod(np.arctan2(companion["sqrt_e_sin_omega"],
                                                companion["sqrt_e_cos_omega"]), 2.0 * np.pi)
        companions.append(companion)
    values["companions"] = companions
    # Preserve these aliases for existing one-companion analysis scripts.
    values.update(companions[0])
    return values


def theta_names(ninst, fit_gaia_al = True, fit_absolute_astrometry = False,
                fit_gaia_free_scale = False, fit_absolute_free_scale = False,
                n_companions = 1):
    names = ["m1"]
    for index in range(n_companions):

        # FITS column names are limited to 16 characters.
        if n_companions == 1:

            names += companion_theta_names(index)
        else:
            names += [f"m2_{index}", f"period_{index}", f"incl_{index}",
                      f"h_{index}", f"k_{index}", f"Omega_{index}", f"tperi_{index}"]
    names += ["parallax"]
    if fit_gaia_al or fit_absolute_astrometry:

        names += ["dra_ref", "ddec_ref", "pmra", "pmdec"]
    if fit_gaia_al:

        names += ["gaia_astrometric_jitter"]
    if fit_absolute_astrometry:

        names += ["absolute_astrometric_jitter"]
    if fit_gaia_free_scale:

        names += ["gaia_photocenter_scale"]
    if fit_absolute_free_scale:

        names += ["absolute_photocenter_scale"]
    names += [f"rv_jitter_{i}" for i in range(ninst)]
    return names


def log_prior(theta, config, ninst, fit_gaia_al = True, fit_absolute_astrometry = False,
              fit_gaia_free_scale = False, fit_absolute_free_scale = False):
    n_companions = config["system"].getint("n_companions")
    p = unpack_theta(theta, ninst, fit_gaia_al, fit_absolute_astrometry,
                     fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    priors = config["priors"]
    kind = priors.get("primary_mass_prior", "Gaussian").strip().lower()
    m1a = priors.getfloat("primary_mass_m1")
    m1b = priors.getfloat("primary_mass_m2")
    if kind == "gaussian":

        if m1b <= 0 or p["m1"] <= 0:

            return -np.inf
        lp = -0.5 * ((p["m1"] - m1a) / m1b)**2
    elif kind == "loguniform":
        if not (m1a <= p["m1"] <= m1b):

            return -np.inf
        lp = -np.log(p["m1"])
    else:
        raise ValueError("primary_mass_prior must be Gaussian or LogUniform")

    previous_period = 0.0
    for companion in p["companions"]:

        if not (1e-5 <= companion["m2"] <= 1e3 and 1e-2 <= companion["period_years"] <= 1e5):

            return -np.inf
        if companion["period_years"] <= previous_period:

            # This establishes a unique inner-to-outer Jacobi ordering and
            # prevents label-swapped copies of the same additive solution.
            return -np.inf
        lp += -np.log(companion["m2"]) - np.log(companion["period_years"])
        if not (0.0 < companion["incl"] < np.pi and companion["ecc"] < 1.0 and
                0.0 <= companion["Omega"] < 2.0 * np.pi):
            return -np.inf
        lp += np.log(np.sin(companion["incl"]))
        if abs(companion["t_peri_offset_years"]) > 0.5 * companion["period_years"]:

            return -np.inf
        previous_period = companion["period_years"]

    parallax_mode = priors.get("parallax_prior", "GaiaWindow").strip().lower()
    if parallax_mode == "gaiawindow":

        center = priors.getfloat("catalog_parallax_mas")
        sigma = priors.getfloat("catalog_parallax_error_mas")
        nsigma = priors.getfloat("parallax_nsigma")
        low, high = center - nsigma * sigma, center + nsigma * sigma
    elif parallax_mode == "uniform":
        low, high = priors.getfloat("parallax_m1"), priors.getfloat("parallax_m2")
    elif parallax_mode in ("gaiagaussian", "cataloggaussian"):
        center = priors.getfloat("catalog_parallax_mas")
        sigma = priors.getfloat("catalog_parallax_error_mas")
        if sigma <= 0:

            return -np.inf
        low, high = 0.0, np.inf
        lp += -0.5 * ((p["parallax"] - center) / sigma)**2
    else:
        raise ValueError(
            "parallax_prior must be GaiaWindow, GaiaGaussian, CatalogGaussian, or Uniform")
    if not (max(0.0, low) < p["parallax"] < high):

        return -np.inf
    if fit_gaia_al or fit_absolute_astrometry:

        jitter_min, jitter_max = astrometric_jitter_bounds(priors)
    if fit_gaia_al:

        if not (jitter_min <= p["gaia_astrometric_jitter"] <= jitter_max):

            return -np.inf
        lp -= np.log(p["gaia_astrometric_jitter"])
    if fit_absolute_astrometry:

        if not (jitter_min <= p["absolute_astrometric_jitter"] <= jitter_max):

            return -np.inf
        lp -= np.log(p["absolute_astrometric_jitter"])
    if fit_gaia_free_scale:

        low, high = free_scale_bounds(config["gaia"])
        if not low <= p["gaia_photocenter_scale"] <= high:

            return -np.inf
    if fit_absolute_free_scale:

        low, high = free_scale_bounds(config["absolute_astrometry"])
        if not low <= p["absolute_photocenter_scale"] <= high:

            return -np.inf
    if np.any((p["rv_jitter"] < 0.01) | (p["rv_jitter"] > 1000.0)):

        return -np.inf
    lp -= np.sum(np.log(p["rv_jitter"]))
    return lp


def rv_loglike(rv, model_rv, jitter):
    """RV likelihood with each instrument zero point marginalized analytically."""

    loglike = 0.0
    zero_points = np.empty(rv["ninst"])
    for inst in range(rv["ninst"]):

        take = rv["inst"] == inst
        variance = rv["rv_err_mps"][take]**2 + jitter[inst]**2
        residual = rv["rv_mps"][take] - model_rv[take]
        weights = 1.0 / variance
        zp = np.sum(weights * residual) / np.sum(weights)
        zero_points[inst] = zp
        loglike += -0.5 * (np.sum((residual - zp)**2 / variance + np.log(2.0 * np.pi * variance)) +
                           np.log(np.sum(weights)) - np.log(2.0 * np.pi))
    return loglike, zero_points


def log_probability(theta, config, astrometry, rv, relative_astrometry = None,
                    absolute_astrometry = None):
    ninst = rv["ninst"]
    n_companions = config["system"].getint("n_companions")
    fit_gaia_al = astrometry is not None
    fit_absolute_astrometry = absolute_astrometry is not None
    fit_gaia_free_scale = (fit_gaia_al and
                           astrometric_orbit_uses_free_scale(config["gaia"]))
    fit_absolute_free_scale = (fit_absolute_astrometry and
                               astrometric_orbit_uses_free_scale(config["absolute_astrometry"]))
    lp = log_prior(theta, config, ninst, fit_gaia_al, fit_absolute_astrometry,
                   fit_gaia_free_scale, fit_absolute_free_scale)
    if not np.isfinite(lp):

        return (-np.inf, *np.full(ninst, np.nan))
    p = unpack_theta(theta, ninst, fit_gaia_al, fit_absolute_astrometry,
                     fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    tref = config["system"].getfloat("reference_epoch_jd")
    t_peri = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                       for companion in p["companions"]])
    ll_ast = 0.0
    if fit_gaia_al:

        dra_orb, ddec_orb = astrometric_orbit(
            astrometry["time_jd"], p, t_peri, config["gaia"],
            scale_parameter = "gaia_photocenter_scale")
        dt = (astrometry["time_jd"] - tref) / DAYS_PER_YEAR
        model_al = ((p["dra_ref"] + p["pmra"] * dt + dra_orb) * np.sin(astrometry["scan_rad"]) +
                    (p["ddec_ref"] + p["pmdec"] * dt + ddec_orb) * np.cos(astrometry["scan_rad"]) +
                    p["parallax"] * astrometry["parallax_factor_al"])
        residual = astrometry["al_mas"] - model_al
        formal_error = (gaia_epoch_uncertainty_scale(config["gaia"])
                        * astrometry["al_err_mas"])
        variance = formal_error**2 + p["gaia_astrometric_jitter"]**2
        ll_ast = -0.5 * np.sum(residual**2 / variance + np.log(2.0 * np.pi * variance))

    absolute_config = config["absolute_astrometry"] if fit_absolute_astrometry else None
    ll_absolute = absolute_astrometry_loglike(absolute_astrometry, p, t_peri, absolute_config, tref)

    ll_rv, zero_points = 0.0, np.empty(0)
    if ninst:

        _, _, model_rv = system_primary_orbit(rv["time_jd"], p, t_peri)
        ll_rv, zero_points = rv_loglike(rv, model_rv, p["rv_jitter"])
    ll_relative = relative_astrometry_loglike(relative_astrometry, p, t_peri)
    # emcee wants each blob as its own return item, rather than one tuple.
    total = lp + ll_ast + ll_rv + ll_relative + ll_absolute
    return (total, *zero_points) if ninst else total
