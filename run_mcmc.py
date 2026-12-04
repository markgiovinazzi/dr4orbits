#!/usr/bin/env python3

"""Run an orbit fit to Gaia AL, RV, and/or relative astrometry."""
from pathlib import Path
from multiprocessing import Pool
from astropy.io import fits
from orbit_model import (DAYS_PER_YEAR, absolute_astrometry_model, astrometric_orbit,
                         astrometric_jitter_bounds, astrometric_orbit_uses_free_scale,
                         config_value_or_none,
                         companion_start, core_parameter_count,
                         gaia_epoch_uncertainty_scale, gaia_input_warnings,
                         gaia_residual_diagnostics,
                         load_absolute_astrometry, load_epoch_astrometry,
                         load_relative_astrometry, load_rv_file, log_probability,
                         read_ini, rv_loglike, theta_names, unpack_theta)
import argparse
import shutil
import emcee
import numpy as np


def initialization_pairs(config, name, count = 1):
    """Return explicit ``median, sigma`` walker-ball starts.

    A multi-companion orbital value is a semicolon-separated sequence in
    inner-to-outer order, e.g. ``1.0, 0.02; 5.0, 0.05``. Every other active
    coordinate has exactly one pair. ``None`` remains the explicit inactive
    sentinel; there are no silent defaults.
    """
    value = config["initialization"].get(name)
    if value is None:
        raise ValueError(f"[initialization] is missing required option {name!r}")
    if value.strip().lower() == "none":
        return None
    entries = [entry.strip() for entry in value.split(";")]
    if len(entries) != count:
        raise ValueError(
            f"[initialization] {name} needs {count} 'median, sigma' pair(s), in inner-to-outer order")
    pairs = []
    for entry in entries:
        parts = [part.strip() for part in entry.split(",")]
        if len(parts) != 2:
            raise ValueError(f"[initialization] {name} must be written as 'median, sigma' or None")
        try:
            median, sigma = map(float, parts)
        except ValueError as exc:
            raise ValueError(f"[initialization] {name} must contain two numeric values") from exc
        if not np.isfinite(median) or not np.isfinite(sigma) or sigma < 0:
            raise ValueError(f"[initialization] {name} needs a finite median and non-negative sigma")
        pairs.append((median, sigma))
    return pairs


def initial_theta(config, rv, fit_gaia_al, fit_absolute_astrometry, n_companions,
                  fit_gaia_free_scale = False, fit_absolute_free_scale = False):
    """Turn editable ``median, sigma`` starts into the sampler vector."""

    def median(name):

        pairs = initialization_pairs(config, name, 1)
        if pairs is None:

            raise ValueError(f"[initialization] {name} is None but this parameter is active")
        return pairs[0][0]

    def orbital_medians(name):

        pairs = initialization_pairs(config, name, n_companions)
        if pairs is None:

            raise ValueError(f"[initialization] {name} is None but this parameter is active")
        return [pair[0] for pair in pairs]

    # h and k are entered directly so the editable configuration matches the
    # sampled parameterization, rather than hiding a conversion from e, omega.
    theta = [median("m1")]
    orbital = {name: orbital_medians(name) for name in (
        "m2", "period_years", "incl_deg", "sqrt_e_sin_omega",
        "sqrt_e_cos_omega", "longitude_of_node_deg", "t_peri_offset_years")}
    if any(later <= earlier for earlier, later in zip(
            orbital["period_years"], orbital["period_years"][1:])):
        raise ValueError(
            "[initialization] period_years must be strictly inner-to-outer (increasing) "
            "when n_companions > 1")
    for index in range(n_companions):

        theta += [orbital["m2"][index], orbital["period_years"][index],
                  np.deg2rad(orbital["incl_deg"][index]),
                  orbital["sqrt_e_sin_omega"][index], orbital["sqrt_e_cos_omega"][index],
                  np.deg2rad(orbital["longitude_of_node_deg"][index]),
                  orbital["t_peri_offset_years"][index]]
    theta += [median("parallax_mas")]
    if fit_gaia_al or fit_absolute_astrometry:

        theta += [
            median("dra_ref_mas"),
            median("ddec_ref_mas"),
            median("pmra_masyr"),
            median("pmdec_masyr")
        ]
    if fit_gaia_al:

        theta += [median("gaia_astrometric_jitter_mas")]
    if fit_absolute_astrometry:

        theta += [median("absolute_astrometric_jitter_mas")]
    if fit_gaia_free_scale:

        theta += [median("gaia_photocenter_scale")]
    if fit_absolute_free_scale:

        theta += [median("absolute_photocenter_scale")]
    if rv["ninst"]:

        theta += [median("rv_jitter_mps")] * rv["ninst"]
    return np.asarray(theta)


def initialization_sigmas(config, ninst, fit_gaia_al, fit_absolute_astrometry, n_companions,
                          fit_gaia_free_scale = False, fit_absolute_free_scale = False):
    """Read the Gaussian walker-ball width for each sampled coordinate."""
    def sigma(name):

        pairs = initialization_pairs(config, name, 1)
        if pairs is None:

            raise ValueError(f"[initialization] {name} is None but this parameter is active")
        return pairs[0][1]

    def orbital_sigmas(name):

        pairs = initialization_pairs(config, name, n_companions)
        if pairs is None:

            raise ValueError(f"[initialization] {name} is None but this parameter is active")
        return [pair[1] for pair in pairs]

    values = [sigma("m1")]
    orbital = {name: orbital_sigmas(name) for name in (
        "m2", "period_years", "incl_deg", "sqrt_e_sin_omega",
        "sqrt_e_cos_omega", "longitude_of_node_deg", "t_peri_offset_years")}
    for index in range(n_companions):

        values += [orbital["m2"][index], orbital["period_years"][index],
                   np.deg2rad(orbital["incl_deg"][index]),
                   orbital["sqrt_e_sin_omega"][index], orbital["sqrt_e_cos_omega"][index],
                   np.deg2rad(orbital["longitude_of_node_deg"][index]),
                   orbital["t_peri_offset_years"][index]]
    values += [sigma("parallax_mas")]
    if fit_gaia_al or fit_absolute_astrometry:

        values += [
            sigma("dra_ref_mas"), sigma("ddec_ref_mas"),
            sigma("pmra_masyr"), sigma("pmdec_masyr")
        ]
    if fit_gaia_al:

        values += [sigma("gaia_astrometric_jitter_mas")]
    if fit_absolute_astrometry:

        values += [sigma("absolute_astrometric_jitter_mas")]
    if fit_gaia_free_scale:

        values += [sigma("gaia_photocenter_scale")]
    if fit_absolute_free_scale:

        values += [sigma("absolute_photocenter_scale")]
    if ninst:

        values += [sigma("rv_jitter_mps")] * ninst
    values = np.asarray(values)
    if np.any(values < 0):

        raise ValueError("All [initialization] Gaussian widths must be non-negative.")
    return values


def start_walkers(theta, config, nwalkers, rng, fit_gaia_al, fit_absolute_astrometry,
                  n_companions, fit_gaia_free_scale = False, fit_absolute_free_scale = False):
    """Draw the requested Gaussian ball around the user-supplied start point."""
    core_count = core_parameter_count(n_companions)
    n_non_rv = core_count + (4 if fit_gaia_al or fit_absolute_astrometry else 0)
    n_non_rv += (int(fit_gaia_al) + int(fit_absolute_astrometry) +
                 int(fit_gaia_free_scale) + int(fit_absolute_free_scale))
    widths = initialization_sigmas(config, len(theta) - n_non_rv, fit_gaia_al,
                                   fit_absolute_astrometry, n_companions, fit_gaia_free_scale,
                                   fit_absolute_free_scale)
    p0 = theta + rng.normal(0.0, widths, size = (nwalkers, len(theta)))
    # Physical positive quantities use their requested Gaussian, truncated at
    # the boundary rather than leaving an occasional invalid initial walker.
    lower_bounds = {0: 0.0, core_count - 1: 0.0}
    for index in range(n_companions):

        start = companion_start(index)
        lower_bounds[start] = 0.0
        lower_bounds[start + 1] = 0.0
    jitter_index = core_count + 4 if fit_gaia_al or fit_absolute_astrometry else None
    if fit_gaia_al or fit_absolute_astrometry:

        astrometric_jitter_min, _ = astrometric_jitter_bounds(config["priors"])
    if fit_gaia_al:

        lower_bounds[jitter_index] = astrometric_jitter_min
        jitter_index += 1
    if fit_absolute_astrometry:

        lower_bounds[jitter_index] = astrometric_jitter_min
    lower_bounds.update({index: 0.01 for index in range(n_non_rv, len(theta))})
    for index, lower in lower_bounds.items():

        if not np.isfinite(theta[index]) or theta[index] <= lower:

            raise ValueError(
                f"Initial median for sampled parameter {index} must exceed {lower}; got {theta[index]}")
        bad = p0[:, index] <= lower
        if np.any(bad) and widths[index] == 0:

            raise ValueError(
                f"Initial width for sampled parameter {index} is zero but does not keep all walkers valid")
        while np.any(bad):

            p0[bad, index] = theta[index] + rng.normal(0.0, widths[index], np.sum(bad))
            bad = p0[:, index] <= lower
    # The node has a finite prior interval; wrapping avoids rejecting walkers
    # just because the Gaussian walker ball crosses 0 or 2pi.
    for index in range(n_companions):

        p0[:, companion_start(index) + 5] = np.mod(
            p0[:, companion_start(index) + 5], 2.0 * np.pi)
    return p0


def initialize_linear_astrometry(p0, config, astrometry, absolute_astrometry, ninst, rng,
                                n_companions, fit_gaia_free_scale = False,
                                fit_absolute_free_scale = False):
    """Set initial Gaia position and proper-motion values for each walker.

    For its trial orbit and parallax, subtract those two contributions from
    the AL measurements, then solve the remaining four linear parameters by
    weighted least squares. This only sets the initial walker positions; the
    MCMC still samples dra_ref, ddec_ref, pmra, and pmdec independently.
    It is especially important for high-proper-motion targets whose supplied
    initial guesses may be zero.
    """
    tref = config["system"].getfloat("reference_epoch_jd")
    fit_gaia_al = astrometry is not None
    fit_absolute_astrometry = absolute_astrometry is not None
    fit_gaia_free_scale = (fit_gaia_al and
                           astrometric_orbit_uses_free_scale(config["gaia"]))
    fit_absolute_free_scale = (fit_absolute_astrometry and
                               astrometric_orbit_uses_free_scale(config["absolute_astrometry"]))

    for theta in p0:

        p = unpack_theta(theta, ninst, fit_gaia_al, fit_absolute_astrometry,
                         fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
        t_peri = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                           for companion in p["companions"]])
        weighted_design_rows, weighted_data_rows = [], []
        if fit_gaia_al:

            dt = (astrometry["time_jd"] - tref) / DAYS_PER_YEAR
            sin_scan = np.sin(astrometry["scan_rad"])
            cos_scan = np.cos(astrometry["scan_rad"])
            dra_orb, ddec_orb = astrometric_orbit(
                astrometry["time_jd"], p, t_peri, config["gaia"],
                scale_parameter = "gaia_photocenter_scale")
            design = np.column_stack((sin_scan, cos_scan, dt * sin_scan, dt * cos_scan))
            data = (astrometry["al_mas"] - p["parallax"] * astrometry["parallax_factor_al"] -
                    dra_orb * sin_scan - ddec_orb * cos_scan)
            formal_error = (gaia_epoch_uncertainty_scale(config["gaia"])
                            * astrometry["al_err_mas"])
            sigma = np.hypot(formal_error, p["gaia_astrometric_jitter"])
            weighted_design_rows.append(design / sigma[:, None])
            weighted_data_rows.append(data / sigma)
        if fit_absolute_astrometry:

            dt = (absolute_astrometry["time_jd"] - tref) / DAYS_PER_YEAR
            dra_model, ddec_model = absolute_astrometry_model(
                absolute_astrometry, p, t_peri, config["absolute_astrometry"], tref)
            # Remove the current zeroed linear terms, leaving only parallax and photocenter motion.
            dra_base = dra_model - p["dra_ref"] - p["pmra"] * dt
            ddec_base = ddec_model - p["ddec_ref"] - p["pmdec"] * dt
            # Whiten each RA/Dec pair by its full measurement covariance. This
            # mirrors the absolute-astrometry likelihood, including a supplied
            # RA/Dec correlation and the independent fitted jitter variance.
            for index, epoch_dt in enumerate(dt):

                design = np.array(((1.0, 0.0, epoch_dt, 0.0),
                                   (0.0, 1.0, 0.0, epoch_dt)))
                data = np.array((absolute_astrometry["dra_mas"][index] - dra_base[index],
                                 absolute_astrometry["ddec_mas"][index] - ddec_base[index]))
                ra_error = absolute_astrometry["ra_err_mas"][index]
                dec_error = absolute_astrometry["dec_err_mas"][index]
                covariance = np.array(
                    ((ra_error**2 + p["absolute_astrometric_jitter"]**2,
                      absolute_astrometry["ra_dec_corr"][index] * ra_error * dec_error),
                     (absolute_astrometry["ra_dec_corr"][index] * ra_error * dec_error,
                      dec_error**2 + p["absolute_astrometric_jitter"]**2)))
                cholesky = np.linalg.cholesky(covariance)
                weighted_design_rows.append(np.linalg.solve(cholesky, design))
                weighted_data_rows.append(np.linalg.solve(cholesky, data))
        weighted_design = np.vstack(weighted_design_rows)
        weighted_data = np.concatenate(weighted_data_rows)
        linear_start = core_parameter_count(n_companions)
        theta[linear_start:linear_start + 4] = np.linalg.lstsq(
            weighted_design, weighted_data, rcond = None)[0]
    # Apply the requested scatter after finding the weighted-LS centres.
    linear_widths = initialization_sigmas(
        config, ninst, fit_gaia_al, fit_absolute_astrometry, n_companions,
        fit_gaia_free_scale, fit_absolute_free_scale)
    linear_start = core_parameter_count(n_companions)
    linear_widths = linear_widths[linear_start:linear_start + 4]
    p0[:, linear_start:linear_start + 4] += rng.normal(0.0, linear_widths, size = (len(p0), 4))
    return p0


def write_fits(path, chain, log_prob, blobs, config_path, config, astrometry, rv,
               relative_astrometry, absolute_astrometry, fit_gaia_free_scale = False,
               fit_absolute_free_scale = False, raw_nsteps = None,
               storage_thin = 1, n_companions = 1):
    """Write an Orvara-like chain file: one row per walker, vectors over steps."""
    # emcee returns (step, walker, parameter); FITS rows are walkers.
    chain = np.transpose(chain, (1, 0, 2))
    log_prob = log_prob.T
    if rv["ninst"]:

        blobs = blobs.transpose()
    nwalkers, nsteps, _ = chain.shape
    fit_gaia_al = astrometry is not None
    fit_absolute_astrometry = absolute_astrometry is not None
    names = theta_names(rv["ninst"], fit_gaia_al, fit_absolute_astrometry,
                        fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    units = ["Msun"]
    units += [unit for _ in range(n_companions)
              for unit in ("Msun", "yr", "rad", "", "", "rad", "yr")]
    units += ["mas"]
    if fit_gaia_al or fit_absolute_astrometry:

        units += ["mas", "mas", "mas/yr", "mas/yr"]
    if fit_gaia_al:

        units += ["mas"]
    if fit_absolute_astrometry:

        units += ["mas"]
    if fit_gaia_free_scale:

        units += [""]
    if fit_absolute_free_scale:

        units += [""]
    units += ["m/s"] * rv["ninst"]
    columns = [
        fits.Column(name = name.upper()[:16],
                    format = f"{nsteps}D",
                    array = chain[:, :, i],
                    unit = unit) for i, (name, unit) in enumerate(zip(names, units))
    ]
    columns.append(fits.Column(name = "LNP", format = f"{nsteps}D", array = log_prob))
    # Derived values make the FITS table easier to inspect without hiding
    # the actual sampled h,k coordinates used by the MCMC.
    interior_mass = chain[:, :, 0]
    for index in range(n_companions):

        start = companion_start(index)
        m2, period = chain[:, :, start], chain[:, :, start + 1]
        h, k = chain[:, :, start + 3], chain[:, :, start + 4]
        ecc = h**2 + k**2
        omega = np.mod(np.arctan2(h, k), 2.0 * np.pi)
        a_rel = ((interior_mass + m2) * period**2)**(1.0 / 3.0)
        a_primary = a_rel * m2 / (interior_mass + m2)
        for name, values, unit in ((f"ECC_{index}", ecc, ""),
                                   (f"ARGPERI_{index}", omega, "rad"),
                                   (f"A_REL_{index}", a_rel, "AU"),
                                   (f"A_PRIMARY_{index}", a_primary, "AU")):
            columns.append(fits.Column(name = name, format = f"{nsteps}D", array = values, unit = unit))
        interior_mass = interior_mass + m2
    for inst in range(rv["ninst"]):

        columns.append(
            fits.Column(name = f"RV_ZP_{inst}",
                        format = f"{nsteps}D",
                        array = blobs[f"rv_zp_{inst}"],
                        unit = "m/s"))
    table = fits.BinTableHDU.from_columns(columns, name = "CHAIN")
    header = fits.PrimaryHDU().header
    header["CODE"] = ("simple-gaia-dr4-orbit", "Code identifier")
    header["NWALKERS"] = nwalkers
    header["NSTEPS"] = (nsteps, "Stored steps per walker")
    header["RAWSTEPS"] = (raw_nsteps or nsteps, "Raw MCMC steps per walker")
    header["STORTHIN"] = (storage_thin, "Raw-step interval between stored draws")
    header["NINST"] = rv["ninst"]
    header["NCOMP"] = n_companions
    header["N_AL"] = 0 if astrometry is None else len(astrometry["time_jd"])
    header["N_REL"] = 0 if relative_astrometry is None else len(relative_astrometry["time_jd"])
    header["N_ABS"] = 0 if absolute_astrometry is None else len(absolute_astrometry["time_jd"])
    header["NODECONV"] = ("NORTH_EAST_V2", "Omega is measured eastward from North")
    header["REFEPOCH"] = config["system"].getfloat("reference_epoch_jd")
    source_id = config_value_or_none(config["gaia"], "source_id") if config.has_section("gaia") else None
    if fit_gaia_al and source_id is not None:

        header["SOURCEID"] = source_id
    header.add_history("Full configuration is copied next to this FITS file.")
    header.add_history(f"Config used: {Path(config_path).name}")
    fits.HDUList([fits.PrimaryHDU(header = header), table]).writeto(path, overwrite = True)


def next_output_paths(config_path):
    """Return a new chain path and matching configuration snapshot path."""

    outdir = Path("results") / config_path.stem
    outdir.mkdir(parents = True, exist_ok = True)
    index = 0
    while True:

        stem = f"{config_path.stem}_chains_{index:03d}"
        chain_path = outdir / f"{stem}.fits"
        config_snapshot = outdir / f"{stem}.ini"
        if not chain_path.exists() and not config_snapshot.exists():

            return chain_path, config_snapshot
        index += 1


def write_gaia_diagnostics(chain_path, diagnostics, input_warnings, residual_warnings):
    """Write a compact Gaia AL data and residual summary beside a chain file."""

    path = chain_path.with_name(f"{chain_path.stem}_gaia_diagnostics.txt")
    with path.open("w") as handle:

        handle.write("# Gaia AL input and best-fit residual diagnostics\n")
        for name, value in diagnostics.items():

            handle.write(f"{name} = {value}\n")
        if input_warnings:

            handle.write("\n# Input warnings\n")
            for warning in input_warnings:

                handle.write(f"- {warning}\n")
        if residual_warnings:

            handle.write("\n# Residual warnings\n")
            for warning in residual_warnings:

                handle.write(f"- {warning}\n")
    print(f"Wrote {path}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("config", help = "Path to the small .ini run configuration")
    parser.add_argument("--steps", type = int, help = "Override mcmc_nsteps")
    parser.add_argument("--walkers", type = int, help = "Override mcmc_nwalkers")
    parser.add_argument("--seed", type = int, default = 12)
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    config = read_ini(config_path)
    n_companions = config["system"].getint("n_companions")
    if n_companions < 1:

        raise ValueError("n_companions must be at least one")

    astrometry = load_epoch_astrometry(config)
    gaia_error_scale = gaia_epoch_uncertainty_scale(config["gaia"])
    input_warnings = (gaia_input_warnings(astrometry, gaia_error_scale)
                      if astrometry is not None else [])
    for warning in input_warnings:

        print(f"Gaia input warning: {warning}")
    rv_path = config_value_or_none(config["files"], "rv_file")
    rv = (load_rv_file(rv_path) if rv_path else
          dict(time_jd = np.empty(0), rv_mps = np.empty(0), rv_err_mps = np.empty(0),
               inst = np.empty(0, dtype = int), ninst = 0))
    relative_path = config_value_or_none(config["files"], "relative_astrometry_file")
    relative_astrometry = (load_relative_astrometry(relative_path, n_companions)
                           if relative_path else None)
    absolute_path = config_value_or_none(config["files"], "absolute_astrometry_file")
    absolute_astrometry = (load_absolute_astrometry(absolute_path, config["absolute_astrometry"])
                           if absolute_path else None)
    if relative_astrometry is not None:

        print(f"Loaded {len(relative_astrometry['time_jd'])} relative-astrometry measurements.")
    if absolute_astrometry is not None:

        print(f"Loaded {len(absolute_astrometry['time_jd'])} absolute-astrometry measurements.")
    fit_gaia_al = astrometry is not None
    fit_absolute_astrometry = absolute_astrometry is not None
    fit_gaia_free_scale = (fit_gaia_al and
                           astrometric_orbit_uses_free_scale(config["gaia"]))
    fit_absolute_free_scale = (fit_absolute_astrometry and
                               astrometric_orbit_uses_free_scale(config["absolute_astrometry"]))
    if (astrometry is None and relative_astrometry is None and absolute_astrometry is None and
            not rv["ninst"]):
        raise ValueError(
            "Configure at least one of Gaia AL, RV, relative astrometry, or absolute astrometry")
    if astrometry is None and rv["ninst"]:

        print(
            f"Loaded {len(rv['time_jd'])} RVs from {rv['ninst']} instrument(s); Gaia AL disabled.")
    elif astrometry is None:
        print("No RV or Gaia AL data loaded; using relative and/or absolute astrometry.")
    else:
        print(
            f"Loaded {len(astrometry['time_jd'])} Gaia AL CCD measurements and {len(rv['time_jd'])} RVs from {rv['ninst']} instrument(s)."
        )
    theta0 = initial_theta(config, rv, fit_gaia_al, fit_absolute_astrometry, n_companions,
                           fit_gaia_free_scale, fit_absolute_free_scale)
    nwalkers = args.walkers or config["mcmc"].getint("mcmc_nwalkers")
    nsteps = args.steps or config["mcmc"].getint("mcmc_nsteps")
    nprocesses = config["mcmc"].getint("mcmc_processes")
    # Save every ``mcmc_thin`` raw steps.
    storage_thin = config["mcmc"].getint("mcmc_thin")
    if nwalkers < 2 * len(theta0):

        raise ValueError(f"Need at least {2 * len(theta0)} walkers for {len(theta0)} parameters")
    if storage_thin < 1:

        raise ValueError("mcmc_thin must be at least one")
    if nprocesses < 1:

        raise ValueError("mcmc_processes must be at least one")
    if nprocesses > nwalkers:

        raise ValueError("mcmc_processes must not exceed the number of walkers")
    rng = np.random.default_rng(args.seed)
    p0 = start_walkers(theta0, config, nwalkers, rng, fit_gaia_al, fit_absolute_astrometry,
                       n_companions, fit_gaia_free_scale, fit_absolute_free_scale)
    if fit_gaia_al or fit_absolute_astrometry:

        p0 = initialize_linear_astrometry(
            p0, config, astrometry, absolute_astrometry, rv["ninst"], rng,
            n_companions, fit_gaia_free_scale, fit_absolute_free_scale)
    initial_evaluations = [log_probability(theta, config, astrometry, rv, relative_astrometry,
                                           absolute_astrometry) for theta in p0]
    initial_log_prob = np.asarray([
        value[0] if rv["ninst"] else value for value in initial_evaluations])
    if not np.isfinite(initial_log_prob).all():

        bad = int(np.count_nonzero(~np.isfinite(initial_log_prob)))
        raise ValueError(
            f"{bad} initial walker(s) have non-finite posterior probability; "
            "adjust [initialization] medians or widths before sampling")
    blob_dtype = [(f"rv_zp_{inst}", float) for inst in range(rv["ninst"])] or None
    pool = Pool(processes = nprocesses) if nprocesses > 1 else None
    if nprocesses > 1:

        print(f"Sampling with {nprocesses} worker processes.")
    try:

        sampler = emcee.EnsembleSampler(nwalkers,
                                        len(theta0),
                                        log_probability,
                                        args = (config, astrometry, rv, relative_astrometry,
                                                absolute_astrometry),
                                        blobs_dtype = blob_dtype,
                                        pool = pool)
        if storage_thin == 1:

            sampler.run_mcmc(p0, nsteps, progress = True)
            chain = sampler.get_chain()
            log_prob = sampler.get_log_prob()
            blobs = sampler.get_blobs() if rv["ninst"] else None
        else:
            # Keep only the requested storage cadence for long runs.
            stored_chain, stored_log_prob, stored_blobs = [], [], []
            for step, state in enumerate(
                    sampler.sample(p0, iterations = nsteps, progress = True, store = False), start = 1):
                if (step - 1) % storage_thin == 0:

                    stored_chain.append(state.coords.copy())
                    stored_log_prob.append(state.log_prob.copy())
                    if rv["ninst"]:

                        stored_blobs.append(state.blobs.copy())
            chain = np.asarray(stored_chain)
            log_prob = np.asarray(stored_log_prob)
            blobs = np.asarray(stored_blobs) if rv["ninst"] else None
    except BaseException:

        if pool is not None:

            pool.terminate()
        raise
    else:

        if pool is not None:

            pool.close()
    finally:

        if pool is not None:

            pool.join()

    output, config_snapshot = next_output_paths(config_path)
    write_fits(output, chain, log_prob, blobs,
               config_path, config, astrometry, rv, relative_astrometry, absolute_astrometry,
               fit_gaia_free_scale, fit_absolute_free_scale, raw_nsteps = nsteps,
               storage_thin = storage_thin, n_companions = n_companions)
    shutil.copy2(config_path, config_snapshot)
    if fit_gaia_al:

        best_step, best_walker = np.unravel_index(np.nanargmax(log_prob), log_prob.shape)
        best = chain[best_step, best_walker]
        best_parameters = unpack_theta(
            best, rv["ninst"], fit_gaia_al, fit_absolute_astrometry,
            fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
        tref = config["system"].getfloat("reference_epoch_jd")
        t_peri = np.array([
            tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
            for companion in best_parameters["companions"]
        ])
        dra, ddec = astrometric_orbit(
            astrometry["time_jd"], best_parameters, t_peri, config["gaia"],
            scale_parameter = "gaia_photocenter_scale")
        dt = (astrometry["time_jd"] - tref) / DAYS_PER_YEAR
        model_al = (
            (best_parameters["dra_ref"] + best_parameters["pmra"] * dt + dra)
            * np.sin(astrometry["scan_rad"])
            + (best_parameters["ddec_ref"] + best_parameters["pmdec"] * dt + ddec)
            * np.cos(astrometry["scan_rad"])
            + best_parameters["parallax"] * astrometry["parallax_factor_al"]
        )
        diagnostics, residual_warnings = gaia_residual_diagnostics(
            astrometry, astrometry["al_mas"] - model_al,
            best_parameters["gaia_astrometric_jitter"], gaia_error_scale)
        for warning in residual_warnings:

            print(f"Gaia residual warning: {warning}")
        write_gaia_diagnostics(output, diagnostics, input_warnings, residual_warnings)
    print(f"Wrote {output} ({len(chain)} stored draws per walker from {nsteps} raw steps)")
    if storage_thin == 1:

        print(f"Mean acceptance fraction: {np.mean(sampler.acceptance_fraction):.3f}")


if __name__ == "__main__":

    main()
