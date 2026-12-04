#!/usr/bin/env python3

"""Make diagnostic plots from a FITS chain file."""
from pathlib import Path
from astropy.coordinates import get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from astropy.timeseries import LombScargle
from orbit_model import (DAYS_PER_YEAR, absolute_astrometry_model, astrometric_orbit,
                         astrometric_orbit_uses_free_scale, config_value_or_none,
                         companion_start, core_parameter_count,
                         gaia_epoch_uncertainty_scale,
                         load_absolute_astrometry, load_epoch_astrometry,
                         load_relative_astrometry, load_rv_file, read_ini,
                         relative_astrometry_model, rv_loglike, system_primary_orbit,
                         theta_names, unpack_theta)
import argparse
import matplotlib
import numpy as np
import corner

matplotlib.use("Agg")  # plotting scripts should also work on headless machines
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})

MJUP_PER_MSUN = 1047.348644


def standardize_node_convention(samples, header, n_companions = 1):
    """Convert legacy chain nodes to the North-through-East convention.

    Chains written before ``NORTH_EAST_V2`` were evaluated with an erroneous
    extra +90-degree Thiele--Innes node rotation. Adding 90 degrees to their
    stored nodes preserves the fitted sky-plane orbit under the corrected
    forward model.
    """
    if header.get("NODECONV") != "NORTH_EAST_V2":
        for index in range(n_companions):
            node = companion_start(index) + 5
            samples[..., node] = np.mod(samples[..., node] + 0.5 * np.pi, 2.0 * np.pi)
    return samples


def free_scale_flags(config, fit_gaia_al, fit_absolute_astrometry):
    """Mirror the sampler's optional photocenter-scale parameter choices."""

    return (fit_gaia_al and astrometric_orbit_uses_free_scale(config["gaia"]),
            fit_absolute_astrometry and
            astrometric_orbit_uses_free_scale(config["absolute_astrometry"]))


def chain_column_name(table, canonical_name):
    """Find one sampled FITS column using its canonical name."""

    candidate = canonical_name.upper()[:16]
    if candidate in table.names:

        return candidate
    raise KeyError(f"Chain is missing sampled column {canonical_name!r}")


def read_chain(path, burnin, ninst, fit_gaia_al, fit_absolute_astrometry,
               fit_gaia_free_scale = False, fit_absolute_free_scale = False,
               n_companions = 1):
    """Return every post-burn-in sample stored in the chain."""
    with fits.open(path) as hdul:
        table = hdul["CHAIN"].data
        header = hdul[0].header
        sampled_names = theta_names(
            ninst, fit_gaia_al, fit_absolute_astrometry, fit_gaia_free_scale,
            fit_absolute_free_scale, n_companions)
        if burnin >= table["LNP"].shape[1]:

            raise ValueError("Burn-in is longer than the chain")
        chain = np.column_stack(
            [np.asarray(table[chain_column_name(table, name)])[:, burnin:].ravel()
             for name in sampled_names])
        logp = np.asarray(table["LNP"])[:, burnin:].ravel()
    return standardize_node_convention(chain, header, n_companions), logp


def quantile(x, q, weights = None):
    """Compute sample quantiles, matching Orvara's unweighted behavior."""

    x = np.atleast_1d(x)
    q = np.atleast_1d(q)
    if np.any(q < 0.0) or np.any(q > 1.0):

        raise ValueError("Quantiles must be between 0 and 1")
    if weights is None:

        return np.percentile(x, list(100.0 * q))

    weights = np.atleast_1d(weights)
    if len(x) != len(weights):

        raise ValueError("Dimension mismatch: len(weights) != len(x)")
    idx = np.argsort(x)
    sw = weights[idx]
    cdf = np.cumsum(sw)[:-1]
    cdf /= cdf[-1]
    cdf = np.append(0, cdf)
    return np.interp(q, cdf, x[idx]).tolist()


def parameter_metadata(ninst, fit_gaia_al, fit_absolute_astrometry,
                       fit_gaia_free_scale = False, fit_absolute_free_scale = False,
                       n_companions = 1):
    """Human-readable sampled parameter names, units, and display scales."""
    entries = [
        ("m1", r"$M_1$ [$M_\odot$]", "Msun", 1.0),
    ]
    for index in range(n_companions):

        suffix = "" if n_companions == 1 else f"_{{{index + 1}}}"
        mass_subscript = "2" if n_companions == 1 else f"2,{index + 1}"
        peri_label = (r"T_\mathrm{peri}" if n_companions == 1
                      else rf"T_{{\mathrm{{peri}},{index + 1}}}")
        entries += [
            (f"m2_{index}", rf"$M_{{{mass_subscript}}}$ [$M_\odot$]", "Msun", 1.0),
            (f"period_{index}", rf"$P{suffix}$ [yr]", "yr", 1.0),
            (f"incl_{index}", rf"$i{suffix}$ [deg]", "deg", 180.0 / np.pi),
            (f"sqrt_e_sin_omega_{index}", rf"$\sqrt{{e{suffix}}}\sin\omega{suffix}$", "", 1.0),
            (f"sqrt_e_cos_omega_{index}", rf"$\sqrt{{e{suffix}}}\cos\omega{suffix}$", "", 1.0),
            (f"Omega_{index}", rf"$\Omega{suffix}$ [deg]", "deg", 180.0 / np.pi),
            (f"t_peri_offset_{index}", rf"${peri_label}-T_\mathrm{{ref}}$ [yr]", "yr", 1.0),
        ]
    entries += [("parallax", r"$\varpi$ [mas]", "mas", 1.0)]
    if fit_gaia_al or fit_absolute_astrometry:

        entries += [
            ("dra_ref", r"$\Delta\alpha^*_\mathrm{ref}$ [mas]", "mas", 1.0),
            ("ddec_ref", r"$\Delta\delta_\mathrm{ref}$ [mas]", "mas", 1.0),
            ("pmra", r"$\mu_{\alpha^*}$ [mas yr$^{-1}$]", "mas/yr", 1.0),
            ("pmdec", r"$\mu_\delta$ [mas yr$^{-1}$]", "mas/yr", 1.0)
        ]
    if fit_gaia_al:

        entries += [("gaia_astrometric_jitter", r"Gaia AL jitter [mas]", "mas", 1.0)]
    if fit_absolute_astrometry:

        entries += [("absolute_astrometric_jitter", r"Absolute astrometry jitter [mas]", "mas", 1.0)]
    if fit_gaia_free_scale:

        entries += [("gaia_photocenter_scale", r"Gaia photocenter scale", "", 1.0)]
    if fit_absolute_free_scale:

        entries += [("absolute_photocenter_scale", r"Absolute photocenter scale", "", 1.0)]
    entries += [(f"rv_jitter_{inst}", f"RV jitter {inst} [m/s]", "m/s", 1.0)
                for inst in range(ninst)]
    return entries


def display_metadata(samples, metadata):
    """Choose companion-mass display units from the retained posterior."""

    metadata = list(metadata)
    for index, (name, label, unit, scale) in enumerate(metadata):

        if not name.startswith("m2_"):

            continue
        if np.median(samples[:, index]) * MJUP_PER_MSUN >= 100.0:

            continue
        metadata[index] = (name,
                           label.replace(r"[$M_\odot$]", r"[$M_\mathrm{Jup}$]"),
                           "Mjup",
                           MJUP_PER_MSUN)
    return metadata


def add_corner_histogram_titles(figure, values, labels):
    """Label each diagonal histogram with its central 68 percent interval."""

    ndim = values.shape[1]
    for index, (label, column) in enumerate(zip(labels, values.T)):

        q16, q50, q84 = quantile(column, [0.16, 0.5, 0.84])
        title = (rf"{label} = ${q50:.3g}^{{+{q84 - q50:.2g}}}"
                 rf"_{{-{q50 - q16:.2g}}}$")
        figure.axes[index * ndim + index].set_title(title, fontsize = 9, pad = 8)


def make_corner_plot(samples, indices, metadata, path):
    """Write one corner plot for a parameter group."""

    values = np.column_stack([samples[:, index] * metadata[index][3] for index in indices])
    labels = [metadata[index][1] for index in indices]
    figure = corner.corner(values,
                           labels = labels,
                           quantiles = [0.16, 0.5, 0.84],
                           show_titles = False,
                           plot_datapoints = False,
                           fill_contours = True,
                           levels = (0.68, 0.95),
                           hist_kwargs = {"density": True},
                           label_kwargs = {"fontsize": 14})
    add_corner_histogram_titles(figure, values, labels)
    figure.savefig(path, dpi = 180, bbox_inches = "tight")
    plt.close(figure)
    print(f"Wrote {path}")


def make_key_parameter_corner(samples, metadata, chain_path, n_companions):
    """Write a compact corner plot with the main mass and orbit parameters."""

    values = [samples[:, 0] * metadata[0][3]]
    labels = [metadata[0][1]]
    for companion_index in range(n_companions):

        start = companion_start(companion_index)
        mass_index = start
        period_index = start + 1
        incl_index = start + 2
        h_index = start + 3
        k_index = start + 4
        suffix = "" if n_companions == 1 else f"_{{{companion_index + 1}}}"
        values += [
            samples[:, mass_index] * metadata[mass_index][3],
            samples[:, period_index],
            samples[:, h_index]**2 + samples[:, k_index]**2,
            np.rad2deg(samples[:, incl_index]),
            np.rad2deg(np.mod(np.arctan2(samples[:, h_index], samples[:, k_index]),
                               2.0 * np.pi))
        ]
        labels += [
            metadata[mass_index][1],
            metadata[period_index][1],
            rf"$e{suffix}$",
            metadata[incl_index][1],
            rf"$\omega{suffix}$ [deg]"
        ]
    figure = corner.corner(np.column_stack(values),
                           labels = labels,
                           quantiles = [0.16, 0.5, 0.84],
                           show_titles = False,
                           plot_datapoints = False,
                           fill_contours = True,
                           levels = (0.68, 0.95),
                           hist_kwargs = {"density": True},
                           label_kwargs = {"fontsize": 14})
    add_corner_histogram_titles(figure, np.column_stack(values), labels)
    path = Path(chain_path).with_name(Path(chain_path).stem + "_corner_key_params.png")
    figure.savefig(path, dpi = 180, bbox_inches = "tight")
    plt.close(figure)
    print(f"Wrote {path}")


def write_posterior_summary(samples, metadata, burnin, chain_path):
    """Write medians and central 68 percent intervals for every fitted term."""

    path = Path(chain_path).with_name(Path(chain_path).stem + "_posterior_parameters.txt")
    with path.open("w", encoding = "utf-8") as handle:
        handle.write("# Posterior summary from all retained samples\n")
        handle.write(f"# Burn-in discarded: first {burnin} saved steps per walker\n")
        handle.write(f"# Retained all post-burn-in saved samples: {len(samples)}\n")
        handle.write("# Intervals use q16, q50, q84 from Orvara's quantile convention.\n")
        handle.write("# parameter unit median minus_1sigma plus_1sigma q16 q84\n")
        for index, (name, _label, unit, scale) in enumerate(metadata):

            q16, q50, q84 = quantile(samples[:, index] * scale, [0.16, 0.5, 0.84])
            handle.write(f"{name:28s} {unit or '-':8s} {q50:.10g} "
                         f"{q50 - q16:.10g} {q84 - q50:.10g} {q16:.10g} {q84:.10g}\n")
    print(f"Wrote {path}")


def make_posterior_outputs(samples, ninst, burnin, chain_path, fit_gaia_al,
                           fit_absolute_astrometry, fit_gaia_free_scale = False,
                           fit_absolute_free_scale = False, n_companions = 1):
    """Write grouped corner plots and the companion posterior-summary table."""
    metadata = display_metadata(
        samples,
        parameter_metadata(ninst, fit_gaia_al, fit_absolute_astrometry,
                           fit_gaia_free_scale, fit_absolute_free_scale, n_companions))
    stem = Path(chain_path).with_suffix("")
    fit_sky_astrometry = fit_gaia_al or fit_absolute_astrometry
    orbital_count = core_parameter_count(n_companions) - int(fit_sky_astrometry)
    make_corner_plot(samples, list(range(orbital_count)), metadata,
                     stem.with_name(stem.name + "_corner_orbital.png"))
    if fit_sky_astrometry:

        astrometry_start = core_parameter_count(n_companions) - 1
        make_corner_plot(samples, list(range(astrometry_start, astrometry_start + 5)), metadata,
                         stem.with_name(stem.name + "_corner_astrometric.png"))
    nuisance_start = (core_parameter_count(n_companions) + 4 if fit_sky_astrometry
                      else core_parameter_count(n_companions))
    nuisance_indices = list(range(nuisance_start, len(metadata)))
    if nuisance_indices:

        make_corner_plot(samples, nuisance_indices, metadata,
                         stem.with_name(stem.name + "_corner_nuisance.png"))
    make_key_parameter_corner(samples, metadata, chain_path, n_companions)
    write_posterior_summary(samples, metadata, burnin, chain_path)


def read_trace(path, ninst, fit_gaia_al, fit_absolute_astrometry,
               fit_gaia_free_scale = False, fit_absolute_free_scale = False,
               n_companions = 1):
    """Return unflattened sampled traces and ln-probability: walker x step."""
    sampled_names = theta_names(
        ninst, fit_gaia_al, fit_absolute_astrometry, fit_gaia_free_scale,
        fit_absolute_free_scale, n_companions)
    with fits.open(path) as hdul:
        table = hdul["CHAIN"].data
        header = hdul[0].header
        trace = np.stack([np.asarray(table[chain_column_name(table, name)])
                          for name in sampled_names], axis = -1)
        logp = np.asarray(table["LNP"])
        storage_thin = int(header.get("STORTHIN", 1))
    return standardize_node_convention(trace, header, n_companions), logp, sampled_names, storage_thin


def make_trace_plots(trace, logp, names, burnin, chain_path, storage_thin = 1):
    """Write parameter-vs-step and dedicated ln-probability diagnostics."""

    nwalkers, nsteps, ndim = trace.shape
    steps = np.arange(nsteps)
    step_label = ("MCMC step" if storage_thin == 1 else
                  f"stored MCMC step (every {storage_thin} raw steps)")
    labels = [name.lower().replace("_0", "") for name in names]
    ncols = 2
    nrows = int(np.ceil(ndim / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize = (14, 2.25 * nrows), sharex = True)
    axes = np.ravel(axes)
    for index, ax in enumerate(axes):

        if index >= ndim:

            ax.set_visible(False)
            continue
        ax.plot(steps, trace[:, :, index].T, color = "C0", alpha = 0.18, lw = 0.55)
        if burnin:

            ax.axvline(burnin, color = "C3", ls = "--", lw = 1)
        ax.set_ylabel(labels[index])
        ax.grid(alpha = 0.25)
    for ax in axes[-ncols:]:

        if ax.get_visible():

            ax.set_xlabel(step_label)
    fig.tight_layout()
    parameter_path = Path(chain_path).with_name(Path(chain_path).stem + "_traces.png")
    fig.savefig(parameter_path, dpi = 180)
    plt.close(fig)

    # Show the full trace and a post-burn-in view.
    fig, axes = plt.subplots(2, 1, figsize = (10, 8), sharex = False)
    for ax in axes:

        ax.plot(steps, logp.T, color = "C0", alpha = 0.20, lw = 0.65)
        ax.plot(steps,
                np.nanmax(logp, axis = 0),
                color = "black",
                lw = 1.6,
                label = "maximum across walkers")
        if burnin:

            ax.axvline(burnin, color = "C3", ls = "--", lw = 1, label = "requested burn-in")
        ax.set_ylabel("ln probability")
        ax.grid(alpha = 0.25)
    zoom_start = min(max(int(burnin or 0), 0), nsteps - 1)
    # The zoom panel shows the best walker at each step.
    axes[1].cla()
    max_logp = np.nanmax(logp, axis = 0)
    axes[1].plot(steps[zoom_start:],
                 max_logp[zoom_start:],
                 color = "black",
                 lw = 1.4,
                 label = "maximum across walkers")
    if burnin:

        axes[1].axvline(burnin, color = "C3", ls = "--", lw = 1, label = "requested burn-in")
    axes[1].set_xlim(zoom_start, nsteps - 1)
    axes[1].set_ylabel("ln probability")
    axes[1].grid(alpha = 0.25)
    axes[1].legend()
    axes[1].set_xlabel(step_label)
    axes[0].legend()
    fig.tight_layout()
    logp_path = Path(chain_path).with_name(Path(chain_path).stem + "_lnp_trace.png")
    fig.savefig(logp_path, dpi = 180)
    plt.close(fig)
    print(f"Wrote {parameter_path}")
    print(f"Wrote {logp_path}")


def make_sky_orbit_plot(config, astrometry, samples, ninst, best, chain_path,
                        fit_absolute_astrometry = False, n_draws = 40,
                        n_companions = 1):
    """Make 2-D visualizations from the 1-D Gaia measurements.

    Each black dot takes its observed AL coordinate, while its unmeasured AC
    coordinate comes from the best-fit model. The dots show AL residuals on
    the sky, but they are *not* independent RA/Dec data.
    """
    fit_gaia_free_scale, fit_absolute_free_scale = free_scale_flags(
        config, True, fit_absolute_astrometry)
    pbest = unpack_theta(best, ninst, fit_gaia_al = True,
                         fit_absolute_astrometry = fit_absolute_astrometry,
                         fit_gaia_free_scale = fit_gaia_free_scale,
                         fit_absolute_free_scale = fit_absolute_free_scale,
                         n_companions = n_companions)
    tref = config["system"].getfloat("reference_epoch_jd")
    time = astrometry["time_jd"]
    dt = (time - tref) / DAYS_PER_YEAR
    scan = astrometry["scan_rad"]
    al_unit = np.column_stack((np.sin(scan), np.cos(scan)))

    def earth_parallax_factors(jd):
        """Smooth RA*, Dec parallax factors for plotting only.

        The likelihood always uses Gaia's supplied AL factors. For a smooth
        two-dimensional display, Earth is an adequate Gaia-at-L2 proxy: the
        difference is only about 0.01 mas for this target.
        """
        xyz = get_body_barycentric("earth", Time(jd, format = "jd",
                                                 scale = "tcb")).xyz.to_value("au")
        ra = np.deg2rad(astrometry["ra0_deg"])
        dec = np.deg2rad(astrometry["dec0_deg"])
        x, y, z = xyz
        return (x * np.sin(ra) - y * np.cos(ra),
                x * np.cos(ra) * np.sin(dec) + y * np.sin(ra) * np.sin(dec) - z * np.cos(dec))

    pf_ra, pf_dec = earth_parallax_factors(time)

    def path_for(params):
        p = unpack_theta(params, ninst, fit_gaia_al = True,
                         fit_absolute_astrometry = fit_absolute_astrometry,
                         fit_gaia_free_scale = fit_gaia_free_scale,
                         fit_absolute_free_scale = fit_absolute_free_scale,
                         n_companions = n_companions)
        tperi = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                          for companion in p["companions"]])
        time = np.linspace(astrometry["time_jd"].min(), astrometry["time_jd"].max(), 500)
        dra, ddec = astrometric_orbit(time, p, tperi, config["gaia"],
                                      scale_parameter = "gaia_photocenter_scale")
        return dra, ddec

    tperi_best = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                           for companion in pbest["companions"]])
    dra_orb, ddec_orb = astrometric_orbit(time, pbest, tperi_best, config["gaia"],
                                          scale_parameter = "gaia_photocenter_scale")
    dra_linear = pbest["dra_ref"] + pbest["pmra"] * dt + pbest["parallax"] * pf_ra
    ddec_linear = pbest["ddec_ref"] + pbest["pmdec"] * dt + pbest["parallax"] * pf_dec
    full_model = np.column_stack((dra_linear + dra_orb, ddec_linear + ddec_orb))
    # Use the exact native Gaia AL factor in the observed-AL residual.
    model_al = ((pbest["dra_ref"] + pbest["pmra"] * dt + dra_orb) * np.sin(scan) +
                (pbest["ddec_ref"] + pbest["pmdec"] * dt + ddec_orb) * np.cos(scan) +
                pbest["parallax"] * astrometry["parallax_factor_al"])
    # Replace only the model's AL coordinate by the observed one. The AC
    # coordinate remains model-assumed, as in the usual Gaia AL display.
    reconstructed_full = full_model + (astrometry["al_mas"] - model_al)[:, None] * al_unit
    reconstructed_orbit = np.column_stack(
        (dra_orb, ddec_orb)) + (astrometry["al_mas"] - model_al)[:, None] * al_unit

    # Weighted single-star fit for the red comparison curve in the top panel.
    design = np.column_stack((np.sin(scan), np.cos(scan), dt * np.sin(scan), dt * np.cos(scan),
                              astrometry["parallax_factor_al"]))
    weights = 1.0 / astrometry["al_err_mas"]**2
    beta = np.linalg.lstsq(design * np.sqrt(weights)[:, None],
                           astrometry["al_mas"] * np.sqrt(weights),
                           rcond = None)[0]
    dense_time = np.linspace(time.min(), time.max(), 2000)
    dense_dt = (dense_time - tref) / DAYS_PER_YEAR
    dense_pf_ra, dense_pf_dec = earth_parallax_factors(dense_time)
    dense_dra_orb, dense_ddec_orb = astrometric_orbit(
        dense_time, pbest, tperi_best, config["gaia"],
        scale_parameter = "gaia_photocenter_scale")
    dense_binary = np.column_stack(
        (pbest["dra_ref"] + pbest["pmra"] * dense_dt + pbest["parallax"] * dense_pf_ra +
         dense_dra_orb, pbest["ddec_ref"] + pbest["pmdec"] * dense_dt +
         pbest["parallax"] * dense_pf_dec + dense_ddec_orb))
    dense_single = np.column_stack((beta[0] + beta[2] * dense_dt + beta[4] * dense_pf_ra,
                                    beta[1] + beta[3] * dense_dt + beta[4] * dense_pf_dec))

    fig, axes = plt.subplots(2, 1, figsize = (8, 12), constrained_layout = True)
    top, bottom = axes
    top.plot(dense_single[:, 0],
             dense_single[:, 1],
             color = "C3",
             ls = "-.",
             lw = 1.3,
             label = "fitted single-star model")
    top.plot(dense_binary[:, 0],
             dense_binary[:, 1],
             color = "C0",
             lw = 1.5,
             label = "best binary model")
    top.plot(reconstructed_full[:, 0],
             reconstructed_full[:, 1],
             "k.",
             ms = 2.4,
             label = "reconstructed CCD positions")
    top.set(xlabel = r"$\Delta\alpha^*$ [mas]", ylabel = r"$\Delta\delta$ [mas]")
    top.grid(alpha = 0.3)
    top.legend(loc = "best")

    rng = np.random.default_rng(17)
    chosen = rng.choice(len(samples), size = min(n_draws, len(samples)), replace = False)
    for index in chosen:
        dra, ddec = path_for(samples[index])
        bottom.plot(dra, ddec, color = "C0", alpha = 0.12, lw = 0.8)
    dra_best, ddec_best = path_for(best)
    bottom.plot(dra_best,
                ddec_best,
                color = "C0",
                lw = 1.8,
                label = "best-fit astrometric orbit")
    bottom.plot(reconstructed_orbit[:, 0],
                reconstructed_orbit[:, 1],
                "k.",
                ms = 2.4,
                label = "reconstructed CCD positions")
    bottom.plot(0.0, 0.0, "+", color = "0.15", ms = 10, mew = 2, label = "barycentre")
    bottom.set(xlabel = r"$\Delta\alpha^*$ [mas]", ylabel = r"$\Delta\delta$ [mas]")
    bottom.set_aspect("equal", adjustable = "box")
    bottom.grid(alpha = 0.3)
    bottom.legend(loc = "best")
    # Conventional sky presentation: increasing RA is shown toward the left.
    top.invert_xaxis()
    bottom.invert_xaxis()
    path = Path(chain_path).with_name(Path(chain_path).stem + "_sky_orbit.png")
    fig.savefig(path, dpi = 180)
    plt.close(fig)
    print(f"Wrote {path}")


def make_relative_astrometry_plot(config, relative_astrometry, best, ninst, chain_path,
                                  fit_gaia_al, fit_absolute_astrometry, n_companions = 1):
    """Plot native separation and position-angle data against the best orbit."""

    if relative_astrometry is None:

        return
    fit_gaia_free_scale, fit_absolute_free_scale = free_scale_flags(
        config, fit_gaia_al, fit_absolute_astrometry)
    p = unpack_theta(best, ninst, fit_gaia_al, fit_absolute_astrometry,
                     fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    tref = config["system"].getfloat("reference_epoch_jd")
    t_peri = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                       for companion in p["companions"]])
    model_sep, model_pa = relative_astrometry_model(relative_astrometry, p, t_peri)
    decimal_year = relative_astrometry["decimal_year"]
    fig, axes = plt.subplots(2, 1, figsize = (8, 8), sharex = True, constrained_layout = True)
    axes[0].errorbar(decimal_year,
                     relative_astrometry["sep_arcsec"],
                     yerr = relative_astrometry["sep_err_arcsec"],
                     fmt = "o",
                     color = "0.15",
                     ms = 4,
                     label = "relative astrometry")
    axes[0].plot(decimal_year, model_sep, "o", color = "C0", ms = 4, label = "best binary model")
    axes[0].set_ylabel("separation [arcsec]")
    axes[0].grid(alpha = 0.3)
    axes[0].legend(loc = "best")
    axes[1].errorbar(decimal_year,
                     relative_astrometry["pa_deg"],
                     yerr = relative_astrometry["pa_err_deg"],
                     fmt = "o",
                     color = "0.15",
                     ms = 4)
    axes[1].plot(decimal_year, model_pa, "o", color = "C0", ms = 4)
    axes[1].set(xlabel = "decimal year", ylabel = "position angle [deg]")
    axes[1].grid(alpha = 0.3)
    path = Path(chain_path).with_name(Path(chain_path).stem + "_relative_astrometry.png")
    fig.savefig(path, dpi = 180)
    plt.close(fig)
    print(f"Wrote {path}")


def make_absolute_astrometry_plot(config, absolute_astrometry, best, ninst, chain_path,
                                  fit_gaia_al, fit_absolute_astrometry, n_companions = 1):
    """Plot RA* and Dec absolute astrometry and their best-model residuals."""
    if absolute_astrometry is None:

        return
    fit_gaia_free_scale, fit_absolute_free_scale = free_scale_flags(
        config, fit_gaia_al, fit_absolute_astrometry)
    p = unpack_theta(best, ninst, fit_gaia_al, fit_absolute_astrometry,
                     fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    tref = config["system"].getfloat("reference_epoch_jd")
    t_peri = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                       for companion in p["companions"]])
    model_ra, model_dec = absolute_astrometry_model(
        absolute_astrometry, p, t_peri, config["absolute_astrometry"], tref)
    time = absolute_astrometry["decimal_year"]
    error_ra = np.hypot(absolute_astrometry["ra_err_mas"], p["absolute_astrometric_jitter"])
    error_dec = np.hypot(absolute_astrometry["dec_err_mas"], p["absolute_astrometric_jitter"])
    fig, axes = plt.subplots(2, 2, figsize = (12, 8), sharex = "col", constrained_layout = True)
    for axis, observed, model, error, label in (
            (axes[0, 0], absolute_astrometry["dra_mas"], model_ra, error_ra,
             r"$\Delta\alpha^*$ [mas]"),
            (axes[0, 1], absolute_astrometry["ddec_mas"], model_dec, error_dec,
             r"$\Delta\delta$ [mas]")):
        axis.errorbar(time, observed, yerr = error, fmt = "o", color = "0.15", ms = 4,
                      label = "absolute astrometry")
        axis.plot(time, model, "o", color = "C0", ms = 4, label = "best binary model")
        axis.set_ylabel(label)
        axis.grid(alpha = 0.3)
        axis.legend(loc = "best")
    for axis, residual, error, label in (
            (axes[1, 0], absolute_astrometry["dra_mas"] - model_ra, error_ra,
             r"$\Delta\alpha^*$ residual [mas]"),
            (axes[1, 1], absolute_astrometry["ddec_mas"] - model_dec, error_dec,
             r"$\Delta\delta$ residual [mas]")):
        axis.errorbar(time, residual, yerr = error, fmt = "o", color = "0.15", ms = 4)
        axis.axhline(0.0, color = "C0", lw = 1)
        axis.set(xlabel = "decimal year", ylabel = label)
        axis.grid(alpha = 0.3)
    path = Path(chain_path).with_name(Path(chain_path).stem + "_absolute_astrometry.png")
    fig.savefig(path, dpi = 180)
    plt.close(fig)
    print(f"Wrote {path}")


def make_rv_orbit_plot(config, rv, samples, logp, chain_path, fit_gaia_al,
                       fit_absolute_astrometry, n_companions, n_draws = 40):
    """Plot the RV time series, trial orbits, and residuals."""

    if not rv["ninst"]:

        return
    fit_gaia_free_scale, fit_absolute_free_scale = free_scale_flags(
        config, fit_gaia_al, fit_absolute_astrometry)
    best = samples[np.nanargmax(logp)]
    tref = config["system"].getfloat("reference_epoch_jd")

    def model_for(theta, time_jd):

        parameters = unpack_theta(theta,
                                  rv["ninst"],
                                  fit_gaia_al,
                                  fit_absolute_astrometry,
                                  fit_gaia_free_scale,
                                  fit_absolute_free_scale,
                                  n_companions)
        t_peri = np.array([
            tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
            for companion in parameters["companions"]
        ])
        _, _, model = system_primary_orbit(time_jd, parameters, t_peri)
        return parameters, model

    best_parameters, best_model = model_for(best, rv["time_jd"])
    _, zero_points = rv_loglike(rv, best_model, best_parameters["rv_jitter"])
    decimal_year = Time(rv["time_jd"], format = "jd", scale = "tcb").decimalyear
    start_year = float(np.min(decimal_year))
    end_year = 2027.5
    dense_year = np.linspace(start_year, end_year, 2000)
    dense_time = Time(dense_year, format = "decimalyear", scale = "tcb").jd
    _, best_dense_model = model_for(best, dense_time)
    corrected_rv = rv["rv_mps"] - zero_points[rv["inst"]]
    residual = corrected_rv - best_model

    fig, axes = plt.subplots(2, 1, figsize = (10, 7), sharex = True,
                             gridspec_kw = {"height_ratios": (2, 1)},
                             constrained_layout = True)
    rng = np.random.default_rng(17)
    chosen = rng.choice(len(samples), size = min(n_draws, len(samples)), replace = False)
    for index in chosen:

        _, trial_model = model_for(samples[index], dense_time)
        axes[0].plot(dense_year, trial_model, color = "C0", alpha = 0.13, lw = 0.8)
    axes[0].plot(dense_year,
                 best_dense_model,
                 color = "k",
                 lw = 2.5,
                 label = "best-fit model")

    for inst in range(rv["ninst"]):

        take = rv["inst"] == inst
        error = np.hypot(rv["rv_err_mps"][take], best_parameters["rv_jitter"][inst])
        axes[0].errorbar(decimal_year[take],
                         corrected_rv[take],
                         yerr = error,
                         fmt = "o",
                         color = f"C{inst}",
                         ms = 4,
                         label = f"instrument {inst}")
        axes[1].errorbar(decimal_year[take],
                         residual[take],
                         yerr = error,
                         fmt = "o",
                         color = f"C{inst}",
                         ms = 4)
    top_values = np.concatenate((best_dense_model, corrected_rv))
    top_span = np.ptp(top_values)
    top_padding = max(0.05 * top_span, 1.0)
    axes[0].set_ylim(np.min(top_values) - top_padding, np.max(top_values) + top_padding)
    axes[0].set_ylabel("RV, zero point removed [m/s]")
    axes[0].legend(loc = "best")
    axes[1].axhline(0.0, color = "0.15", lw = 1.2)
    axes[1].set(xlabel = "decimal year", ylabel = "RV residual [m/s]")
    for axis in axes:

        axis.set_xlim(start_year, end_year)
        axis.grid(alpha = 0.3)
    path = Path(chain_path).with_name(Path(chain_path).stem + "_rv_orbit.png")
    fig.savefig(path, dpi = 180)
    plt.close(fig)
    print(f"Wrote {path}")


def make_residual_periodogram(config, astrometry, rv, best, chain_path, fit_gaia_al,
                              fit_absolute_astrometry, n_companions):
    """Plot Lomb-Scargle periodograms of fitted Gaia AL and RV residuals."""

    if astrometry is None and not rv["ninst"]:

        return
    fit_gaia_free_scale, fit_absolute_free_scale = free_scale_flags(
        config, fit_gaia_al, fit_absolute_astrometry)
    parameters = unpack_theta(best, rv["ninst"], fit_gaia_al, fit_absolute_astrometry,
                              fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    tref = config["system"].getfloat("reference_epoch_jd")
    t_peri = np.array([
        tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
        for companion in parameters["companions"]
    ])
    periodogram_inputs = []
    if astrometry is not None:

        dra, ddec = astrometric_orbit(
            astrometry["time_jd"], parameters, t_peri, config["gaia"],
            scale_parameter = "gaia_photocenter_scale")
        dt = (astrometry["time_jd"] - tref) / DAYS_PER_YEAR
        model_al = (
            (parameters["dra_ref"] + parameters["pmra"] * dt + dra)
            * np.sin(astrometry["scan_rad"])
            + (parameters["ddec_ref"] + parameters["pmdec"] * dt + ddec)
            * np.cos(astrometry["scan_rad"])
            + parameters["parallax"] * astrometry["parallax_factor_al"]
        )
        formal_error = (gaia_epoch_uncertainty_scale(config["gaia"])
                        * astrometry["al_err_mas"])
        periodogram_inputs.append((
            "Gaia AL residuals",
            astrometry["time_jd"],
            astrometry["al_mas"] - model_al,
            np.hypot(formal_error, parameters["gaia_astrometric_jitter"]),
        ))
    if rv["ninst"]:

        _, _, model_rv = system_primary_orbit(rv["time_jd"], parameters, t_peri)
        _, zero_points = rv_loglike(rv, model_rv, parameters["rv_jitter"])
        periodogram_inputs.append((
            "RV residuals",
            rv["time_jd"],
            rv["rv_mps"] - zero_points[rv["inst"]] - model_rv,
            np.hypot(rv["rv_err_mps"], parameters["rv_jitter"][rv["inst"]]),
        ))

    minimum_period_days = 30.0
    maximum_period_days = 66.0 * DAYS_PER_YEAR / 12.0
    minimum_frequency = 1.0 / maximum_period_days
    maximum_frequency = 1.0 / minimum_period_days
    figure, axes = plt.subplots(len(periodogram_inputs), 1, figsize = (9, 3.5 * len(periodogram_inputs)),
                                sharex = True, constrained_layout = True)
    axes = np.atleast_1d(axes)
    for axis, (title, time_jd, residual, error) in zip(axes, periodogram_inputs):

        frequency, power = LombScargle(time_jd, residual, error).autopower(
            minimum_frequency = minimum_frequency,
            maximum_frequency = maximum_frequency,
            samples_per_peak = 10,
        )
        period_days = 1.0 / frequency
        axis.plot(period_days[::-1], power[::-1], color = "C0", lw = 1.2)
        axis.set_xscale("log")
        axis.set_xlim(minimum_period_days, maximum_period_days)
        axis.set_ylabel("LS power")
        axis.set_title(title, loc = "left")
        axis.grid(alpha = 0.3)
    axes[-1].set_xlabel("period [days]")
    path = Path(chain_path).with_name(Path(chain_path).stem + "_residual_periodogram.png")
    figure.savefig(path, dpi = 180)
    plt.close(figure)
    print(f"Wrote {path}")


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("chain")
    parser.add_argument("--burnin", type = int, default = None)
    parser.add_argument("--orbit-draws",
                        type = int,
                        default = 40,
                        help = "Number of post-burn-in trial orbits in each orbit plot")
    args = parser.parse_args()
    config = read_ini(args.config)
    astrometry = load_epoch_astrometry(config)
    rv_path = config_value_or_none(config["files"], "rv_file")
    rv = (load_rv_file(rv_path) if rv_path else
          dict(time_jd = np.empty(0), rv_mps = np.empty(0), rv_err_mps = np.empty(0),
               inst = np.empty(0, dtype = int), ninst = 0))
    fit_gaia_al = astrometry is not None
    n_companions = config["system"].getint("n_companions")
    if n_companions < 1:

        raise ValueError("n_companions must be at least one")
    relative_path = config_value_or_none(config["files"], "relative_astrometry_file")
    relative_astrometry = (load_relative_astrometry(relative_path, n_companions)
                           if relative_path else None)
    absolute_path = config_value_or_none(config["files"], "absolute_astrometry_file")
    absolute_astrometry = (load_absolute_astrometry(absolute_path, config["absolute_astrometry"])
                           if absolute_path else None)
    fit_absolute_astrometry = absolute_astrometry is not None
    fit_gaia_free_scale, fit_absolute_free_scale = free_scale_flags(
        config, fit_gaia_al, fit_absolute_astrometry)
    burnin = args.burnin
    if burnin is None:

        burnin = config["mcmc"].getint("mcmc_burnin")
    samples, logp = read_chain(args.chain, burnin, rv["ninst"], fit_gaia_al,
                               fit_absolute_astrometry, fit_gaia_free_scale,
                               fit_absolute_free_scale, n_companions)
    trace, full_logp, trace_names, storage_thin = read_trace(
        args.chain, rv["ninst"], fit_gaia_al, fit_absolute_astrometry,
        fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    best = samples[np.nanargmax(logp)]
    p = unpack_theta(best, rv["ninst"], fit_gaia_al, fit_absolute_astrometry,
                     fit_gaia_free_scale, fit_absolute_free_scale, n_companions)
    tref = config["system"].getfloat("reference_epoch_jd")
    t_peri = np.array([tref + companion["t_peri_offset_years"] * DAYS_PER_YEAR
                       for companion in p["companions"]])

    rv_model, zps = np.empty(0), np.empty(0)
    if rv["ninst"]:

        _, _, rv_model = system_primary_orbit(rv["time_jd"], p, t_peri)
        _, zps = rv_loglike(rv, rv_model, p["rv_jitter"])
    make_residual_periodogram(config, astrometry, rv, best, args.chain, fit_gaia_al,
                              fit_absolute_astrometry, n_companions)
    if fit_gaia_al and rv["ninst"]:

        dra, ddec = astrometric_orbit(astrometry["time_jd"], p, t_peri, config["gaia"],
                                      scale_parameter = "gaia_photocenter_scale")
        dt = (astrometry["time_jd"] - tref) / DAYS_PER_YEAR
        al_model = ((p["dra_ref"] + p["pmra"] * dt + dra) * np.sin(astrometry["scan_rad"]) +
                    (p["ddec_ref"] + p["pmdec"] * dt + ddec) * np.cos(astrometry["scan_rad"]) +
                    p["parallax"] * astrometry["parallax_factor_al"])
        al_resid = astrometry["al_mas"] - al_model
        rv_resid = rv["rv_mps"] - rv_model - zps[rv["inst"]]
        fig, axes = plt.subplots(2, 2, figsize = (12, 8))
        t_al = (astrometry["time_jd"] - tref) / DAYS_PER_YEAR + 2017.5
        axes[0, 0].errorbar(t_al,
                            astrometry["al_mas"],
                            yerr = astrometry["al_err_mas"],
                            fmt = ".",
                            color = "0.25")
        axes[0, 0].plot(t_al, al_model, ".", color = "C3", label = "best model")
        axes[0, 0].set(ylabel = "AL coordinate [mas]")
        axes[0, 0].legend()
        axes[0, 0].grid(alpha = 0.3)
        formal_error = (gaia_epoch_uncertainty_scale(config["gaia"])
                        * astrometry["al_err_mas"])
        al_error = np.hypot(formal_error, p["gaia_astrometric_jitter"])
        axes[1, 0].errorbar(t_al, al_resid, yerr = al_error, fmt = ".", color = "0.25")
        axes[1, 0].axhline(0, color = "C3", lw = 1)
        axes[1, 0].set(xlabel = "Julian year", ylabel = "AL residual [mas]")
        axes[1, 0].grid(alpha = 0.3)
        for inst in range(rv["ninst"]):

            take = rv["inst"] == inst
            axes[0, 1].errorbar(rv["time_jd"][take],
                                rv["rv_mps"][take] - zps[inst],
                                yerr = rv["rv_err_mps"][take],
                                fmt = "o",
                                label = f"instrument {inst}")
            axes[0, 1].plot(rv["time_jd"][take], rv_model[take], ".", color = f"C{inst}")
            axes[1, 1].errorbar(rv["time_jd"][take],
                                rv_resid[take],
                                yerr = rv["rv_err_mps"][take],
                                fmt = "o")
        axes[0, 1].set(ylabel = "RV, zero point removed [m/s]")
        axes[1, 1].axhline(0, color = "0.2", lw = 1)
        axes[1, 1].set(xlabel = "BJD(TCB)", ylabel = "RV residual [m/s]")
        for axis in axes[:, 1]:

            axis.grid(alpha = 0.3)
        axes[0, 1].legend()
        fig.tight_layout()
        outpath = Path(args.chain).with_suffix(".png")
        fig.savefig(outpath, dpi = 180)
        plt.close(fig)
        print(f"Wrote {outpath}")
    if rv["ninst"]:

        make_rv_orbit_plot(config,
                           rv,
                           samples,
                           logp,
                           args.chain,
                           fit_gaia_al,
                           fit_absolute_astrometry,
                           n_companions,
                           n_draws = args.orbit_draws)
    make_trace_plots(trace, full_logp, trace_names, burnin, args.chain, storage_thin)
    if fit_gaia_al:

        make_sky_orbit_plot(config,
                            astrometry,
                            samples,
                            rv["ninst"],
                            best,
                            args.chain,
                            fit_absolute_astrometry = fit_absolute_astrometry,
                            n_draws = args.orbit_draws,
                            n_companions = n_companions)
    make_relative_astrometry_plot(config, relative_astrometry, best, rv["ninst"], args.chain,
                                  fit_gaia_al, fit_absolute_astrometry, n_companions)
    make_absolute_astrometry_plot(config, absolute_astrometry, best, rv["ninst"], args.chain,
                                  fit_gaia_al, fit_absolute_astrometry, n_companions)
    make_posterior_outputs(samples, rv["ninst"], burnin, args.chain, fit_gaia_al,
                           fit_absolute_astrometry, fit_gaia_free_scale,
                           fit_absolute_free_scale, n_companions)


if __name__ == "__main__":

    main()
