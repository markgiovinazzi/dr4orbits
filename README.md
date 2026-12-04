# Gaia DR4 orbit fitter

This is a small orbit fitter for systems with one or
more companions. It combines any supported combination of Gaia epoch
along-scan (AL) astrometry, radial velocities, resolved relative astrometry,
and unresolved absolute RA/Dec astrometry. Sampling uses `emcee`; chains and
metadata are written to FITS. The modeling is Keplerian, not an N-body integrator.

## First run

Run commands from the repository root so that the relative paths in the
provided configurations resolve correctly.

Install the required Python packages in your preferred environment:

```bash
python3 -m pip install numpy astropy emcee matplotlib corner
```

Then run a short BH3 test run:

```bash
python3 run_mcmc.py configs/BH3.ini --steps 1000
python3 plotter.py configs/BH3.ini results/BH3/BH3_chains_000.fits --burnin 5
```

This checks that the inputs load, the initialization is valid, the sampler
runs, and the plotting tools can read the resulting chain. Do not use this
short chain for science. If `..._000.fits` already exists, the runner uses the next
available suffix; use that filename in the plotting command.

For a full run, omit `--steps` and `--walkers`. The benchmark
configurations use 100 walkers, 500,000 raw steps, and store every 50th draw.
Assess trace plots and effective sampling before interpreting a posterior.

## Included benchmarks

The three main benchmark configurations exercise distinct paths through the
model.

| Configuration | Data used | What it checks |
| --- | --- | --- |
| `configs/BH3.ini` | Gaia AL + Gaia RVS | dark-companion astrometry and RVs |
| `configs/14Her.ini` | RV only | two additive Keplerians for 14 Her b and c |
| `configs/HD4747.ini` | RV + resolved relative astrometry | no-Gaia-AL workflow |
| `configs/LP34925.ini` | resolved relative + unresolved absolute astrometry | flux-weighted photocenter motion |

### BH3

```bash
python3 run_mcmc.py configs/BH3.ini
python3 plotter.py configs/BH3.ini results/BH3/BH3_chains_000.fits
```

This fit uses the supplied native DR4-like epoch-astrometry VOTable and Gaia
RVS measurements. It fits a Gaia AL jitter term and treats the companion as
dark in the Gaia band.

### HD 4747

```bash
python3 run_mcmc.py configs/HD4747.ini
python3 plotter.py configs/HD4747.ini results/HD4747/HD4747_chains_000.fits
```

This is an RV plus resolved-relative-astrometry case. It has no
Gaia AL or Hipparcos--Gaia acceleration likelihood. The bundled RV dates are
the published HJD epochs retained for this historical comparison; new science
inputs must use BJD(TCB).

### LP 349-25AB

```bash
python3 run_mcmc.py configs/LP34925.ini
python3 plotter.py configs/LP34925.ini results/LP34925/LP34925_chains_000.fits
```

This is an astrometry-only example. The absolute measurements are integrated
light, so the configuration uses `photocenter_model = flux_weighted` with the
appropriate bandpass light fraction. No RV series or Gaia epoch file is used.

Each run creates `results/<config_stem>/`. The runner never overwrites a
chain: it creates `<config_stem>_chains_000.fits`, then `_001.fits`, and so
on, alongside an exact copy of the configuration used for that run. Gaia AL
runs also write a small `..._gaia_diagnostics.txt` file with input warnings,
best-fit normalized residual statistics, and any simple jitter or outlier
warnings.

## Configurations

Start a new fit by copying `configs/template.ini`. Every supported option is
present. Set unused inputs to the literal `None`; do not remove or comment out
rows. Unknown sections and option names raise an error, with a spelling hint
when possible.

The main pieces are:

- `[system]`: number of companions and the reference epoch in JD(TCB).
- `[gaia]`: native DR4 VOTable or generic flattened AL input.
- `[files]`: RV, relative-astrometry, and absolute-astrometry paths.
- `[absolute_astrometry]`: the absolute-astrometry layout and photocenter
  treatment.
- `[mcmc]`: ensemble size, raw steps, burn-in, storage cadence, and optional
  worker-process count.
- `[priors]`: mass, parallax, and shared astrometric-jitter support.
- `[initialization]`: the sampler's `median, sigma` walker-ball starts.

`mcmc_thin` controls storage only: a value of 50 stores every 50th raw MCMC
step. `mcmc_burnin` is counted in those stored draws. There is no separate
analysis-thinning setting.

`mcmc_processes = 1` is the default serial mode and is appropriate for a
local run. Set it above one only when the job has matching CPU resources, for
example `mcmc_processes = 16` with `#SBATCH --cpus-per-task=16`. This uses
separate CPU processes to evaluate walkers; it does not use a GPU.

For `n_companions > 1`, the seven companion fields in `[initialization]`
(`m2` through `t_peri_offset_years`) are semicolon-separated `median, sigma`
pairs ordered from inner to outer companion. Periods must increase in that
same order. Relative-astrometry rows select their companion with a zero-based
`companion_index`.

## Supported inputs

All new RV and absolute-astrometry epochs must be full BJD(TCB). The code
rejects MJD and reduced-JD inputs, but a full HJD cannot be identified from
its numeric value alone. Make sure the time standard is correct before fitting.

### Radial velocities

```text
BJD_TCB  RV_m_per_s  RV_uncertainty_m_per_s  instrument_ID
```

Instrument IDs are sequential integers beginning at zero. Each instrument has
its own sampled jitter and an analytically marginalized velocity zero point.

#### Gaia DR4 epoch RVs

Gaia DR4 epoch RVs can be downloaded as a separate four-column file with:

```bash
python3 -m pip install astroquery
python3 download_gaia_rvs.py SOURCE_ID
```

This writes `data/gaia_rvs_SOURCE_ID.txt`. It contains valid, single-lined
Gaia RVS measurements in BJD(TCB) and m/s, with instrument ID 0 reserved for
Gaia. It also writes a simple error-bar time-series plot alongside the RV file.
The script does not change a configuration or append to another RV file.
If you combine it with an existing file, change Gaia's final column to the
next unused integer so it receives its own zero point and jitter term.

For plots only, supply any number of source IDs with `--no-rv-file`:

```bash
python3 download_gaia_rvs.py SOURCE_ID_1 SOURCE_ID_2 --no-rv-file
```

### Resolved relative astrometry

```text
decimal_year  separation_arcsec  separation_error_arcsec  position_angle_deg  PA_error_deg  sep_PA_correlation  companion_index
```

Position angle is east of north, and the vector is primary to companion. Set
the correlation to zero when it is unavailable.

### Absolute astrometry

Use `format = radec` for an uncorrelated fixed-ICRS tangent-plane input:

```text
BJD_TCB  RA_deg  Dec_deg  RAcosDec_error_mas  Dec_error_mas  [ignored extra columns]
```

Use `format = radec_correlated` only when column six is the RA/Dec correlation
coefficient. Absolute and Gaia AL astrometry share the physical position,
proper motion, parallax, and orbit, while retaining separate jitter terms.

### Gaia epoch astrometry

Set `[gaia] source_id` to a Gaia DR4 source ID. The code looks for the native
VOTable at:

```text
epoch_astrometry/EPOCH_ASTROMETRY_Gaia_DR4_<source_id>.xml
```

If it is not already there, the runner downloads the DataLink product through
`astroquery`, unpacks it, and removes the temporary download. Install
`astroquery` once with:

```bash
python3 -m pip install astroquery
```

You can also populate the cache directly:

```bash
python3 download_gaia.py SOURCE_ID
```

The loader checks the native DR4 columns, metadata, units, and TCB `TIMESYS`,
then uses only the CCD rows marked as used by AGIS. Before fitting a newly
obtained VOTable, run:

```bash
python3 preflight_gaia_epoch_astrometry.py \
  epoch_astrometry/EPOCH_ASTROMETRY_Gaia_DR4_SOURCE_ID.xml SOURCE_ID
```

This reports the retained measurements and a simple five-parameter AL fit. It
is an input check, not an orbital fit.

`epoch_uncertainty_scale = 1.0` in `[gaia]` preserves the published Gaia AL
formal uncertainties. A positive value such as `2.0` multiplies every formal
AL uncertainty before the fitted Gaia jitter is added in quadrature. It does
not alter the downloaded VOTable or any non-Gaia likelihood.

## Astrometric target and photocenter choices

For either Gaia AL or absolute astrometry, choose one of:

```ini
astrometric_target = primary       # primary, secondary, or photocenter
photocenter_model = primary        # primary, flux_weighted, or free_scale
```

`primary` is the usual choice for a dark companion or primary-dominated
measurement. `flux_weighted` uses `secondary_flux_fraction`, the companion's
fraction of the total light in that data set's bandpass. With multiple
companions, provide one comma-separated fraction per companion in inner-to-
outer order; their sum cannot exceed one.

`free_scale` fits a signed scale factor multiplying the primary reflex orbit.
It can help when the light ratio is not known, but it is phenomenological and
weakens the direct physical connection between mass, parallax, and the
astrometric orbit. Use it only when that tradeoff is acceptable.

For `astrometric_target = secondary`, set
`astrometric_companion_index` to the zero-based companion index.

## Model conventions and limitations

The sampled eccentricity coordinates are `sqrt_e_sin_omega` and
`sqrt_e_cos_omega`, with `e = h^2 + k^2`. `t_peri_offset_years` is the
periastron time relative to `reference_epoch_jd`, not a conjunction or transit
time. The longitude of ascending node is measured east of north.

Multiple companions use additive Jacobi Keplerian orbits. The outer orbit uses
the primary mass plus all interior companion masses, and the model sums the
corresponding primary reflex signals. This is appropriate for separated,
weakly interacting systems; it does not test dynamical stability or capture
strong N-body interactions and resonances.

## Outputs

`plotter.py` writes data/model and residual plots where applicable, traces,
log-probability diagnostics, grouped corner plots, a Gaia-AL and/or RV
residual Lomb-Scargle periodogram, and a posterior summary table. The sky
display reconstructs an unmeasured across-scan coordinate from
the best model for visualization; its points are not independent two-
dimensional position measurements.

The historical configuration snapshots already present in `results/` are
saved with earlier runs. They do not satisfy the
current strict configuration schema; start new work from `configs/template.ini`
or a current benchmark configuration.

## Data provenance

The benchmark data files and their paper-specific conversions are described in
[`data/README.md`](data/README.md). They are examples, not generic input
formats.
