# Benchmark data

This directory holds the small, fixed data sets used by the supplied benchmark
configurations. They are included so a new checkout can be run immediately;
they are not intended to define generic file formats. Generic input layouts
are documented in the repository [README](../README.md).

## BH3

`bh3_gaia_rvs.txt` contains the 17 Gaia RVS velocities tabulated in Appendix B
of the Gaia BH3 discovery paper. The native DR4-prerelease epoch-astrometry
VOTable in this directory is used by `configs/BH3.ini`.

## HD 4747

`hd_4747_rv_crepp2016.txt` transcribes the 56 HIRES velocities in Crepp et al.
(2016), Table 7. Instrument IDs 0 and 1 divide the data at the 18 August 2004
detector upgrade. The published HJD epochs are kept only for this
historical benchmark; do not use HJD for a new precision fit.

`hd_4747_relative_astrometry_crepp2018.txt` transcribes the five resolved
measurements from Crepp et al. (2018), Table 4. Epochs are converted to decimal
Julian years and separations to arcseconds. The paper did not provide
separation--position-angle correlations, so the file sets them to zero.

## LP 349-25AB

`lp349_25ab_relative_astrometry_dupuy_liu2017.txt` transcribes the resolved
measurements in Dupuy & Liu (2017), Tables 2 and 3. Published MJD(UTC) dates
are converted to decimal Julian years and separations to arcseconds; the date-
only rows use 00:00 UTC. No separation--position-angle correlations were
published, so the file uses zero.

`lp349_25ab_absolute_astrometry_dupuy_liu2017.txt` transcribes the 20
integrated-light CFHT/WIRCam positions in Table 4. Its first five columns are
BJD(TCB), RA, Dec, sigma(RA cos Dec), and sigma(Dec), matching the generic
uncorrelated `radec` format. The published MJD(UTC) timestamps were converted
to BJD(TCB), including the barycentric light-time correction.

## HD 114762

`hd_114762_rv_kane2011.txt` is the 74-measurement Lick/Hamilton set from Kane
et al. (2011), reformatted to the four-column RV layout. The five detector
eras use IDs 0--4 so that each has an independent zero point and jitter term.
The original dates are published JDs without a documented BJD(TCB) standard;
this remains only a comparison benchmark, not an example for new RV inputs.

For a new target, keep data wherever is convenient and point to it from the
configuration rather than copying it into this directory.
