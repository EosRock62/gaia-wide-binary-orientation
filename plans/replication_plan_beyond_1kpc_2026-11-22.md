# Replication plan: alignment of wide binaries with the plane of the Milky Way, tested on other stars

*English translation. The plan was written in German; SHA-256 of the German original:
`d3ba585d1a46a4b4184e9b8963506779fcbae8f2e3a14c3e34ffd823d9f60cb0`.*

**Fixed on 22 November 2026, 21:01 CET, before the new catalogue was opened.**

## What is to be replicated

Finding from the catalogue of El-Badry et al. (2021, stars within 1 kpc): for wide binaries with separations of 10,000 to 80,000 AU the separation vectors point perpendicular to the plane of the Milky Way less often than expected by chance.

- Measured value: Q_zz = −0.0105 ± 0.0019 (94,665 pairs, 5.5 standard errors).
- Closer pairs (2,000 to 10,000 AU): +0.001 ± 0.0014, i.e. nothing.
- Chance pairs: nothing.
- The finding was not predicted and was noticed only after the analysis of the main test. It therefore needs confirmation on stars that have not been looked at yet.

## New data

Catalogue of Shariat, El-Badry & Bhattacharjee (2026), Zenodo 17957444, file `wide_binaries_5kpc_clean.fits.gz` (MD5 2359077f0049cbafbd459ebead6a028e). Same search method as the discovery catalogue, but out to 5 kpc. Only pairs **beyond 1 kpc** are used; they are not contained in the discovery sample.

## Fixed analysis

- Selection: distance above 1 kpc (weighted mean of the parallaxes), R_chance_align < 0.1, angular separation at least 8 arcseconds, separation 10,000 to 80,000 AU.
- Statistic: Q_zz from the same quadrupole fit as before (code `wbpa.py`, unchanged).
- Control: pairs with 8,000 to 10,000 AU in the same distance range; in addition, as a cross-check, the pairs within 1 kpc from the same catalogue (must reproduce the discovery value).

## Prediction and rule

- If the effect is real and general: Q_zz ≈ −0.0105.
- If it was a chance finding or a peculiarity of the nearby sample: Q_zz ≈ 0.
- **Confirmed:** Q_zz negative with at least 3 standard errors and at most 2.5 standard errors away from the discovery value.
- **Not confirmed:** compatible with 0 (below 2 standard errors) and more than 2.5 standard errors away from the discovery value.
- **Undecided:** everything in between.

## Limitations, named in advance

- Same search method: the replication tests the finding on new stars, but not against a possible flaw of the search method.
- Beyond 1 kpc distances are less accurate (parallax errors up to 20 %), so the separation limits are less sharp.
- The distant pairs lie on average higher above the plane and are different types of stars; a real effect that depends on the environment may be weaker or stronger there.

## Checksum of the analysis code (SHA-256)

- replicate_5kpc.py: 2807703ceb1b4c6e449edf3887570dd371ec783ea93c2c13068221e5d315030c
