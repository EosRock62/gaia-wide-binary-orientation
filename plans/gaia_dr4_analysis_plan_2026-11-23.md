# Analysis plan for Gaia DR4: orientation of wide binaries

Fixed on 23 November 2026, before the release of Gaia DR4 (planned by ESA for 2 December 2026).
The SHA-256 checksum of this file is recorded in `SHA256SUMS_plans.txt`.

## 1. Purpose

Two results were obtained from Gaia DR3 (EDR3) astrometry:

1. The alignment of the separation vectors of wide binaries with the direction of the Galactic centre that is
   predicted by QUMOND and AQUAL (external-field effect) is absent.
2. Pairs with projected separations of 10-80 kAU lie preferentially parallel to the Galactic plane:
   Q_zz = -0.0105 +/- 0.0019 (discovery sample, within 1 kpc), -0.0102 +/- 0.0027 (replication beyond 1 kpc),
   -0.0104 +/- 0.0019 (pairs selected independently from the Gaia DR3 source table).

All three samples rest on the same astrometric solution. Gaia DR4 provides a new solution based on 66 instead
of 34 months of observations. This plan fixes how both measurements are repeated with DR4.

## 2. Star table

The query of the DR3 analysis is applied to the DR4 source table:
`parallax > 1 AND parallax_over_error > 5 AND phot_g_mean_mag < 19`; in addition `ruwe < 1.4` and finite
proper motions. If the DR4 data model renames a column or replaces RUWE by another goodness-of-fit
indicator, the direct equivalent recommended in the DR4 documentation for single-star solutions is used
and documented.

## 3. Pair selection

Criteria 1 to 5 of the plan `independent_selection_plan_2026-11-23.md` are applied unchanged
(separation 2-80 kAU and angular separation of at least 8 arcsec; parallax consistency; proper motions
consistent with a bound orbit, sig_dv <= 0.8 km/s; environment; multiplicity), with the same mass estimate,
the same shifted copy of the star table for the chance alignments, the same class grid (separation,
sig_dv, Galactic latitude) and the same retention thresholds (at least 100 candidate pairs, estimated
chance fraction at most 0.20). The classes are re-evaluated on the DR4 pair counts; this step does not use
orientations. The code is that of this package (`code/ind_lib.py`, `code/ind_run.py`,
`code/ind_analyse.py`).

Conditions for unblinding, as before: (i) the comparison with a direct search over all combinations on the
six sky patches returns identical candidate lists for real and cross pairs; (ii) in the injection test
(400,000 synthetic companions with uniformly distributed position angles) every injected pair that satisfies
criteria 1 to 3 by direct evaluation is returned and none that does not, and the recovered synthetic pairs
with 10-80 kAU give |Q_zz| < 2 sigma and |Q_xx - Q_yy| < 2 sigma.

## 4. Primary test: alignment with the Galactic plane

Primary quantity: Q_zz of all retained pairs with 10 <= s < 80 kAU from the unweighted five-parameter
quadrupole fit (`quad_fit`), corrected for the estimated chance fraction f, Q_corr = Q_obs/(1 - f)
(with the subtraction of the cross-pair quadrupole if that differs from zero by more than 2.5 sigma, as
laid down in the DR3 plan).

Reference value: the DR3 result of the same selection, Q_ref = -0.0104 +/- 0.0019.

- Confirmed: Q_corr < 0 with at least 3 sigma and |Q_corr - Q_ref| <= 2.5 sqrt(sig^2 + 0.0019^2).
- Not confirmed: |Q_corr| < 2 sigma and |Q_corr - Q_ref| > 2.5 sqrt(sig^2 + 0.0019^2).
- Otherwise: undecided.

The DR4 sample will largely contain the same binaries as the DR3 sample. This test therefore addresses the
astrometric solution and the selection, not the sampling variance.

Statistically independent subset: retained DR4 pairs with 10 <= s < 80 kAU of which neither the pair is
contained in the DR3 sample of the independent selection nor in the catalogue of El-Badry et al. (2021)
with R_chance_align < 0.1 (match of both components by source identifier where the identifier is unchanged
between DR3 and DR4, otherwise by position within 1 arcsec at the DR3 epoch). If this subset contains at
least 20,000 pairs, the same rule is applied to it with the reference value -0.0104 +/- 0.0016 (weighted
mean of the discovery and replication samples). If it is smaller, its value is reported without decision.

Expected to be compatible with zero (reported): the control range 2-10 kAU; the cross pairs in the retained
classes; Q_xx - Q_yy of the 10-80 kAU sample.

## 5. Test of the external-field alignment

Sample: retained pairs with 0.1 <= x < 8, x = s/r_M, r_M = 7029 AU sqrt(M/Msun).
Statistic: amplitude A relative to a prediction, A = sum eps0(x_i) X_i / sum eps0(x_i)^2 h_i with
h_i = (15/8)(1 - (n_i.e)^2)^2, for the three axes x (Galactic centre), y (rotation), z (north Galactic pole),
divided by (1 - f) for the estimated chance fraction f of the sample. Two predictions eps0(x) are used:

(a) the template of the analysis plan of 22 November 2026 (primary);
(b) the profile of the orbit run with the direct two-body solution for equal masses, separation
    distribution exponent gamma = 1 (file `results/template_profiles_A_simple_2b.json`,
    entry `A_simple_2b|beta=0.0`), with linear interpolation in ln x between the bin centres.

Rule, applied to (a): the prediction is rejected if A_x + 3 sigma_A < 0.5. It would be supported if
A_x - 3 sigma_A > 0.5 together with A_y < 0 and A_z < 0. Otherwise: undecided. The result for (b) and the
free quadrupole fit weighted with the template (Q_xx - Q_yy, QUMOND expectation +0.060) are reported.

## 6. Secondary quantities (reported, no decision attached)

1. Q_zz in the separation bins 2-5, 5-10, 10-20, 20-40, 40-80 kAU.
2. The regression Q_zz(s, M) = alpha + beta ln(s / 20,000 AU) + kappa_M ln(M / 1.3 Msun) for pairs with
   7-80 kAU.
3. The dipole d_z of the sense of rotation for the pairs with 10-80 kAU whose transverse relative motion is
   measured with at least 2 sigma (noteworthy from 4 sigma with unremarkable control axes).
4. Q_zz of the 10-80 kAU sample separately for pairs with and without a white-dwarf component, and for the
   two halves of the sample in tangential velocity relative to the local standard of rest.
5. Q_zz for pairs with sig_dv < 0.1 km/s and 10-80 kAU, i.e. the classes that only DR4 populates
   sufficiently at large separations.

## 7. What is fixed

Cuts, classes, thresholds and decision rules stay as written here. Any deviation that the DR4 data model
makes necessary is documented together with the results. Every further analysis of the DR4 sample is
labelled exploratory.
