# Analysis plan: null test of the plane alignment with unrelated pairs of stars (optical pairs)

Fixed on 23 November 2026, before the orientation of any optical pair was evaluated. Only the numbers of
optical pairs per bin had been inspected, in order to choose the bins and to judge the attainable precision.
The SHA-256 checksum of this file is recorded in `SHA256SUMS_plans.txt`; the checksums of the programs at the
time of the measurement are recorded in `optical_pairs_code_2026-11-23.sha256`.

## 1. Purpose

Wide binaries with projected separations of 10-80 kAU are aligned with the Galactic plane
(Q_zz = -0.0104 +/- 0.0019 in the independently selected sample of 96,191 pairs). The injection test of the
independent selection shows that the selection applied to the star table does not create such an alignment.
It works at the level of the catalogue: the synthetic companions did not pass through the detection, the
cross-matching, the astrometric solution and the quality cuts of Gaia. An orientation-dependent loss of
neighbouring sources in these steps would not be seen by the injection test.

These steps act on sources irrespective of whether two neighbouring sources are gravitationally bound.
Pairs of unrelated stars that happen to lie close together on the sky (optical pairs) pass through exactly
the same steps, at the true stellar density and with the true scanning pattern. If the alignment of the wide
binaries were produced there, optical pairs of the same angular separation, brightness and sky distribution
would show it as well. This plan specifies that test.

## 2. Star table and definition of an optical pair

Star table: the table of the independent selection (`gaiadr3.gaia_source` with `parallax > 1`,
`parallax_over_error > 5`, `phot_g_mean_mag < 19`; locally `ruwe < 1.4` and finite proper motions;
46,695,676 stars).

Two stars of the table form an optical pair if

1. their angular separation is 2" <= theta < 240" (the analysis uses 8" <= theta < 240"; the range
   2"-8" lies below the limit of the binary sample and is evaluated for information only), and
2. they are unrelated, i.e. at least one of the following holds, with p the parallax in mas, e its
   error, mu the proper motion in mas/yr, e_mu = sqrt[(e_pmra^2 + e_pmdec^2)/2], and p_max the larger of
   the two parallaxes:
   - |p_1 - p_2| >= 4 sqrt(e_1^2 + e_2^2) + 5 pc * p_max^2 / 1000
     (the distances differ by more than 5 pc at 4 sigma);
   - |mu_1 - mu_2| >= 10 km/s * p_max / 4.74047 + 4 sqrt(e_mu1^2 + e_mu2^2)
     (the tangential velocities differ by more than 10 km/s at 4 sigma; the proper motions are compared
     as tangent vectors projected onto the plane perpendicular to the mean direction).

Neither condition depends on the position angle. Bound pairs, members of the same cluster or moving group
and chance pairs with similar distance and velocity are excluded by condition 2. Every unordered pair is
counted once; the brighter star is called the primary.

The upper limit of 240" contains 98.4 per cent of the 96,191 binaries.

## 3. Samples

- **T2 (all pairs; primary test).** All optical pairs of the star table (about 4.6 x 10^8 pairs).
- **T1 (matched centres; consistency test).** The optical pairs whose primary is the primary of one of the
  96,191 binaries of the independently selected 10-80 kAU sample (about 1.4 x 10^6 pairs). These pairs sample
  the very positions, primaries and stellar densities of the binary sample.
- T1 for the primaries of the 2-10 kAU control sample (130,633 binaries), for information.

## 4. Estimator

The five-parameter quadrupole fit of the main analysis (function `quad_fit`), evaluated from accumulated
normal equations. For cell k (defined below) let F_k and r_k be the matrix and the right-hand side of the
unweighted fit of the optical pairs in the cell, and N_k their number.

Matching by weights. The optical pairs are weighted such that their distribution over the cells equals that
of the binaries: w_k = f_k / N_k, where f_k is the fraction of the binaries (8" <= theta < 240") in cell k.
Cells with N_k < 20 are left out and the weights renormalised; the fraction of the binaries represented by
the cells used is reported. If it falls below 0.99 for the primary quantity, the bins of the primary
magnitude are merged. The estimate is

    q = A^-1 r,   A = sum_k w_k F_k,   r = sum_k w_k r_k,
    Cov(q) = (1/2) A^-1 (sum_k w_k^2 F_k) A^-1,       Q_zz = -(q_xx + q_yy).

Cells:
- T2: angular separation (8, 11, 15, 21, 30, 42, 60, 85, 120, 170, 240 arcsec) x G magnitude of the fainter
  star (<15, 15-16, 16-17, 17-18, >=18) x |b| of the primary (0-15, 15-30, 30-60, 60-90 deg) x G magnitude
  of the primary (<12, 12-14, 14-16, >=16): 800 cells.
- T1: angular separation x G magnitude of the fainter star (50 cells); position and primary are matched by
  construction.

Errors. In addition to the formal covariance a jackknife over 48 sky regions is computed (24 sectors of
15 deg in Galactic longitude in each Galactic hemisphere, assigned by the primary; weights kept fixed). The
error used in the decision rule is the larger of the formal and the jackknife error.

## 5. Decision rule

Primary quantity: Q_zz of T2 with weights matched to the 10-80 kAU binary sample; q_opt +/- sigma_opt.
Reference: one fifth of the alignment of the binaries, 0.0021.

- **A (no alignment of unrelated pairs):** |q_opt| + 2 sigma_opt <= 0.0021. Detection, cross-matching,
  astrometric solution and quality cuts are then excluded as the origin of the alignment: an effect acting
  on unrelated pairs accounts for less than one fifth of it.
- **B (alignment of unrelated pairs present):** |q_opt| - 2 sigma_opt > 0.0021. The alignment of the
  binaries is then reported with the correction Q_zz(binaries) - q_opt, and the dependence of q_opt on the
  angular separation is examined: a loss of close neighbours is expected to decrease with separation, an
  anisotropy of the stellar surface density (extinction, clusters) to increase with it. Such a result would
  not by itself establish a detection artefact, because unrelated pairs also trace the structure of the
  surface density, which bound pairs do not.
- **C (undecided):** otherwise; the bound |q_opt| + 2 sigma_opt is reported.

Consistency test: Q_zz of T1 (weights matched in angular separation and magnitude of the fainter star). It
is reported together with its distance from zero and from -0.0104 in units of its error. T1 is expected to
be compatible with zero within 3 sigma if outcome A holds.

## 6. Quantities reported without a decision attached

1. Q_xx - Q_yy for T2 and T1 (the component that carries the MOND signature).
2. T2 with weights matched to the 2-10 kAU control sample; T1 for the control sample.
3. T2 in bins of angular separation, of |b|, of the magnitude of the fainter star and of the magnitude of
   the primary (weights matched in the remaining variables).
4. The two bins 2"-4" and 4"-8" (unweighted), below the limit of the binary sample.
5. The unweighted fit of all optical pairs with 8" <= theta < 240".
6. The quadrupole component along the ecliptic pole, as a diagnostic of effects tied to the scanning pattern.

## 7. Validation required before the measurement

1. The grid search returns exactly the pairs found by a direct search over the complete star table, for
   100 test primaries including the regions of both Galactic poles and the meridian l = 0.
2. The accumulated normal equations reproduce `quad_fit` on the 96,191 binaries.
3. A synthetic sky (stars at uniformly distributed random positions, parallaxes, proper motions and
   magnitudes drawn from the star table) gives a quadrupole compatible with zero (chi^2 of the five
   components below 20.5, i.e. p > 0.001).
4. Pairs with a known alignment injected into the synthetic sky are recovered: the five components agree
   with the expectation (chi^2 below 20.5).

## 8. Scope of the test

The test addresses effects that act on pairs of sources irrespective of their physical association:
detection, cross-matching, astrometric solution, quality cuts, and the anisotropy of the stellar surface
density. It does not address the selection of bound pairs by parallax and proper motion, which is covered by
the injection test and by the comparison of two selection methods, and it says nothing about the physical
origin of the alignment.

## 9. What is not changed after the measurement

Definition of the optical pairs, cells, weights, thresholds and the decision rule stay as written. Any
additional analysis of the optical pairs is labelled exploratory.
