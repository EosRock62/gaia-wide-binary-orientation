# Analysis plan: plane alignment of wide binaries in an independently selected Gaia DR3 sample

Fixed on 23 November 2026, before any orientation statistic of the new sample was computed.
The SHA-256 checksum of this file is recorded in `independent_selection_plan_2026-11-23.sha256`.

## 1. Purpose

The orientation analysis of the El-Badry, Rix & Heintz (2021) catalogue showed that separation vectors of
pairs with projected separations of 10-80 kAU lie preferentially parallel to the Galactic plane
(Q_zz = -0.0105 +/- 0.0019 within 1 kpc; -0.0102 +/- 0.0027 in the replication sample beyond 1 kpc;
weighted mean -0.0104 +/- 0.0016). Both samples were selected with the same method. This plan specifies a
test of whether the signal survives when the pairs within 1 kpc are selected directly from the Gaia DR3
source table with a different procedure: hard astrometric cuts, a chance-alignment estimate from a shifted
copy of the star table, and class-wise purity control. The new sample is drawn from the same Gaia DR3
astrometry and overlaps with the published catalogue; the test addresses the selection procedure, not the
underlying measurements.

## 2. Star table

Source: `gaiadr3.gaia_source` (ESA Gaia archive, TAP), query condition
`parallax > 1 AND parallax_over_error > 5 AND phot_g_mean_mag < 19` (53,019,526 sources).
Additional cuts applied locally: `ruwe < 1.4`; finite proper motions.

## 3. Pair criteria (all symmetric in the two stars, none depends on the position angle)

For two stars with parallaxes p1, p2 (mas), errors e1, e2, and angular separation theta:

1. Weighted mean parallax pbar = (p1/e1^2 + p2/e2^2)/(1/e1^2 + 1/e2^2); projected separation
   s = theta["] * 1000/pbar AU. Required: 2,000 <= s < 80,000 AU and theta >= 8".
2. Parallax consistency: |p1 - p2| <= 3 sqrt(e1^2 + e2^2) + pbar^2 * (2 s / 206,264.8 AU) / 1000
   (the last term allows for a line-of-sight separation of up to 2 s).
3. Proper motions: the two proper-motion vectors are compared as three-dimensional tangent vectors
   projected onto the plane perpendicular to the mean direction of the pair. With
   dv = 4.74047 |dmu| / pbar km/s and its uncertainty
   sig_dv = 4.74047 sqrt[(e_pmra1^2 + e_pmdec1^2 + e_pmra2^2 + e_pmdec2^2)/2] / pbar,
   required: dv <= 1.5 v_c + 2 sig_dv and sig_dv <= 0.8 km/s,
   where v_c = 29.7847 sqrt(M_tot/s) km/s (M_tot in solar masses, s in AU) and M_tot is the sum of the
   component masses estimated from the absolute G magnitude with the main-sequence relation of Pecaut &
   Mamajek (table version 2022.04.16); objects below the line M_G = 3.25 (BP-RP) + 9.625 are treated as
   white dwarfs of 0.6 solar masses. This is the mass assignment used in the main analysis.
4. Environment: the number of stars of the star table within a projected radius of 5 pc around the
   brighter component, with parallax consistent within 3 sigma and tangential velocity difference below
   5 km/s, must not exceed 30 (removes clusters and moving groups).
5. Multiplicity: pairs that share a star with another pair surviving steps 1-4 are removed.

The pair search itself is validated before unblinding by (i) comparison with a brute-force search on sky
patches (identical candidate lists required) and (ii) an injection test: synthetic companions with isotropic
orientations are added to the star table and the complete pipeline is run. Unblinding requires that every
injected pair that satisfies criteria 1-3 by direct evaluation is returned by the search, and that the
recovered injected pairs give |Q_zz| < 2 sigma and |Q_xx - Q_yy| < 2 sigma.

## 4. Chance alignments

A shifted copy of the star table is created by displacing each star by an arc
Delta = max(0.5 deg, 4 * 80" * p[mas]): along Galactic longitude for |b| <= 80 deg (dl = Delta/cos b), and
along its meridian towards lower |b| for |b| > 80 deg. The arc always exceeds the largest search radius of
the star, so that a true companion cannot be recovered as a cross pair. Proper motions are carried along
as Galactic components. The search is repeated between the original
table (first star) and the shifted table (second star), with the same criteria; criterion 4 is evaluated
around the original star; criterion 5 is applied in the form: the original star is in no real candidate
pair and in no second cross pair, and the unshifted counterpart of the shifted star is in no real candidate
pair and its shifted image is in no second cross pair. The expected number of chance alignments in the
real pair list equals one half of the number of cross pairs (every unordered pair of unrelated stars is
represented twice in the cross search).

## 5. Purity control by classes (blind to orientation)

Pairs are assigned to classes defined by
- separation: 2-5, 5-10, 10-20, 20-40, 40-80 kAU;
- sig_dv: 0-0.05, 0.05-0.1, 0.1-0.2, 0.2-0.4, 0.4-0.8 km/s;
- Galactic latitude: |b| < 15 deg, 15-30 deg, >= 30 deg.

A class is retained if it contains at least 100 candidate pairs and its estimated chance fraction
f = (N_cross/2)/N_cand does not exceed 0.20. The list of retained classes is written to a file and its
checksum recorded before any orientation statistic is computed. The analysis sample is the union of the
retained classes.

## 6. Measurement and decision rule

Estimator: the unweighted five-parameter quadrupole fit used for the discovery (function `quad_fit`),
Q_zz = -(Q_xx + Q_yy). The chance-alignment correction is Q_corr = Q_obs/(1 - f_tot), with f_tot the
estimated chance fraction of the sample; the error is scaled by the same factor. If the cross pairs
themselves show a non-zero quadrupole (more than 2.5 sigma), their value is subtracted according to
Q_corr = (Q_obs - f_tot Q_cross)/(1 - f_tot).

Primary quantity: Q_zz,corr of all retained pairs with 10 <= s < 80 kAU.
- Confirmed: Q_zz,corr < 0 with at least 3 sigma, and |Q_zz,corr - (-0.0104)| <= 2.5 sqrt(sig^2 + 0.0016^2).
- Not confirmed: |Q_zz,corr| < 2 sigma and |Q_zz,corr - (-0.0104)| > 2.5 sqrt(sig^2 + 0.0016^2).
- Otherwise: undecided.

Secondary quantities (reported, no decision attached):
1. Q_zz,corr of the control range 2-10 kAU (expectation from the published catalogue: compatible with zero).
2. Q_zz,corr in the three separation bins 10-20, 20-40, 40-80 kAU.
3. Q_zz and Q_xx - Q_yy of the cross pairs in the retained classes (null test).
4. Overlap with the published catalogue (R_chance_align < 0.1): fraction of the new pairs contained in it,
   and Q_zz separately for common pairs and for pairs found only by the new selection.
5. Q_xx - Q_yy of the 10-80 kAU sample (QUMOND template expectation +0.060 for template weights; reported
   as an exploratory cross-check of the main MOND result).

## 7. What is not changed after unblinding

Cuts, classes, thresholds and the decision rule stay as written. Any additional analysis of the new sample
is labelled exploratory.
