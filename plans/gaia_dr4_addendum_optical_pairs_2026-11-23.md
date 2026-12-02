# Addendum to the analysis plan for Gaia DR4: null test with unrelated pairs of stars

Fixed on 23 November 2026, after the optical-pair test on Gaia DR3 had been evaluated and before the release
of Gaia DR4. The SHA-256 checksum of this file is recorded in `SHA256SUMS_plans.txt`.

The null test of `optical_pairs_null_test_plan_2026-11-23.md` is repeated on the Gaia DR4 star table (the
table of item 1 of `gaia_dr4_analysis_plan_2026-11-23.md`) with unchanged definitions:

1. Optical pairs: 2" <= theta < 240", unrelated by parallax (4 sigma, 5 pc) or by proper motion (4 sigma,
   10 km/s), as in Section 2 of that plan.
2. Samples: T2 (all optical pairs) and T1 (the optical pairs around the primaries of the DR4 binaries with
   10-80 kAU).
3. Estimator, cells, weights (matched to the DR4 binary sample with 10-80 kAU), jackknife regions and the
   validation steps as in Sections 4 and 7 of that plan.
4. Decision rule as in Section 5 of that plan, with the same reference of 0.0021: outcome A if
   |q_opt| + 2 sigma_opt <= 0.0021, outcome B if |q_opt| - 2 sigma_opt > 0.0021, otherwise undecided.
5. Reported without a decision: the quantities of Section 6 of that plan, in particular the bins 2"-4" and
   4"-8" and the quadrupole component along the ecliptic pole. In DR3 these bins show the scanning pattern of
   Gaia (component along the ecliptic pole +0.0160 +/- 0.0025 and +0.0035 +/- 0.0012). With the larger number
   of scan directions of DR4 a smaller amplitude is expected; this expectation is recorded here and no
   decision is attached to it.
