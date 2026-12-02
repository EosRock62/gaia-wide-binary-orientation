# Analysis plan: orientation test of wide binaries

*English translation. The plan was written in German; SHA-256 of the German original:
`b1b203e3f401604d316b322784dddad4b8d0802150622a2a7068a113b6e16e5b`.*

**Fixed on 22 November 2026, 17:53 CET, before the first look at the orientation data.**
Up to this time only sample sizes had been read from the catalogue, no position angles and no quantity derived from them.

## 1. Question

Wide binaries (separation of the two stars above about 7,000 astronomical units) are the most direct test of whether gravity deviates from Newton's law at very low accelerations. Previous work compares the velocities with the prediction and has disagreed about the result since 2023; the disagreement hinges on undetected triple systems.

This test uses a different prediction, which is independent of triple systems, masses and velocities:

- **Newton:** the separation vectors of the binaries point in all directions with equal frequency.
- **MOND with an external field (QUMOND/AQUAL):** the gravitational field of the Milky Way makes the potential of every wide binary direction dependent. It is deeper along the direction to the Galactic centre than perpendicular to it. The separation vectors must therefore align preferentially with the direction to the Galactic centre, only above the MOND radius r_M and more strongly with increasing separation.

## 2. Data

Catalogue of wide binaries from Gaia EDR3 by El-Badry, Rix & Heintz (2021), Zenodo record 4435257:
`all_columns_catalog.fits.gz` (MD5 9644d53f056758fb2ab1d3d04a45e25d, 1,817,594 pairs) and the associated catalogue of pure chance pairs `all_columns_catalog_shift.fits.gz` (MD5 dd34343c5a3947f5db0fbb79b85f4622).
Masses from the absolute magnitude via the main-sequence table of Pecaut & Mamajek (version 2022.04.16); white dwarfs are assigned 0.6 solar masses throughout.

## 3. Main sample S1 (fixed)

- chance-alignment probability from the catalogue: R_chance_align < 0.1
- angular separation of the two stars at least 8 arcseconds (excludes the range in which Gaia resolves close pairs in a direction-dependent way)
- scaled separation x = s / r_M between 0.1 and 8, with r_M = 7,029 AU × sqrt(total mass in solar masses), a0 = 1.2 × 10⁻¹⁰ m/s²
- no further cuts

Expected size (counted blind): 293,741 pairs, of which 131,556 have x ≥ 1.

## 4. Statistic

For every pair and every axis e (unit vector):

X = (ŝ·e)² − (1 − (n̂·e)²)/2

ŝ is the direction of the separation vector on the sky, n̂ the line of sight. For random position angles the expectation of X is exactly zero at every position on the sky, independently of the sky distribution of the sample. Axes: x = Galactic centre (l = 0°, b = 0°), y = direction of rotation (l = 90°), z = north Galactic pole.

## 5. Predictions (from our own calculation, before inspection of the data)

Field solution: QUMOND field of a point mass in the external field g_e = 1.785 a0, simple interpolating function; checked against the analytic asymptotic form, the total phantom mass (0.42282 against 0.42282) and the vanishing self-force. Orbit integration of 150,000 orbits each; reproduces the known increase of the orbital velocity by 20 %.

Predicted mean of X along the axis to the Galactic centre (template ε₀):

| x = s/r_M | 0.1–0.6 | 0.6–0.8 | 0.8–1.0 | 1.0–1.25 | 1.25–1.5 | 1.5–2.0 | 2.0–2.5 | 2.5–3.2 | 3.2–4.0 | 4.0–5.5 | 5.5–8.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MOND: ε₀ | 0 | 0.0018 | 0.0037 | 0.0067 | 0.0092 | 0.0119 | 0.0142 | 0.0152 | 0.0148 | 0.0161 | 0.0163 |
| Newton | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

For the axes y and z MOND predicts −ε₀/2 each.

The template is the smallest of the computed variants. A different interpolating function (McGaugh–Lelli–Schombert), a different mass ratio, superthermal eccentricities, a steeper separation distribution and an external field co-rotating with the Galaxy give 1.0 to 1.7 times the template.

Newtonian tides of the Milky Way: ratio of the quadrupole strengths tide/MOND about 1:300 at 30,000 AU; expected contribution to X below 0.001 for x < 4. A simulation of this is running and will be reported with the result.

## 6. Main test and decision rule

Amplitude A relative to the template:

A = Σ ε₀(x_i) X_i / Σ ε₀(x_i)² h_i, with h_i = (15/8)(1 − (n̂_i·e)²)²

Error from the known variance of X under isotropy, (1 − (n̂·e)²)²/8, and in addition by bootstrap. Expected error (computed blind): σ_A = 0.061.

- **A = 0:** Newton. **A between 1.0 and 1.7:** MOND with an external field.
- **Prediction rejected** if A + 3 σ_A < 0.5.
- **Indication of the effect** if A ≥ 0.5 with at least 5 σ, the amplitude grows with x and all control tests are passed. Even then the result counts as robust only after confirmation with Gaia DR4.
- Otherwise: undecided.

In addition: free fit of the complete orientation quadrupole (five components) without prescribing an axis. MOND expects Q_xx = +0.040, Q_yy = Q_zz = −0.020 and a principal axis towards the Galactic centre.

## 7. Control tests (fixed)

- C1: chance pairs from the shifted catalogue, same analysis – must give zero.
- C2: close pairs (x < 0.6) – must give zero in both theories.
- C3: close pairs, reweighted to the same distribution of angular separations as the wide pairs – separates a Gaia effect from a physical one.
- C4: axis scan over the whole sky, and axes towards the north celestial pole and the ecliptic pole (scanning pattern of Gaia).
- C5: sub-samples: R < 0.01; distance below 300 pc, below 500 pc, above 500 pc; Galactic latitude; north/south; l below/above 180°; ecliptic latitude; main-sequence pairs only; local source density; total mass; angular separation ≥ 20 arcseconds; without the angular cut.

## 8. Secondary test

Relation between scaled velocity and orientation: slope b of ln(ṽ) against X_x for x ≥ 1.5 in a quality sample (distance below 300 pc, RUWE < 1.4, velocity error below 30 %, ṽ < 3). MOND: b = 0.06 to 0.09; Newton: 0. Expected sensitivity low (about 1 to 2 σ); does not count towards the decision.

## 9. Limitations

- The prediction holds for the field theories QUMOND and AQUAL. Other formulations of MOND may differ.
- The two-body problem is approximated in the transition region (x around 1); the prediction for x ≥ 2 is hardly affected.
- The direction of the external field is approximated by the direction to the Galactic centre as seen from the Sun (error below 7° within 1 kpc).
- The time stamp of this plan is an internal one; the plan was not registered externally.

## 10. Checksums of the analysis code (SHA-256)

- wbpa.py: 5e26b742aa6bacc68a49db38cf0134aef4a1807d0789ad55053d072ba40c8cd2
- prep_data.py: 44c67a24fa4f6774810acacac77be19896235f179396e2aff8df7268753421e0
- run_pilot.py: f604cebbc07f3eb299a0e9f87cc5b565675c74a02f704a79c5cd3b0cf601f9b7
- orbits.py: 56bdf924f0287010b77ff82923c74dd6118fdb9a92201686ba9c749fdf088ca7
- qumond_field.py: 49e35c9831d64dffa8d349bea74160a99f4ee9bcd7d5711862377dc75a267664
