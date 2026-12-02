# Supplementary plan: sense of rotation and orbital planes of wide binaries

*English translation. The plan was written in German; SHA-256 of the German original:
`73e09b787355e4490e25116c3ff454c6e7f00b1a401fc193e4892cdf46009fdd`.*

**Fixed on 22 November 2026, 20:40 CET.**
State of knowledge at this time: the directions of the separation vectors have been analysed (main plan of the same day). Not yet inspected are the signs and directions of the relative motion of the pairs; only sample sizes and measurement errors are known for them.

## Occasion

The main test has produced a finding that was not looked for: the widest pairs lie preferentially parallel to the plane of the Milky Way (Q_zz = −0.017 ± 0.004 for s/r_M between 2.5 and 8). My tidal calculation without stellar encounters gives only about −0.002. This supplementary plan lays down how the finding is examined further.

## T1 – Sense of rotation relative to the rotation of the Milky Way

- Statistic: sign σ of the line-of-sight component of the orbital angular momentum, (s × v)·n. Estimator for the dipole of the angular-momentum directions along an axis e: d = 2 Σ σ (n·e) / Σ (n·e)².
- Sign: d_z > 0 means angular momentum preferentially towards the north Galactic pole, i.e. revolution against the rotation of the Milky Way.
- Sample: main sample S1, in addition the transverse component of the relative motion measured with at least 2 standard errors.
- Ranges: s/r_M 0.1–0.6; 0.6–1.5; 1.5–8. The axes x and y serve as controls.
- Expectation: 0 without a preferred direction. Newton with tides (own simulation, 5 billion years): +0.02 ± 0.01 for 1.5–8, i.e. a small excess of counter-rotating pairs; 0 for closer pairs.
- Expected measurement errors (computed blind): 0.019 / 0.021 / 0.035.
- Rule: "noteworthy" only from 4 standard errors in one range with unremarkable control axes. The sensitivity is not sufficient to see the tidal expectation; the test can only find a large surprise.

## T2 – Do the orbital planes lie parallel to the plane of the Milky Way?

- Statistic: γ is the angle on the sky between separation vector and relative motion. If the orbital planes lie preferentially in the plane of the Milky Way, orbits are seen face-on at the Galactic poles (sin²γ large) and edge-on near the plane (sin²γ small).
- Estimator: slope of sin²γ against P2(sin b) = (3 sin²b − 1)/2.
- Sample: S1, total relative motion measured with at least 3 standard errors (reported in addition: at least 6).
- Expectation: 0 without alignment. If the finding of the main test is an alignment of the orbital planes (toy model, strength 0.2, gives Q_zz = −0.016): slope +0.012 for 1.5–8, diluted by measurement noise.
- Expected measurement error for 1.5–8: about 0.007. The test therefore has only little discriminating power (1 to 1.5 standard errors) and counts as an indication, not as a decision.
- Rule: "indication of aligned orbital planes" from +3 standard errors.

## T3 – Dissection of the finding (exploratory, list fixed in advance)

Q_zz and Q_xx − Q_yy of the separation vectors
- by physical separation: 2–5, 5–10, 10–20, 20–40, 40–80, 80–200 thousand AU;
- by extended scaled separation: 8–12, 12–20, 20–40;
- for 1.5–2.5 and 2.5–8, each split by: tangential velocity relative to the local standard of rest (thirds; proxy for age), height above the plane (thirds), total mass, type of star, chance-alignment probability, distance, Galactic latitude;
- chance pairs for comparison.

These splits are exploratory. Individual deviations below 3 standard errors do not count.

## Model calculation intended to explain the finding

Newtonian orbits with the Galactic tidal field and fly-bys of field stars, started at 20:38, parameters fixed in advance:
- field stars: 0.1 per cubic parsec, 0.5 solar masses each; relative velocities Gaussian with (49.5; 31.1; 24.0) km/s towards the centre, along rotation, perpendicular to the plane;
- tides: orbital period 220 million years, vertical oscillation 84 million years;
- 20,000 pairs, orbit sizes 1.2 to 12 r_M uniform in the logarithm, superthermal eccentricities, 5 billion years, analysed from 2 to 5 billion years;
- impact parameters up to four times the instantaneous separation (at least 0.3 pc, at most 2 pc), impulse approximation.

Rule: the finding counts as **explained** if in the ranges 2.5–4 and 4–8 the calculation lies within 2 standard errors (measurement and calculation combined) of the measurement in each. Otherwise it counts as **not explained by this model**; this is then an open question and not yet evidence for new physics, because gas clouds, the age distribution and the formation of the pairs are missing in the model.

## Checksums (SHA-256)

- wbspin.py: 77180ef0ab27d9c0493de665228e82d6cbe1425abbb1729047c213ea143ff495
- velgeom.py: 90eae9fe97477545298e790292e69974ca2150b97a8f37a72718bade3ea5a4d6
- prep2_vel.py: 929ca3ac3699b15f60599f16492ee6befa13ecd063546f616dab3d17ad33ea2f
- orbits_enc.py: 29b3af0685fee8a74ddb73227878595b808dfcdfdbed4cfb2ef83a1ed2ddfba9
- run_sim_E.py: 437d2ddb8b503a4ba12d92087643cc99b3c30106db8cf7b50f91522e99b2091e
- run_tests2.py: a31b041071c9c63e2b8db6986bd3a064e3d505d32ca734131f18b807c8d7087f
