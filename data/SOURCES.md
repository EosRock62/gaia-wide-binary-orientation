# Sources of the data

The catalogues are public. They are not part of this package because of their size (about 2.2 GB for the four
catalogue files and about 2.2 GB for the Gaia DR3 star table).

## Catalogue files (Zenodo)

For `reproduce/run_data_chain.sh` the four files are downloaded unchanged into one directory. The MD5 checksums below
agree with those given in the Zenodo records (retrieved on 22 November 2026); they are also listed in `MD5SUMS.txt` and
are checked by the script.

| File | Size (bytes) | MD5 | Source |
|---|---|---|---|
| `all_columns_catalog.fits.gz` | 1,419,826,533 | `9644d53f056758fb2ab1d3d04a45e25d` | Zenodo record 4435257 |
| `all_columns_catalog_shift.fits.gz` | 354,073,286 | `dd34343c5a3947f5db0fbb79b85f4622` | Zenodo record 4435257 |
| `wide_binaries_5kpc_clean.fits.gz` | 299,835,622 | `2359077f0049cbafbd459ebead6a028e` | Zenodo record 17957444 |
| `CleanedWB_EDR3_Prlx300pc_Gmag20_20230111_Size73087_ZenodoSample.csv` | 170,948,678 | `f6f51ed4031f78770fca7e69be3fc3a1` | Zenodo record 7629240 |

1. **Discovery catalogue and chance pairs.** Record "Wide binaries from Gaia eDR3", K. El-Badry, published
   13 January 2021, https://doi.org/10.5281/zenodo.4435257. Paper: El-Badry, Rix & Heintz (2021), "A million binaries
   from Gaia eDR3: sample selection and validation of Gaia parallax uncertainties", MNRAS 506, 2269.
   `all_columns_catalog.fits.gz`: 1,817,594 candidate pairs from Gaia EDR3 within about 1 kpc.
   `all_columns_catalog_shift.fits.gz`: 517,993 chance pairs from the same search with artificially displaced positions.
2. **5 kpc catalogue (replication).** Record "Gaia Wide Binaries (5 kpc)", C. Shariat, published 16 December 2025,
   https://doi.org/10.5281/zenodo.17957444. Paper: Shariat, El-Badry & Bhattacharjee (2026), Open Journal of
   Astrophysics 9; arXiv:2510.08675. The record asks users to cite El-Badry et al. (2021) as well.
   `wide_binaries_5kpc_clean.fits.gz`: 1,730,237 pairs from Gaia DR3 within 5 kpc with chance-alignment probability
   below 0.1; according to the record constructed with the method of the 2021 catalogue.
3. **Catalogue from a different search method (cross-check).** Record "Catalogue of Wide Binaries from GAIA EDR3",
   C. Pittordis & W. Sutherland, published 16 February 2023, https://doi.org/10.5281/zenodo.7629240. Paper: Pittordis &
   Sutherland (2023), "Wide Binaries from GAIA EDR3: preference for GR over MOND?", Open Journal of Astrophysics 6;
   arXiv:2205.02846. Table with 73,087 pairs (G < 17, distance below 300 pc, Galactic latitude above 15 degrees).

## Gaia DR3 star table (ESA Gaia archive)

The independent selection and the null test with unrelated pairs of stars (Sections 7 and 8 of the paper) use all
sources of `gaiadr3.gaia_source` with

    parallax > 1 AND parallax_over_error > 5 AND phot_g_mean_mag < 19

(53,019,526 sources; columns source_id, ra, dec, parallax, parallax_error, pmra, pmdec, pmra_error, pmdec_error,
phot_g_mean_mag, bp_rp, ruwe). `code/gaia_download.py` retrieves them from the TAP service of the archive
(https://gea.esac.esa.int/tap-server/tap) in 192 queries, one per HEALPix level-2 pixel; the table was retrieved on
23 November 2026. Reference: Gaia Collaboration, Vallenari et al. (2023), A&A 674, A1.

## Mass table (included)

`EEM_dwarf_UBVIJHK_colors_Teff_2022.04.16.txt`: "A Modern Mean Dwarf Stellar Color and Effective Temperature Sequence"
by E. Mamajek, version 2022.04.16, http://www.pas.rochester.edu/~emamajek/EEM_dwarf_UBVIJHK_colors_Teff.txt
(MD5 `afa3e0c8b249e8b9511b917c03aceb84`). As requested in the file, the reference is Pecaut & Mamajek (2013), ApJS 208, 9.
The file is included because the table on the web is revised from time to time and the analysis depends on the version.

## Acknowledgement

All catalogues are based on data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia),
processed by the Gaia Data Processing and Analysis Consortium (DPAC).
