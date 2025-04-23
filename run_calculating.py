import numpy as np
from tqdm import tqdm
from astropy.table import Table
import argparse
import os
import astropy.units as u
from astropy.table import QTable
from lsst.ts.wep.utils import makeDense, makeSparse, convertZernikesToPsfWidth
from copy import copy


def main(rowmin, rowmax):
    rowmin = rowmin[0]
    rowmax = rowmax[0]
    print(type(rowmin))
    if rowmin >= rowmax:
        print(f"{rowmin} >= {rowmax}, adjust input values")
    # read the test results
    fname = "/sdf/data/rubin/user/scichris/WORK/sitcomtn-156/u_scichris_aosBaseline_danish1_donutQualityTable_N_donuts_select_summary_0-5166.txt"
    test_results = Table.read(fname, format="ascii")
    m = (test_results["n_stamps_extra_use"] > 9) * (
        test_results["n_stamps_intra_use"] > 9
    )
    print(
        f"{np.sum(m)} / {len(m)} have at least 10 used donuts in both extra- and intra- focal detector "
    )
    print(f"Processing  rows {rowmin}:{rowmax} of {np.sum(m)}")

    stacking_out_dir = "/sdf/group/rubin/shared/scichris/DM-47822_stacking_comcam/stacking_per_visit_det_ndonut_new/"
    col0_visit = []
    col1_det = []
    col2_ndonuts = []
    # col3_zk_pairing = []
    col4_zk_stacking = []
    # col5_rms_diffs_nm = []
    # col6_rms_diffs_asec = []
    col7_method = []
    col8_mags = []
    col9_med_mag = []

    missing_fnames = []
    error_fnames = []
    stacking_results = {}
    i = 0
    for row in tqdm(test_results[m][rowmin:rowmax], desc="Processing..."):
        visit = row["visit"]
        det = row["detector"]
        stacking_results[visit] = {}
        stacking_results[visit][det] = {}
        for ndonut in range(1, 11):
            visit_det_donut_fname = os.path.join(
                stacking_out_dir, f"stacking_results_{visit}_{det}_{ndonut}.npy"
            )
            stacking_results[visit][det][ndonut] = {}

            # Just read the magnitude of all used donuts, and stacked zk per stacking method
            if os.path.exists(visit_det_donut_fname):
                try:
                    file_content = np.load(
                        visit_det_donut_fname, allow_pickle=True
                    ).item()
                except Exception as e:
                    print(f"Error loading {visit_det_donut_fname}: \n {e}")
                    error_fnames.append(visit_det_donut_fname)
                # only magnitude of used donuts
                stacking_results[visit][det][ndonut]["mags_used_extra_donuts"] = (
                    file_content["mags_used_extra_donuts"][:ndonut]
                )

                # store the zernike results in nm  for ease of comparison
                for method in file_content["stacking_results"].keys():
                    zk_st_nm = file_content["stacking_results"][method]["zk_um"] * 1000
                    stacking_results[visit][det][ndonut][method] = zk_st_nm
                    col0_visit.append(visit)
                    col1_det.append(det)
                    col2_ndonuts.append(ndonut)
                    col4_zk_stacking.append(zk_st_nm)
                    col7_method.append(method)
                    mags = file_content["mags_used_extra_donuts"][:ndonut].data
                    col8_mags.append(mags)
                    col9_med_mag.append(np.median(mags))

            else:
                print(i, visit_det_donut_fname, " is not available")
                missing_fnames.append(visit_det_donut_fname)

            i += 1
    # Print missing fnames
    if len(missing_fnames) > 0:
        print("These filenames were missing:")
        print(missing_fnames)
        np.savetxt(
            f"missing_fnames_rows_{rowmin}-{rowmax}.txt",
            missing_fnames,
        )

    # Print error fnames: perhaps need to rerun
    if len(error_fnames) > 0:
        print("These filenames caused reading error:")
        print(error_fnames)
        np.savetxt(
            f"error_fnames_rows_{rowmin}-{rowmax}.txt",
            error_fnames,
        )

    # put together these as an astropy table to make it easier
    stacking_results_table = QTable(
        {
            "visit": col0_visit,
            "det": col1_det,
            "ndonuts": col2_ndonuts,
            "zk_stacking": col4_zk_stacking * u.nm,
            "method": col7_method,
            "mag_ndonuts": col8_mags,
            "med_mag_ndonuts": col9_med_mag,
        }
    )

    fname = os.path.join(
        "/sdf/data/rubin/user/scichris/WORK/sitcomtn-158/",
        f"stacking_table_rows_{rowmin}-{rowmax}.txt",
    )
    stacking_results_table_save = copy(stacking_results_table)
    for col in stacking_results_table_save.colnames:
        if isinstance(
            stacking_results_table_save[col][0], np.ndarray
        ):  # Check if column contains arrays
            stacking_results_table_save[col] = [
                str(x) for x in stacking_results_table_save[col]
            ]

    stacking_results_table_save.write(fname, format="ascii", overwrite=True)
    print(f"Saved as {fname}")

    # read the pairing results
    fname = os.path.join(
        "/sdf/data/rubin/user/scichris/WORK/sitcomtn-158",
        "u_scichris_aosBaseline_tie_danish_zernikes_tables_574_binning_1.npy",
    )
    pairing_results = np.load(fname, allow_pickle=True).item()

    # combine all results as an astropy table
    col0_visit = []
    col1_det = []
    col2_ndonuts = []
    col3_zk_pairing = []
    col4_zk_stacking = []
    col5_rms_diffs_nm = []
    col6_rms_diffs_asec = []
    col7_method = []
    col8_median_mag = []

    for row in stacking_results_table:
        visit = row["visit"]
        det = row["det"]
        ndonut = row["ndonuts"]
        method_stacking = row["method"]

        # read the results of pairing
        nmin = 1  # the 0th row is the average of all used donuts
        nmax = nmin + ndonut

        # the median for N used donuts
        median_mag_n_donuts = row["med_mag_ndonuts"]

        method_pairing = "tie1" if "tie" in method_stacking else "danish1"

        # read the pairing results
        zernikes_all = pairing_results[visit][method_pairing][det]

        # select only those zernikes that were actually used
        zernikes = zernikes_all[zernikes_all["used"]]
        zk_cols = [col for col in zernikes.columns if col.startswith("Z")]
        zk_modes = [int(col[1:]) for col in zk_cols]

        # Calculate the final average of N donut pairs  for pairing,
        # convert to asec
        rows = zernikes[nmin:nmax]
        zk_fit_median_nm = [np.median(rows[col].value) for col in zk_cols]
        zk_fit_median_nm_dense = makeDense(zk_fit_median_nm, zk_modes)
        zk_fit_median_asec_dense = convertZernikesToPsfWidth(
            1e-3 * zk_fit_median_nm_dense
        )
        zk_fit_median_asec = makeSparse(zk_fit_median_asec_dense, zk_modes)

        # Convert the sparse stacking results to asec
        zk_st_nm = row["zk_stacking"]
        zk_st_nm_dense = makeDense(zk_st_nm, zk_modes)
        zk_st_asec_dense = convertZernikesToPsfWidth(1e-3 * zk_st_nm_dense)
        zk_st_asec = makeSparse(zk_st_asec_dense, zk_modes)

        rms_diff_nm = np.sqrt(
            np.mean(np.square(np.array(zk_fit_median_nm) - np.array(zk_st_nm)))
        )

        rms_diff_asec = np.sqrt(
            np.mean(np.square(np.array(zk_fit_median_asec) - np.array(zk_st_asec)))
        )

        col0_visit.append(visit)
        col1_det.append(det)
        col2_ndonuts.append(ndonut)
        col3_zk_pairing.append(zk_fit_median_nm)
        col4_zk_stacking.append(zk_st_nm)
        col5_rms_diffs_nm.append(rms_diff_nm)
        col6_rms_diffs_asec.append(rms_diff_asec)
        col7_method.append(method_stacking)
        col8_median_mag.append(median_mag_n_donuts)

    stacking_pairing_table = QTable(
        {
            "visit": col0_visit,
            "det": col1_det,
            "ndonuts": col2_ndonuts,
            "zk_pairing": col3_zk_pairing * u.nm,
            "zk_stacking": col4_zk_stacking * u.nm,
            "rms_diff_nm": col5_rms_diffs_nm * u.nm,
            "rms_diff_asec": col6_rms_diffs_asec * u.arcsec,
            "method": col7_method,
            "median_mag_ndonuts": col8_median_mag,
        }
    )

    fname = os.path.join(
        "/sdf/data/rubin/user/scichris/WORK/sitcomtn-158/",
        f"stacking_pairing_table_rows_{rowmin}-{rowmax}.txt",
    )

    for col in stacking_pairing_table.colnames:
        if isinstance(
            stacking_pairing_table[col][0], np.ndarray
        ):  # Check if column contains arrays
            stacking_pairing_table[col] = [str(x) for x in stacking_pairing_table[col]]

    stacking_pairing_table.write(fname, format="ascii", overwrite=True)
    print(f"Saved as {fname}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run aggregation for stacking results and comparison to pairing."
    )

    parser.add_argument(
        "--rowmin",
        nargs=1,
        type=int,
        default=0,
        help="Number of starting row.",
    )
    parser.add_argument(
        "--rowmax",
        nargs=1,
        type=int,
        default=10,
        help="Number of ending row.",
    )

    args = parser.parse_args()
    main(
        rowmin=args.rowmin,
        rowmax=args.rowmax,
    )
