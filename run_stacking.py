import numpy as np
from lsst.ts.wep.estimation import WfAlgorithmFactory, WfEstimator
from lsst.ts.wep.image import Image
from lsst.ts.wep.task.estimateZernikesBase import EstimateZernikesBaseConfig
from lsst.ts.wep.task.estimateZernikesDanishTask import EstimateZernikesDanishConfig
from lsst.ts.wep.task.estimateZernikesTieTask import EstimateZernikesTieConfig
from lsst.ts.wep.utils import (
    WfAlgorithmName,
    getTaskInstrument,
    getCameraFromButlerName,
)
from lsst.daf.butler import Butler
from astropy.table import Table
import argparse
import os
import astropy.units as u


def stack_donut_wep_im_refactor(
    donut_stamps,
    n=2,
    indices=None,
    pixel_stack="mean",
    use_mask=False,
    replace_zeros_with_nans=True,
    after_avg_fill_with_bkgnd=True,
    use_mean_bkgnd=True,
    use_range_bkgnd=False,
    bkgnd_factor=10,
):
    """
    Stack a set of donut image stamps and return relevant metadata and a WEP image.



    Parameters

    ----------
    donut_stamps : list
        List of individual donut stamp objects to stack.

    n : int, optional
        Number of stamps to use. Ignored if `indices` is provided.

    indices : list of int, optional
        Specific indices of donut_stamps to use. If None, uses the first `n` stamps.

    pixel_stack : str, optional
        Method to combine pixel values: "mean", "nanmean", or "sum".

    use_mask : bool, optional
        Whether to apply a mask to each stamp (removing bad pixels).

    replace_zeros_with_nans : bool, optional
        If True, zero values in masked stamps are replaced with NaN.

    after_avg_fill_with_bkgnd : bool, optional
        If True, fill NaNs after stacking using background values.

    use_mean_bkgnd : bool, optional
        If True, use the mean of the unmasked images as background.

    use_range_bkgnd : bool, optional
        If True, use a random background scaled by `bkgnd_factor`.

    bkgnd_factor : float, optional
        Factor for scaling the random background (used with use_range_bkgnd).



    Returns

    -------

    stacked : dict

        Dictionary containing:

            - stacked image array

            - field angle info

            - pixel stack method

            - stacked WEP image

            - mask and background information
    """

    stacked = {}

    if indices is None:
        indices = np.arange(n)

    else:
        n = len(indices)

    stacked["N"] = n
    stacked["indices"] = indices

    # create updated donut stamps consisting of the stacked images

    # initialize empty arrays of the correct dimension
    image_stack = []
    bkgnd_stack = []

    # add donut image arrays, store the x,y
    xs = []
    ys = []

    j = 0
    for i in indices:
        # print(f'stacking {i}')
        stamp = donut_stamps[i]
        image = stamp.stamp_im.image.array

        if use_mask:
            # has values like 0, 1024,  2048 etc
            mask = stamp.stamp_im.mask.array
            binary_mask = np.array(mask > 0).astype(int)  # has values 0 or 1
            arr = image * binary_mask
            if replace_zeros_with_nans:
                arr[arr == 0] = np.nan  # replace zeros with NaNs
        else:
            arr = image

        image_stack.append(arr)
        bkgnd_stack.append(image)

        # that already transposes each field angle ...
        fieldxy = stamp.calcFieldXY()[::-1]
        xs.append(fieldxy[0])
        ys.append(fieldxy[1])

        j += 1

        # print('stacked: ', indices)
        # store the original fieldXY
        stacked["fieldX"] = xs
        stacked["fieldY"] = ys

    # store the stacked image
    if pixel_stack == "sum":
        donut_stacked_array = np.sum(image_stack, axis=0)
    elif pixel_stack == "mean":
        donut_stacked_array = np.mean(image_stack, axis=0)
    elif pixel_stack == "nanmean":
        donut_stacked_array = np.nanmean(image_stack, axis=0)

    # Calculate the mean background
    bkgnd_mean = np.nanmean(bkgnd_stack, axis=0)

    # replace np.nan with mean background...
    if use_mask and after_avg_fill_with_bkgnd:
        mask_nans = np.isnan(donut_stacked_array)
        if use_mean_bkgnd:
            donut_stacked_array[mask_nans] = bkgnd_mean[mask_nans]
            stacked["bkgnd"] = bkgnd_mean
        elif use_range_bkgnd:

            # change interval (0,1) to (-0.5,0.5) , and increase by a
            # factor to very small value or larger one
            size = np.shape(donut_stacked_array)
            bkgnd = bkgnd_factor * (np.random.random_sample(size=size) - 0.5)
            print(
                f"adding background in range {min(np.ravel(bkgnd))}\
to {max(np.ravel(bkgnd))}"
            )
            stacked["bkgnd"] = bkgnd
            donut_stacked_array[mask_nans] = bkgnd[mask_nans]

    stacked["donutStackedArray"] = donut_stacked_array

    # find the midpoint fieldXY coordinates
    # average in the same way x and y coordinates
    # for the intra and extra donut alike
    # treat them as already transposed
    stacked["fieldXmean"] = np.mean(xs)
    stacked["fieldYmean"] = np.mean(ys)

    # store information on how pixels were combined
    stacked["pixelStack"] = pixel_stack

    # part of _setWepImage(self):
    """Return a ts.wep.image.Image object for the stamp.

    Note that the information from the butler is in the data visualization
    coordinate system (DVCS), but the WEP Image is in the global camera
    coordinate system (CCS). These coordinate systems are related by a
    transpose. See sitcomtn-003.lsst.io for more information.

    Furthermore, CWFS images that arrive from the butler are rotated with
    respect to the science sensors. The info in the WEP Images has been
    de-rotated so that everything aligns with the global coordinate system
    used by the science sensors.
    """
    # both the camera name and the detector would be all
    # identical for all stamps in here ,
    # hence it would be the same Euler angle

    # stamp.cam_name  yields eg. LSSTCam;
    # taking it from the stamp
    # allows to stack also images from LSSTComCam,  or FAM ...
    camera = getCameraFromButlerName(stamp.cam_name)

    detector = camera.get(stamp.detector_name)

    # Get the rotation with respect to the science sensors
    eulerz = -detector.getOrientation().getYaw().asDegrees()
    nrot = int(eulerz // 90)
    if not np.isclose(eulerz % 90, 0):
        raise RuntimeError(
            f"The detector is rotated {-eulerz} deg with respect to the science "
            "sensors, but _setWepImage() only works for sensors whose rotations "
            "are an integer multiple of 90 deg."
        )

    # Rotate to orientation of science sensors
    image = np.rot90(donut_stacked_array, nrot)

    # Transpose the image (DVCS -> CCS)
    image = image.T

    # Get the field angle, and transpose (DVCS -> CCS)
    # fieldAngle = stamp.calcFieldXY()
    # the x,y are already a transpose of calcFieldXY() above
    fieldangle = (stacked["fieldXmean"], stacked["fieldYmean"])

    # Determine the blend offsets
    if stamp.blend_centroid_positions.size > 0:
        # Get the offsets in the original pixel coordinates
        blendoffsets = stamp.blend_centroid_positions - stamp.centroid_position

        # Rotate the coordinates (by -90 each time)
        # to match the science sensors
        rotmat = np.array([[0, 1], [-1, 0]])
        if stamp.defocal_type == "extra":
            rotmat = np.linalg.matrix_power(rotmat, nrot + 2)
        else:
            rotmat = np.linalg.matrix_power(rotmat, nrot)
        blendoffsets = np.transpose(rotmat @ blendoffsets.T)

    else:
        blendoffsets = None

    # Package everything in an Image object
    wepimage = Image(
        image=image,
        fieldAngle=fieldangle,
        defocalType=stamp.defocal_type,
        bandLabel=stamp.bandpass,
        blendOffsets=blendoffsets,
    )

    stacked["wep_im"] = wepimage

    return stacked


def get_used_donut_idx(
    butler,
    dataId,
    wep_collection="u/scichris/aosBaseline_tie_binning_1",
    stamp_collection="u/brycek/aosBaseline_step1a",
):
    """
    Of all donutStampsExtra, donutStampsIntra,
    only some make it through final selection in
    donutStampSelector making it to
    "donutQualityTable" as "FINAL_SELECT", and
    potentially even less resulting defocal
    pairs are used in Zernike estimation in
    "zernikes" table as "used". Here we combine
    this information to find out which
    donutStampsExtra, donutStampsExtra
    were used in final Zernike estimation
    (i.e. were included in the quoted
    average )

    Parameters:
    ----------
    butler : dafButler that contains wep_collection
        and stamp_collection
    dataId:  ref.dataId to the particular dataRef
    wep_collection: butler collection with
        donutQualityTable , zernikes datasetTypes
    stamp_collection: butler collection with
        donutTable,  donutStampsIntra, donutStampsExtra
        datasetTypes

    Returns:
    -------
    index_used_extra: indices of used extra-focal donuts
    index_used_intra: indices of used intra-focal donuts
    mags_used_extra_donuts: magnitudes of used extra-focal
                donuts
    """

    # Find out which passed stamp selector
    donutQualityTable = butler.get(
        "donutQualityTable",
        dataId=dataId,
        collections=[wep_collection],
    )
    donutQualityTable["used_zernikes"] = False
    donutQualityTableExtra = donutQualityTable[
        donutQualityTable["DEFOCAL_TYPE"] == "extra"
    ]
    donutQualityTableExtra["donutStampsExtra_index"] = np.arange(
        len(donutQualityTableExtra)
    )

    # Add extra-focal donut magnitude
    donutTableExtra = butler.get(
        "donutTable", dataId=dataId, collections=[stamp_collection]
    )

    donutQualityTableExtra["mags"] = (
        donutTableExtra["source_flux"].value * u.nJy
    ).to_value(u.ABmag)

    donutQualityTableIntra = donutQualityTable[
        donutQualityTable["DEFOCAL_TYPE"] == "intra"
    ]
    donutQualityTableIntra["donutStampsIntra_index"] = np.arange(
        len(donutQualityTableIntra)
    )

    # find the common length to connect to the `zernikes` table
    common_length = min(
        np.sum(donutQualityTableExtra["FINAL_SELECT"]),
        np.sum(donutQualityTableIntra["FINAL_SELECT"]),
    )

    # find out which passed the "CombineZernikes" task
    zernikes = butler.get("zernikes", dataId=dataId, collections=[wep_collection])

    # Set those that are "used" to have the same value of that flag as that in "zernikes" table
    index_used_extra = donutQualityTableExtra[donutQualityTableExtra["FINAL_SELECT"]][
        :common_length
    ]["donutStampsExtra_index"][zernikes["used"][1:].data]
    index_used_intra = donutQualityTableIntra[donutQualityTableIntra["FINAL_SELECT"]][
        :common_length
    ]["donutStampsIntra_index"][zernikes["used"][1:].data]

    # This tells us which donuts from `donutStampsIntra` ,
    # `donutStampsExtra` to actually use for stacking ...
    donutQualityTableExtra[index_used_extra]["used_zernikes"] = True
    donutQualityTableIntra[index_used_intra]["used_zernikes"] = True

    # This tells us the extra-focal magnitude of used donuts
    # Store the magnitudes of used donuts
    mags_used_extra_donuts = donutQualityTableExtra[index_used_extra]["mags"]

    return index_used_extra, index_used_intra, mags_used_extra_donuts


def fit_donuts(
    stamps_extra,
    stamps_intra,
    instrument,
    zk_modes,
    NdonutsToAverage=10,
    debug_mode=False,
):

    # print(f"Stacking {NdonutsToAverage} donuts")
    stacking_results = {}
    add_bkgnd = True
    for method in ["tie", "danish"]:
        for use_mask in [True, False]:
            for pixel_stack in ["nanmean", "sum"]:

                if use_mask and pixel_stack == "sum":
                    print(
                        "not fitting  ",
                        use_mask,
                        pixel_stack,
                    )
                else:
                    estimateZernikesBaseConfig = EstimateZernikesBaseConfig()

                    if method == "danish":
                        wfAlgoName = WfAlgorithmName.Danish
                        estimateZkConfig = EstimateZernikesDanishConfig()
                    elif method == "tie":
                        wfAlgoName = WfAlgorithmName.TIE
                        estimateZkConfig = EstimateZernikesTieConfig()

                    algoConfig = {
                        key: val
                        for key, val in estimateZkConfig.toDict().items()
                        if key not in estimateZernikesBaseConfig._fields.keys()
                    }
                    wfAlgoConfig = WfAlgorithmFactory.createWfAlgorithm(
                        wfAlgoName, algoConfig
                    )

                    # Create the wavefront estimator
                    wfEst = WfEstimator(
                        algoName=wfAlgoName,
                        algoConfig=wfAlgoConfig,
                        instConfig=instrument,
                        nollIndices=zk_modes,  # use the same as what was used in pairing analysis
                    )

                    # take the mean defocal offset from the first donut in each
                    # detector; this would be the same for all donuts
                    donut_extra = stamps_extra[0]
                    donut_intra = stamps_intra[0]
                    # the mean defocal offset would be the same for all considered donuts
                    defocalOffset = np.mean(
                        [
                            donut_extra.defocal_distance,
                            donut_intra.defocal_distance,
                        ]
                    )
                    # print(state, raft, defocalOffset)
                    wfEst.instrument.defocalOffset = defocalOffset / 1e3  # m -> mm

                    mask_string = "use" if use_mask else "no"
                    background_string = "add" if add_bkgnd else "no"

                    # stack donuts and estimate as well
                    stackedExtra = stack_donut_wep_im_refactor(
                        stamps_extra,
                        n=NdonutsToAverage,
                        pixel_stack=pixel_stack,
                        use_mask=use_mask,
                        after_avg_fill_with_bkgnd=add_bkgnd,
                    )

                    stackedIntra = stack_donut_wep_im_refactor(
                        stamps_intra,
                        n=NdonutsToAverage,
                        pixel_stack=pixel_stack,
                        use_mask=use_mask,
                        after_avg_fill_with_bkgnd=add_bkgnd,
                    )
                    method_string = f"stacking_{method}_{mask_string}_mask_{background_string}_bkgnd_{pixel_stack}"

                    if method == "danish" and use_mask and not add_bkgnd:
                        print(
                            f"Not fitting {method_string} due to instabilities for Danish with empty background"
                        )
                        continue
                    else:
                        print(f"Fitting {method_string}")
                        # these are in microns
                        try:
                            zkst = wfEst.estimateZk(
                                stackedExtra["wep_im"], stackedIntra["wep_im"]
                            )
                        except ValueError:
                            zkst = np.nan
                            print(ValueError)
                        # return either just zks,  or all  the possible data products ...
                        if debug_mode:
                            stacking_results[method_string] = {
                                "zk_um": zkst,
                                "stackedExtra": stackedExtra,
                                "stackedIntra": stackedIntra,
                            }

                        else:
                            stacking_results[method_string] = zkst
    return stacking_results


def main(rowmin, rowmax):

    rowmin = rowmin[0]
    rowmax = rowmax[0]
    # Make sure out_dir exists
    out_dir = "/sdf/group/rubin/shared/scichris/DM-47822_stacking_comcam/stacking_per_visit_det_ndonut_new/"
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    # Run stacking vs pairing for selected visits that contain at least N donuts
    fnameSelectionTable = os.path.join(
        "/sdf/data/rubin/user/scichris/WORK/sitcomtn-156/",
        "u_scichris_aosBaseline_danish1_donutQualityTable_N_donuts_select.txt",
    )
    donutQualityTableSel = Table.read(fnameSelectionTable, format="ascii")
    # visits_selected = np.unique(donutQualityTableSel["visit"])

    print(f"Running stacking for rows {rowmin}:{rowmax},i.e. {rowmax-rowmin} datarefs")

    zk_modes = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 21, 22, 27, 28]
    stamp_collection = "u/brycek/aosBaseline_step1a"

    butler = Butler("/repo/main")

    # refs = butler.query_datasets(
    #     "donutStampsExtra", collections=[stamp_collection], limit=None
    # )

    # sel_refs = []
    # for ref in refs:
    #     if ref.dataId["visit"] in visits_selected:
    #         sel_refs.append(ref)
    # assert len(sel_refs) == len(donutQualityTableSel)

    rows = donutQualityTableSel[rowmin:rowmax]

    i = 0
    for row in rows:
        visit = row["visit"]
        detector = row["detector"]
        print(f"Stacking {visit}, {detector} {i}/{len(rows)}")

        dataId = {"instrument": "LSSTComCam", "visit": visit, "detector": detector}

        stamps_extra = butler.get(
            "donutStampsExtra", dataId=dataId, collections=[stamp_collection]
        )
        stamps_intra = butler.get(
            "donutStampsIntra", dataId=dataId, collections=[stamp_collection]
        )

        index_used_extra, index_used_intra, mags_used_extra_donuts = get_used_donut_idx(
            butler, dataId
        )

        stamps_extra_use = np.array(stamps_extra)[index_used_extra]
        stamps_intra_use = np.array(stamps_intra)[index_used_intra]

        # Initialize WEP following calcZernikes =-> estimateZernikes

        # read the camera and detector from the extra-focal donut, since
        # the instrument would be the same for all
        cam_name = stamps_extra[0].cam_name
        detector_name = stamps_extra[0].detector_name

        instrument = getTaskInstrument(
            cam_name,
            detector_name,
            None,
        )

        NdonutsMax = 11
        for Ndonuts in range(1, NdonutsMax):
            if (Ndonuts <= len(stamps_extra_use)) and (
                Ndonuts <= len(stamps_intra_use)
            ):
                print(f"   Stacking {Ndonuts}/{NdonutsMax-1} donuts")
                fname = os.path.join(
                    out_dir,
                    f"stacking_results_{visit}_{detector}_{Ndonuts}.npy",
                )
                if os.path.exists(fname):
                    print(fname, " already exists, skipping  ... ")
                else:

                    stacking_results = fit_donuts(
                        stamps_extra_use,
                        stamps_intra_use,
                        instrument,
                        zk_modes,
                        NdonutsToAverage=Ndonuts,
                        debug_mode=True,
                    )
                    save_results = {
                        "stacking_results": stacking_results,
                        "dataId": dataId,
                        "index_used_extra": index_used_extra,
                        "index_used_intra": index_used_intra,
                        "mags_used_extra_donuts": mags_used_extra_donuts,
                    }

                    # save the intermediate results just in case of failure...
                    np.save(fname, save_results, allow_pickle=True)
                    print(f"Saved {fname}")
            else:
                print(
                    f"Ndonuts is {Ndonuts},  whilst there are  {len(stamps_extra_use)} used extra-, and {len(stamps_intra_use)} intra-focal stamps"
                )
                continue
        i += 1


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run stacking for dataRefs from the donutQualityTable."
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
