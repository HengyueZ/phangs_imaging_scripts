"""Helpers shared by the QA tests (test_handlerQA, test_utilsQACubePlots, test_utilsQAMapPlots)."""

import numpy as np


def write_test_cube(filename, beam=None):
    """Write a small 3D cube (3 channels) with a NaN pixel and an all-NaN channel.

    beam: optional (bmaj_deg, bmin_deg, bpa_deg) written to the header, with
    a 0.1 arcsec pixel size.
    """

    from astropy.io import fits

    data = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    data[0, 0, 0] = np.nan
    data[2] = np.nan
    hdu = fits.PrimaryHDU(data)
    # RA/Dec/velocity WCS like the pipeline cubes (needed by the channel maps)
    for key, value in [("CTYPE1", "RA---SIN"), ("CRVAL1", 180.0), ("CDELT1", -1e-4), ("CRPIX1", 3.0),
                       ("CTYPE2", "DEC--SIN"), ("CRVAL2", -30.0), ("CDELT2", 1e-4), ("CRPIX2", 2.0),
                       ("CTYPE3", "VRAD"), ("CRVAL3", 1.0e6), ("CDELT3", -2500.0), ("CRPIX3", 1.0),
                       ("CUNIT3", "m/s")]:
        hdu.header[key] = value
    if beam is not None:
        hdu.header["BMAJ"], hdu.header["BMIN"], hdu.header["BPA"] = beam
        hdu.header["CDELT1"] = -0.1 / 3600.0
        hdu.header["CDELT2"] = 0.1 / 3600.0
    hdu.writeto(filename, overwrite=True)

    return data


def write_test_map(filename, data=None, wcs=True, bunit="K km/s", object_name="TESTGAL"):
    """Write a small derived map (4 x 5, one NaN pixel by default) and return its data.

    data: optional array to write instead (e.g. 3D, like the noise cube).
    wcs: if True, write an RA/Dec WCS like the pipeline maps.
    """

    from astropy.io import fits

    if data is None:
        data = np.arange(4 * 5, dtype=np.float32).reshape(4, 5)
        data[0, 0] = np.nan
    hdu = fits.PrimaryHDU(data)
    if wcs:
        for key, value in [("CTYPE1", "RA---SIN"), ("CRVAL1", 180.0), ("CDELT1", -1e-4), ("CRPIX1", 3.0),
                           ("CTYPE2", "DEC--SIN"), ("CRVAL2", -30.0), ("CDELT2", 1e-4), ("CRPIX2", 2.0)]:
            hdu.header[key] = value
    if bunit is not None:
        hdu.header["BUNIT"] = bunit
    if object_name is not None:
        hdu.header["OBJECT"] = object_name
    hdu.writeto(filename, overwrite=True)

    return data


def write_test_multibeam_cube(filename, beams_arcsec, bpa_unit="deg"):
    """Write the test cube of write_test_cube with per-channel beams.

    As CASA writes imaging cubes with per-channel beams: no BMAJ/BMIN/BPA
    in the primary header, CASAMBM = T, and a BEAMS binary table with
    columns BMAJ, BMIN (arcsec), BPA (deg), CHAN and POL (issue #8).

    beams_arcsec: list of (bmaj_arcsec, bmin_arcsec, bpa_deg), one per
    channel (3).
    bpa_unit: TUNIT of the BPA column. CASA labels it 'rad' although the
    values are in degrees (issue #79).
    """

    from astropy.io import fits

    data = write_test_cube(filename)
    hdul = fits.open(filename)
    primary = hdul[0]
    primary.header["CDELT1"] = -0.1 / 3600.0
    primary.header["CDELT2"] = 0.1 / 3600.0
    primary.header["CASAMBM"] = True
    beams = np.array(beams_arcsec, dtype=float)
    columns = [
        fits.Column(name="BMAJ", format="1E", unit="arcsec", array=beams[:, 0]),
        fits.Column(name="BMIN", format="1E", unit="arcsec", array=beams[:, 1]),
        fits.Column(name="BPA", format="1E", unit=bpa_unit, array=beams[:, 2]),
        fits.Column(name="CHAN", format="1J", array=np.arange(len(beams))),
        fits.Column(name="POL", format="1J", array=np.zeros(len(beams), dtype=int)),
    ]
    table = fits.BinTableHDU.from_columns(columns, name="BEAMS")
    table.header["NCHAN"] = len(beams)
    table.header["NPOL"] = 1
    fits.HDUList([fits.PrimaryHDU(primary.data, primary.header), table]).writeto(
        filename, overwrite=True)
    hdul.close()

    return data
