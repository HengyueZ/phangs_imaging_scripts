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
