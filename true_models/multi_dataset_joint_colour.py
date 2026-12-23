"""Multi-dataset joint, multi-wavelength: two exposures in each of two HST wavebands, for a joint fit.

The bands are ACS F814W (0.05") and WFC3/IR F160W (0.13"), and the second exposure of each is
dithered. The first F814W exposure is the reference, whose frame the lens model and the shared
source mesh are defined in.

The source has a red centre in a bluer disk, so its colour changes across it.
"""

import autolens as al

DATASET_NAME = "hst_f814w_f160w"
MASK_RADIUS = 3.0
BANDS = ["F814W", "F160W"]

# Per exposure: band, pixel scale, (y, x) dither in arcsec, PSF sigma in arcsec, sky level.
EXPOSURES = [
    {
        "band": "F814W",
        "pixel_scale": 0.05,
        "shape_native": (140, 140),
        "offset": (0.0, 0.0),
        "psf_sigma": 0.05,
        "sky": 0.1,
    },
    {
        "band": "F814W",
        "pixel_scale": 0.05,
        "shape_native": (140, 140),
        "offset": (0.02, -0.03),
        "psf_sigma": 0.05,
        "sky": 0.1,
    },
    {
        "band": "F160W",
        "pixel_scale": 0.13,
        "shape_native": (54, 54),
        "offset": (0.03, 0.05),
        "psf_sigma": 0.08,
        "sky": 0.2,
    },
    {
        "band": "F160W",
        "pixel_scale": 0.13,
        "shape_native": (54, 54),
        "offset": (-0.04, 0.02),
        "psf_sigma": 0.08,
        "sky": 0.2,
    },
]

LENS_INTENSITY = {"F814W": 0.3, "F160W": 0.8}
SOURCE_BULGE_INTENSITY = {"F814W": 1.0, "F160W": 3.0}
SOURCE_DISK_INTENSITY = {"F814W": 1.0, "F160W": 0.7}


def dataset_model(index):
    return al.DatasetModel(grid_offset=EXPOSURES[index]["offset"])


def lens(band):
    return al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(
            centre=(0.0, 0.0),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
            intensity=LENS_INTENSITY[band],
            effective_radius=0.8,
            sersic_index=4.0,
        ),
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0),
            einstein_radius=1.6,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
        ),
    )


def source(band):
    return al.Galaxy(
        redshift=1.0,
        bulge=al.lp.SersicCore(
            centre=(0.05, 0.1),
            intensity=SOURCE_BULGE_INTENSITY[band],
            effective_radius=0.07,
            sersic_index=1.0,
        ),
        disk=al.lp.SersicCore(
            centre=(0.05, 0.1),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.7, angle=60.0),
            intensity=SOURCE_DISK_INTENSITY[band],
            effective_radius=0.25,
            sersic_index=1.0,
        ),
    )


def field():
    return al.MassField(redshift=0.5, shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05))


def tracer(band):
    return al.Tracer(galaxies=[lens(band), source(band)], fields=[field()])
