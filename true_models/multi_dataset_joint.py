"""Multi-dataset joint: four exposures of one lens, observed in one waveband, for a joint fit.

The exposures have the ``euclid`` preset's pixel scale (0.1"), sub-pixel dithers of up to 0.075"
and roll angles spanning 0.5 degrees. Each also has its own PSF width and sky level. The first
is the reference, whose frame the lens model and the shared source mesh are defined in.
"""

import autolens as al

DATASET_NAME = "euclid"
PIXEL_SCALE = 0.1
SHAPE_NATIVE = (80, 80)
MASK_RADIUS = 3.0

# Per exposure: (y, x) dither in arcsec, roll in degrees, PSF sigma in arcsec, sky level.
EXPOSURES = [
    {"offset": (0.0, 0.0), "angle": 0.0, "psf_sigma": 0.10, "sky": 0.10},
    {"offset": (0.05, -0.025), "angle": 0.17, "psf_sigma": 0.11, "sky": 0.12},
    {"offset": (-0.025, 0.05), "angle": 0.33, "psf_sigma": 0.09, "sky": 0.11},
    {"offset": (0.025, 0.075), "angle": 0.5, "psf_sigma": 0.12, "sky": 0.13},
]


def dataset_model(index):
    exposure = EXPOSURES[index]
    return al.DatasetModel(grid_offset=exposure["offset"], grid_rotation_angle=exposure["angle"])


def lens():
    return al.Galaxy(
        redshift=0.5,
        bulge=al.lp.Sersic(
            centre=(0.0, 0.0),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
            intensity=0.5,
            effective_radius=0.8,
            sersic_index=4.0,
        ),
        mass=al.mp.Isothermal(
            centre=(0.0, 0.0),
            einstein_radius=1.6,
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.9, angle=45.0),
        ),
    )


def source():
    return al.Galaxy(
        redshift=1.0,
        bulge=al.lp.SersicCore(
            centre=(0.05, 0.1),
            ell_comps=al.convert.ell_comps_from(axis_ratio=0.8, angle=60.0),
            intensity=4.0,
            effective_radius=0.1,
            sersic_index=1.0,
        ),
    )


def field():
    return al.MassField(redshift=0.5, shear=al.mp.ExternalShear(gamma_1=0.05, gamma_2=0.05))
