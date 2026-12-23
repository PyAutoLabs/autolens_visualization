"""
Visualization: Multi-Dataset Joint, Multi-Wavelength
====================================================

Renders the figures ``VisualizerImagingJoint`` writes for a joint fit of two F814W and two F160W
exposures, so the latest version of each lives in git (``GALLERY.md``). The fit reconstructs one
Delaunay source per band, on one mesh, with a colour regularization between the bands.

Output tree (wiped at the start of every run)::

    scripts/multi_dataset_joint_colour/images/visualization/
        fit_combined.png             one row per exposure, with each band's source at the right
        fit_stack.png                the stack of each band's exposures in the reference frame
        source_colour.png            each band's source, and its ratio to the reference band's
        inversion_joint.png          the reconstruction, its noise map, regularization weights and mesh
        footprints.png               the outline of every exposure's mask in the reference frame
        dataset_<i>/dataset.png      <- visualize_before_fit
        dataset_<i>/fit.png          <- visualize

Dataset: ``dataset/multi_dataset_joint_colour/hst_f814w_f160w`` (two dithered exposures at
0.05"/pix and two at 0.13"/pix, circular mask 3.0"), from
``scripts/misc/simulators/multi_dataset_joint_colour.py``. The lens is that simulator's TRUE lens
(``true_models/multi_dataset_joint_colour.py``); the source is pixelized.

Run from the repo root::

    python scripts/multi_dataset_joint_colour/visualization.py
"""

import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace


def _repo_root() -> Path:
    for _p in Path(__file__).resolve().parents:
        if (_p / "ruff.toml").exists():
            return _p
    raise RuntimeError("autolens_visualization root (ruff.toml) not found")


REPO_ROOT = _repo_root()
sys.path.insert(0, str(REPO_ROOT))

# Push the all-true plots.yaml before any visualization code path reads config.
from autolens import conf

conf.instance.push(
    new_path=str(REPO_ROOT / "config"),
    output_path=str(REPO_ROOT / "scripts" / "multi_dataset_joint_colour" / "images"),
)

import autofit as af
import autolens as al
from autolens.imaging.model.joint.visualizer import VisualizerImagingJoint

from _viz_cli import ensure_dataset, keep_dataset_and_fit
from true_models import multi_dataset_joint_colour as tm

STEM = Path(__file__).stem

dataset_path = ensure_dataset("multi_dataset_joint_colour", workspace_root=REPO_ROOT)

"""
__Paths__
"""
image_path = REPO_ROOT / "scripts" / "multi_dataset_joint_colour" / "images" / STEM
if image_path.exists():
    shutil.rmtree(image_path)
image_path.mkdir(parents=True)

scratch = REPO_ROOT / "output" / "visualization" / "multi_dataset_joint_colour" / STEM
if scratch.exists():
    shutil.rmtree(scratch)
scratch.mkdir(parents=True)

"""
__Dataset__
"""
dataset_list = []

for index, exposure in enumerate(tm.EXPOSURES):
    dataset = al.Imaging.from_fits(
        data_path=dataset_path / f"data_{index}.fits",
        psf_path=dataset_path / f"psf_{index}.fits",
        noise_map_path=dataset_path / f"noise_map_{index}.fits",
        pixel_scales=exposure["pixel_scale"],
    )
    dataset = dataset.apply_mask(
        mask=al.Mask2D.circular(
            shape_native=dataset.shape_native,
            pixel_scales=dataset.pixel_scales,
            radius=tm.MASK_RADIUS,
        )
    )
    over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
        grid=dataset.grid,
        sub_size_list=[32, 8, 4],
        radial_list=[0.3, 0.6],
        centre_list=[(0.0, 0.0)],
    )
    dataset_list.append(dataset.apply_over_sampling(over_sample_size_lp=over_sample_size))

"""
__Mesh__

The Delaunay vertices are defined in the frame of the first exposure and shared by both bands.
"""
EDGE_PIXELS = 30

COLOUR_COEFFICIENT = 3.0
FLUX_SCALE = 1.4

image_plane_mesh_grid = al.image_mesh.Overlay(
    shape=(26, 26), edge_pixels=EDGE_PIXELS
).image_plane_mesh_grid_from(mask=dataset_list[0].mask)

adapt_images = al.AdaptImages(
    galaxy_name_image_plane_mesh_grid_dict={"('galaxies', 'source')": image_plane_mesh_grid}
)

"""
__Model__

One copy of the true lens and pixelized source per exposure, which differ in their fixed
``DatasetModel`` and in the lens light of their band. The colour regularization has a flux scale
per band, which is the source's typical F160W to F814W ratio.
"""
source = al.Galaxy(
    redshift=1.0,
    pixelization=al.Pixelization(
        mesh=al.mesh.Delaunay(
            pixels=image_plane_mesh_grid.shape[0] - EDGE_PIXELS, zeroed_pixels=EDGE_PIXELS
        ),
        regularization=al.reg.ConstantSplit(coefficient=3.0),
    ),
)

model = af.Collection(
    datasets=af.Collection(
        *[
            af.Collection(
                galaxies=af.Collection(lens=tm.lens(exposure["band"]), source=source),
                fields=af.Collection(field=tm.field()),
                dataset_model=tm.dataset_model(index),
            )
            for index, exposure in enumerate(tm.EXPOSURES)
        ]
    ),
    cross_regularization=af.Collection(
        source=al.reg.ColourDifference(
            coefficient=COLOUR_COEFFICIENT, flux_scale_list=[1.0, FLUX_SCALE]
        )
    ),
)

analysis = al.AnalysisImagingJoint(
    dataset_list=dataset_list,
    band_list=[exposure["band"] for exposure in tm.EXPOSURES],
    adapt_images_list=[adapt_images] + [None] * (len(dataset_list) - 1),
    raise_inversion_positions_likelihood_exception=False,
    use_jax=False,
)

"""
__Visualize__
"""
paths = SimpleNamespace(image_path=image_path, output_path=scratch)

t0 = time.perf_counter()
VisualizerImagingJoint.visualize_before_fit(analysis=analysis, paths=paths, model=model)
VisualizerImagingJoint.visualize(
    analysis=analysis,
    paths=paths,
    instance=model.instance_from_prior_medians(),
    during_analysis=False,
)

for index in range(len(dataset_list)):
    keep_dataset_and_fit(image_path / f"dataset_{index}")

print(f"visualize [joint colour]: {time.perf_counter() - t0:.1f}s")

n_png = len(list(image_path.rglob("*.png")))
print(f"Wrote {n_png} PNGs under {image_path.relative_to(REPO_ROOT)}")
