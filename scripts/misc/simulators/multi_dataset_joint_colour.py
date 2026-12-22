"""
Simulator: Multi-Dataset Joint Imaging, Multi-Wavelength
========================================================

Simulates the two F814W and two F160W exposures of ``true_models.multi_dataset_joint_colour``
and writes ``data_<i>.fits``, ``psf_<i>.fits`` and ``noise_map_<i>.fits`` for each, and one
``tracer_<band>.json`` per band, into ``dataset/multi_dataset_joint_colour/hst_f814w_f160w/``.

Each exposure is simulated on a grid transformed by its ``al.DatasetModel``, which is the same
transform the fit applies.

Usage
-----

    python scripts/misc/simulators/multi_dataset_joint_colour.py
"""

import sys as _sys
from pathlib import Path as _Path


def _repo_root() -> _Path:
    for _p in _Path(__file__).resolve().parents:
        if (_p / "ruff.toml").exists():
            return _p
    raise RuntimeError("autolens_visualization root (ruff.toml) not found")


if str(_repo_root()) not in _sys.path:
    _sys.path.insert(0, str(_repo_root()))

from pathlib import Path

_REPO_ROOT = _repo_root()


def simulate(output_root: Path | None = None) -> Path:
    import autolens as al
    import autolens.plot as aplt

    from true_models import multi_dataset_joint_colour as tm

    root = output_root if output_root is not None else _REPO_ROOT
    dataset_path = root / "dataset" / "multi_dataset_joint_colour" / tm.DATASET_NAME
    dataset_path.mkdir(parents=True, exist_ok=True)

    for band in tm.BANDS:
        al.output_to_json(obj=tm.tracer(band), file_path=dataset_path / f"tracer_{band}.json")

    for index, exposure in enumerate(tm.EXPOSURES):  # the hook's sentinel is the last data file
        grid = al.Grid2D.uniform(
            shape_native=exposure["shape_native"], pixel_scales=exposure["pixel_scale"]
        )
        over_sample_size = al.util.over_sample.over_sample_size_via_radial_bins_from(
            grid=grid,
            sub_size_list=[32, 8, 4],
            radial_list=[0.3, 0.6],
            centre_list=[(0.0, 0.0)],
        )
        grid = grid.apply_over_sampling(over_sample_size=over_sample_size)

        simulator = al.SimulatorImaging(
            exposure_time=300.0,
            psf=al.Convolver.from_gaussian(
                convolve_over_sample_size=1,
                shape_native=(11, 11),
                sigma=exposure["psf_sigma"],
                pixel_scales=exposure["pixel_scale"],
            ),
            background_sky_level=exposure["sky"],
            add_poisson_noise_to_data=True,
            noise_seed=index + 1,
        )
        dataset = simulator.via_tracer_from(
            tracer=tm.tracer(exposure["band"]),
            grid=tm.dataset_model(index).transformed_grid_from(grid=grid),
        )

        aplt.fits_imaging(
            dataset=dataset,
            data_path=dataset_path / f"data_{index}.fits",
            psf_path=dataset_path / f"psf_{index}.fits",
            noise_map_path=dataset_path / f"noise_map_{index}.fits",
            overwrite=True,
        )

    print(f"  wrote {dataset_path}")
    return dataset_path


if __name__ == "__main__":
    import argparse

    from autonerves import jax_wrapper  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instrument", default="hst_f814w_f160w", choices=["hst_f814w_f160w"])
    parser.add_argument("--output-root", type=Path, default=None)
    simulate(output_root=parser.parse_args().output_root)
