"""Make the test-set summary figures of a saved CoNNGaFit network, from its final weights or any checkpoint.

    python scripts/make_summary_figure.py --network-dir DIR [--epoch N] [--data-dir DIR] [options]

DIR is a training run's output folder or its NetworkWeights/ folder. The test set comes from the datasets saved in the
checkpoint, and the loss panels from the run's _LossesAndAccuracies.hdf5 if it exists. Writes
<checkpoint>_test_curves.png and, for map networks, <checkpoint>_test_maps.png and a showcase figure of each test
image in <checkpoint>_showcase/.
"""

import argparse
import re
import tomllib
from pathlib import Path
from types import SimpleNamespace

import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.patches import Circle
from mpl_toolkits.axes_grid1 import make_axes_locatable
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from conngafit.datasets import (
    TARGET_SETTINGS,
    find_vof_images,
    label_map,
    radial_profile,
    ring_index,
)
from conngafit.logging_setup import add_logging_arguments, configure_logging
from conngafit.plotting import (
    BEAM_AREA_PER_FWHM2,
    DIVERGING_MAP_TARGETS,
    LOG_MAP_TARGETS,
    _ring_curve,
    save_test_map_summary,
    save_test_summary,
)
from conngafit.train_model import dataset_sources
from conngafit.use_model import load_model, predict

ARCSEC_PER_RADIAN = 206264.806
# The showcase shows radial momenta as the mass flux through each pixel: momentum / pixel width, in Msun/yr
MASS_FLUX_LABELS = {"radial_momentum": "Radial Mass Flux", "cylindrical_radial_momentum": "Cyl. Radial Mass Flux"}
KM_S_PER_KPC_IN_PER_YR = 1.0227e-9  # (1 km/s) / (1 kpc) in yr^-1
SHOWCASE_STYLE = {
    "font.size": 15,
    "axes.titlesize": 17,
    "axes.labelsize": 15,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "axes.linewidth": 0,
}
UNDETECTED_COLOR = "#e8e8e8"  # Pixels below the cut, and zero or negative pixels on a log scale
# cmasher 1.9's colormaps at 33 even steps (within 0.02 in RGB), used if cmasher isn't installed
CMASHER_FALLBACKS = {
    "cosmic": [
        "#000000", "#030203", "#0a060e", "#130b1b", "#1d1028", "#261437", "#2f1747", "#381959", "#421a6c",
        "#4b1882", "#54139b", "#5c09b5", "#6004cd", "#6019df", "#5b31e6", "#5345e7", "#4b56e5", "#4365e2",
        "#3b72df", "#337ddd", "#2c88db", "#2693d9", "#219dd8", "#1ca7d7", "#17b1d7", "#12bbd7", "#0bc4d7",
        "#05cfd7", "#03d9d6", "#0ce3d5", "#20edd4", "#3cf6d1", "#5ffdd0",
    ],
    "ember": [
        "#000000", "#020204", "#07070e", "#120c1a", "#1e1123", "#2a142c", "#361733", "#431939", "#501a3e",
        "#5d1a42", "#6a1a44", "#781846", "#861545", "#941144", "#a10c40", "#ae093b", "#ba0d34", "#c5182d",
        "#ce2625", "#d5341e", "#db4217", "#e15010", "#e55d09", "#e96b04", "#ec7801", "#ef8502", "#f19206",
        "#f39f0e", "#f4ac17", "#f4b921", "#f3c72b", "#f2d535", "#f1e13e",
    ],
}  # fmt: skip


def cmasher_colormap(name):
    try:
        import cmasher

        return getattr(cmasher, name)
    except ImportError:
        return LinearSegmentedColormap.from_list(f"cmr.{name}", CMASHER_FALLBACKS[name])


DENSITY_CMAP = cmasher_colormap("ember")
DIVERGING_CMAP = "seismic"  # As in the summary map figure
TARGET_CMAP = cmasher_colormap("cosmic")

CHECKPOINT_NAME = re.compile(r"^(?P<run>.+?)(?:_Epoch(?P<epoch>\d+))?$")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--network-dir",
        type=Path,
        required=True,
        help="A training run's output folder (with NetworkWeights/ and DiagnosticOutputs/), or its NetworkWeights/",
    )
    parser.add_argument("--run-name", help="The run to use, if the folder holds several. Default: its only run")
    parser.add_argument(
        "--epoch",
        type=int,
        help="Use the checkpoint saved after this epoch. Default: the final network, or the latest checkpoint",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Folder the testing galaxies are relative to. Default: the data_dir saved in the checkpoint",
    )
    parser.add_argument(
        "--history",
        type=Path,
        help="The run's _LossesAndAccuracies.hdf5. Default: the one in DiagnosticOutputs/diagnostics/",
    )
    parser.add_argument(
        "--n-rings",
        type=int,
        default=15,
        help="Rings the predicted maps are binned into; curve networks use their own. Default: %(default)s",
    )
    parser.add_argument(
        "--detection",
        type=float,
        default=2e20,
        help="HI column density (cm^-2) below which pixels are left out of the map figure. Default: %(default)g",
    )
    parser.add_argument("--output-dir", type=Path, help="Where the figures are saved. Default: --network-dir")
    parser.add_argument("--no-showcase", action="store_true", help="Don't save the showcase figures")
    parser.add_argument(
        "--showcase-cut",
        type=float,
        help="HI column density (cm^-2) below which the showcase figures gray out pixels; 0 shows every pixel. "
        "Default: --detection",
    )
    add_logging_arguments(parser)
    return parser.parse_args()


def find_checkpoint(network_dir, run_name=None, epoch=None):
    """The network's path (without .pt/.hdf5), run name and folder; see parse_args for the defaults."""
    weights_dir = network_dir / "NetworkWeights" if (network_dir / "NetworkWeights").is_dir() else network_dir
    runs = {}  # {run name: {epoch (None for the final network): path}}
    for path in sorted(weights_dir.glob("*.hdf5")):
        if path.with_suffix(".pt").exists():
            match = CHECKPOINT_NAME.match(path.stem)
            saved_epoch = int(match["epoch"]) if match["epoch"] else None
            runs.setdefault(match["run"], {})[saved_epoch] = path.with_suffix("")
    if not runs:
        raise FileNotFoundError(f"No saved networks (.pt and .hdf5) in {weights_dir}")
    if run_name is None:
        if len(runs) > 1:
            raise ValueError(f"{weights_dir} holds several runs; choose one with --run-name: {', '.join(runs)}")
        run_name = next(iter(runs))
    if run_name not in runs:
        raise ValueError(f"No run {run_name!r} in {weights_dir}; it holds: {', '.join(runs)}")
    checkpoints = runs[run_name]
    if epoch is None and None not in checkpoints:  # Training didn't finish: the latest checkpoint
        epoch = max(checkpoints)
    if epoch not in checkpoints:
        saved = sorted(e for e in checkpoints if e is not None)
        raise ValueError(f"No checkpoint of {run_name} after epoch {epoch}; saved after epochs {saved}")
    return checkpoints[epoch], run_name, weights_dir


def load_history(path, epochs_trained):
    """The loss and MSE histories up to epochs_trained. NaN if the path doesn't exist.
    Also loads Gaussian NLL's for runs with beta-nll loss functions (NaN otherwise).
    """

    fields = (
        "training_losses",
        "validation_losses",
        "training_mses",
        "validation_mses",
        "training_nlls",
        "validation_nlls",
    )
    if not path.exists():
        print(f"No training history at {path}: the loss and MSE panels are empty")  # noqa: T201
        return SimpleNamespace(**{field: np.full(epochs_trained, np.nan) for field in fields})
    with h5py.File(path, "r") as f:  # Histories from before the Gaussian NLL was saved have no *_nlls
        return SimpleNamespace(
            **{field: f[field][:epochs_trained] if field in f else np.full(epochs_trained, np.nan) for field in fields}
        )


class Cubes:
    """The test datacubes, each read from disk when indexed."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with h5py.File(self.paths[i], "r") as f:
            return f["spectra"][()]


def load_test_images(paths, targets, n_rings, detection):
    """Each test image's field of view, true curves and maps of each target, true mass map and detected pixels."""
    images = {"fovs_kpc": [], "true_curves": [], "true_mass": [], "true_maps": [], "detected": []}
    for path in paths:
        with h5py.File(path, "r") as f:
            images["fovs_kpc"].append(f.attrs["fov_kpc"])
            images["true_curves"].append([radial_profile(f, target, n_rings) for target in targets])
            images["true_mass"].append(label_map(f, "mass"))
            images["true_maps"].append([label_map(f, target) for target in targets])
            images["detected"].append(f["spectra"][()].sum(axis=2) > detection)
    images = {key: np.array(values) for key, values in images.items()}
    images["cubes"] = Cubes(paths)
    return images


def beam_fwhm_pixels(path, n_pixels):
    """The beam's FWHM in pixels, from a VOF file's beam size, distance and field of view."""
    with h5py.File(path, "r") as f:
        beam_kpc = f.attrs["beam_arcsec"] / ARCSEC_PER_RADIAN * f.attrs["observer_distance_kpc"]
        return beam_kpc / f.attrs["fov_kpc"] * n_pixels


def map_norm(target, maps):
    """One color scale for the target's maps (NaN where cut), from the percentiles of their values."""
    values = np.concatenate([m[np.isfinite(m)] for m in maps])
    if target in LOG_MAP_TARGETS:
        return LogNorm(*np.percentile(values[values > 0], [1, 99.5]))
    if target in DIVERGING_MAP_TARGETS:
        limit = np.percentile(np.abs(values), 99)
        return Normalize(-limit, limit)
    return Normalize(*np.percentile(values, [1, 99]))


def nice_length(fov_kpc):
    """A round length near a fifth of the field of view, for the scale bar."""
    target = fov_kpc / 5
    magnitude = 10 ** np.floor(np.log10(target))
    return min((m * magnitude for m in (1, 2, 5, 10)), key=lambda length: abs(length - target))


def align_titles(fig, axes):
    """Raise every title to the highest one: each sits above its own tick labels, which differ in height."""
    fig.canvas.draw()
    top = max(ax.transAxes.transform(ax.title.get_position())[1] for ax in axes)
    for ax in axes:
        ax.title.set_y(ax.transAxes.inverted().transform((0, top))[1])
        ax._autotitlepos = False  # Otherwise matplotlib moves it back when saving


def save_showcase_figure(figure_file, target, cube, fov_kpc, true_map, prediction, beam_pixels, cut=None):
    """Save the moment-0 map, true map and predicted map of a test image in one row. Pixels below the column density
    cut (cm^-2) are grayed out. Returns the fraction of pixels shown."""
    param_label, unit_label, _ = TARGET_SETTINGS[target]
    if target in MASS_FLUX_LABELS:
        to_mass_flux = KM_S_PER_KPC_IN_PER_YR / (fov_kpc / cube.shape[1])
        true_map, prediction = true_map * to_mass_flux, prediction * to_mass_flux
        param_label, unit_label = MASS_FLUX_LABELS[target], r"[M$_{\odot}$ yr$^{-1}$]"
    column_density = cube.sum(axis=2)
    shown = np.ones(column_density.shape, bool) if cut is None else column_density > cut
    maps = [np.where(shown, m, np.nan) for m in (column_density, true_map, prediction)]
    density_norm = LogNorm(*np.percentile(maps[0][maps[0] > 0], [1, 99.9]))
    target_norm = map_norm(target, maps[1:])
    target_cmap = DIVERGING_CMAP if target in DIVERGING_MAP_TARGETS else TARGET_CMAP
    panels = [
        ("Observed HI: moment 0", r"Column density [cm$^{-2}$]", density_norm, DENSITY_CMAP),
        (f"True {param_label}", unit_label, target_norm, target_cmap),
        (f"Predicted {param_label}", unit_label, target_norm, target_cmap),
    ]
    half = fov_kpc / 2
    beam_radius = beam_pixels * fov_kpc / cube.shape[1] / 2
    beam_center = -half + max(beam_radius, fov_kpc / 40) + fov_kpc / 20

    with plt.rc_context(SHOWCASE_STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(15, 6.6), gridspec_kw={"wspace": 0.06})
        colorbar_axes = []
        for ax, values, (title, label, norm, cmap) in zip(axes, maps, panels):
            cmap = plt.get_cmap(cmap).copy()
            cmap.set_bad(UNDETECTED_COLOR)
            image = ax.imshow(
                values, origin="lower", extent=(-half, half, -half, half), norm=norm, cmap=cmap, interpolation="nearest"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            # Title, units and colorbar above the map, the colorbar exactly as wide as it
            cax = make_axes_locatable(ax).append_axes("top", size="5%", pad=0.08)
            colorbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticklocation="top")
            colorbar.set_label(label, labelpad=6)
            colorbar.outline.set_visible(False)
            cax.set_title(title, fontweight="bold", pad=14)
            colorbar_axes.append(cax)
            # The beam: white outlined in black, to show on any color
            outline = [patheffects.withStroke(linewidth=4, foreground="black")]
            ax.add_patch(
                Circle((beam_center, beam_center), beam_radius, fill=False, color="white", lw=2, path_effects=outline)
            )

        # Scale bar on the first map only: black outlined in white
        bar_kpc = nice_length(fov_kpc)
        scale_bar = AnchoredSizeBar(
            axes[0].transData,
            bar_kpc,
            f"{bar_kpc:g} kpc",
            "lower right",
            pad=0.4,
            borderpad=0.9,
            frameon=False,
            size_vertical=fov_kpc / 70,
            color="black",
            label_top=True,
            fontproperties={"size": 19, "weight": "bold"},
        )
        outline = [patheffects.withStroke(linewidth=4, foreground="white")]
        scale_bar.txt_label._text.set_path_effects(outline)
        for bar in scale_bar.size_bar.get_children():
            bar.set_path_effects(outline)
        axes[0].add_artist(scale_bar)

        align_titles(fig, colorbar_axes)
        fig.savefig(figure_file, dpi=200, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    return shown.mean()


def save_showcase_figures(showcase_dir, paths, names, images, means, k, target, suffix, cut):
    """Save the showcase figure of each test image, and print how many pixels the cut keeps."""
    showcase_dir.mkdir(exist_ok=True)
    shown = []
    for i, (path, name) in enumerate(zip(paths, names)):
        true_map = images["true_maps"][i, k]
        beam_pixels = beam_fwhm_pixels(path, true_map.shape[1])
        shown.append(
            save_showcase_figure(
                showcase_dir / f"{name}{suffix}.png",
                target,
                images["cubes"][i],
                images["fovs_kpc"][i],
                true_map,
                means[i, k],
                beam_pixels,
                cut,
            )
        )
    cut_text = "no cut" if cut is None else f"cut at {cut:g} cm^-2"
    print(f"Showcase figures ({cut_text}, {np.mean(shown):.0%} of pixels shown): {showcase_dir}/")  # noqa: T201


def main():
    args = parse_args()
    configure_logging(verbose=args.verbose, quiet=args.quiet)
    model_path, run_name, weights_dir = find_checkpoint(args.network_dir, args.run_name, args.epoch)
    output_dir = args.output_dir or args.network_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Network: {model_path}.pt")  # noqa: T201

    model, metadata = load_model(str(model_path))
    targets = metadata["target"]
    epochs_trained = int(metadata.get("epochs_trained", tomllib.loads(metadata["hyperparams_text"])["epochs"]))
    default_history = weights_dir.parent / "DiagnosticOutputs" / "diagnostics" / f"{run_name}_LossesAndAccuracies.hdf5"
    history = load_history(args.history or default_history, epochs_trained)

    # The test images, found as training found them
    datasets = tomllib.loads(metadata["datasets_text"])
    sources = dataset_sources(datasets["testing"], "testing", args.data_dir or datasets.get("data_dir"))
    paths = find_vof_images(sources, datasets["inclinations"], datasets.get("suffix", ""))
    names = [Path(path).stem.removesuffix("_image_fullSpectra") for path in paths]
    print(f"Predicting {len(paths)} test images")  # noqa: T201
    predicts_curves = "radial_bins" in metadata
    n_rings = int(metadata["radial_bins"]) if predicts_curves else args.n_rings
    images = load_test_images(paths, targets, n_rings, args.detection)

    predictions = list(predict(model, metadata, paths, return_std=True))
    means = np.array([mean for _, mean, _ in predictions])  # (n_images, n_targets, ...)
    has_stds = all(std is not None for _, _, std in predictions)
    stds = np.array([std for _, _, std in predictions]) if has_stds else None

    for k, target in enumerate(targets):
        suffix = "" if len(targets) == 1 else f"_{target}"
        target_stds = stds[:, k] if has_stds else None
        if predicts_curves:
            curves, sigmas = means[:, k], target_stds
        else:
            ring = ring_index(means.shape[2:], images["fovs_kpc"][0], n_rings)
            # Curve 1-sigmas assume errors shared within each beam (see _ring_curve)
            beams = [beam_fwhm_pixels(path, means.shape[-1]) for path in paths]
            binned = [
                _ring_curve(
                    ring,
                    n_rings,
                    target,
                    means[i, k],
                    images["true_mass"][i],
                    stds[i, k] if has_stds else None,
                    beams[i],
                )
                for i in range(len(paths))
            ]
            curves = np.array([curve for curve, _ in binned])
            sigmas = np.array([sigma for _, sigma in binned]) if has_stds else None
            if has_stds:
                beam = np.median(beams)
                factor = np.sqrt(BEAM_AREA_PER_FWHM2) * beam
                print(f"Ring 1σ scaled by sqrt(pixels per beam): {factor:.2g}x (median beam {beam:.2g} px)")  # noqa: T201

            map_figure = output_dir / f"{model_path.name}_test_maps{suffix}.png"
            save_test_map_summary(
                map_figure,
                images,
                names,
                images["true_maps"][:, k],
                means[:, k],
                target_stds,
                target,
                images["true_mass"],
                images["detected"],
                n_rings,
                beams,
            )
            print(f"Map figure: {map_figure}")  # noqa: T201
            if not args.no_showcase:
                cut = args.detection if args.showcase_cut is None else args.showcase_cut or None  # 0: no cut
                showcase_dir = output_dir / f"{model_path.name}_showcase"
                save_showcase_figures(showcase_dir, paths, names, images, means, k, target, suffix, cut)

        true_curves = images["true_curves"][:, k]
        curve_figure = output_dir / f"{model_path.name}_test_curves{suffix}.png"
        save_test_summary(curve_figure, {**images, "true_curves": true_curves}, names, curves, sigmas, history, target)
        print(f"Curve figure: {curve_figure}")  # noqa: T201
        residuals = np.abs(curves - true_curves)
        print(f"{target} curve RMS error: {np.sqrt(np.mean(residuals**2)):.4g}")  # noqa: T201
        if sigmas is not None:
            within, within_3 = np.mean(residuals < sigmas), np.mean(residuals < 3 * sigmas)
            print(f"Within predicted 1σ: {within:.0%} of rings ({within_3:.0%} within 3σ)")  # noqa: T201


if __name__ == "__main__":
    main()
