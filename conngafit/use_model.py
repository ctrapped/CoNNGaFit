"""Functions to run a network trained by conngafit.train_model on HI spectral datacubes: VOF outputs, or real
observations converted with fits_to_conngafit.py. See scripts/run_inference.py for an example."""

import logging
import os
import tomllib

import h5py
import numpy as np
import torch
from matplotlib import pyplot as plt

from conngafit.datasets import (
    TARGET_SETTINGS,
    CoNNGaFitImageInferenceDataset,
    LabelScaling,
    image_transform,
    ring_radii,
)
from conngafit.models.unet3d_ddpm import summarize_samples
from conngafit.networks import DIFFUSION_NETWORKS, build_model
from conngafit.plotting import make_image

logger = logging.getLogger(__name__)

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path):
    """Rebuild a network from conngafit.train_model's <model_path>.hdf5 and load <model_path>.pt.
    Returns (model in eval mode, dict of the checkpoint's metadata)."""
    with h5py.File(model_path + ".hdf5", "r") as hf:
        if "hyperparams_text" not in hf:
            raise ValueError(f"{model_path}.hdf5 wasn't written by conngafit.train_model (no hyperparams_text)")
        metadata = {key: hf[key][()] for key in hf}
        # The targets in the order of the network's output maps
        targets = hf["target"].asstr()[()]  # One name (older checkpoints) or an array of names
        metadata["target"] = np.atleast_1d(targets).tolist()
    for key, value in metadata.items():  # h5py reads strings back as bytes
        if isinstance(value, bytes):
            metadata[key] = value.decode()
    if "network" not in metadata:
        raise ValueError(f"{model_path}.hdf5 doesn't record its network")
    hyperparams = tomllib.loads(metadata["hyperparams_text"])
    radial_bins = int(metadata["radial_bins"]) if "radial_bins" in metadata else None
    input_shape = tuple(int(n) for n in metadata["input_shape"])
    n_maps = len(metadata["target"])
    output_shape = (radial_bins,) if radial_bins is not None else None  # A radial curve, or a map on the cube's grid
    model = build_model(metadata["network"], input_shape, hyperparams, output_shape=output_shape, n_maps=n_maps)
    model = model.to(device)
    model.load_state_dict(torch.load(model_path + ".pt", map_location=device, weights_only=True))
    return model.eval(), metadata


def predict(model, metadata, image_paths, save_latent_images=False, return_std=False, return_samples=False):
    """Run the network on each datacube in image_paths.

    Predictions are in physical units, with one map or radial curve per target in metadata["target"]:
    shape (n_targets, nY, nX) for maps, or (n_targets, n_bins) for radial curves.

    Yields:
        (name, prediction) by default.
        (name, prediction, std) with return_std. std is the ddpm network's
            posterior standard deviation, or the predicted 1-sigma of a network trained with predict_variance.
            Otherwise None.
        (name, samples) with return_samples (ddpm only). samples are the n_samples joint posterior samples,
            shape (n_samples, *prediction.shape), for propagating into quantities derived from several targets.

    save_latent_images is not supported by the ddpm network.
    """
    if save_latent_images and metadata["network"] in DIFFUSION_NETWORKS:
        raise ValueError("save_latent_images needs the resblock network")
    if return_samples and metadata["network"] not in DIFFUSION_NETWORKS:
        raise ValueError("return_samples needs a ddpm network")
    image_mean, image_stdv = metadata["image_stats"]  # Normalized like the training images
    input_asinh_scale = metadata.get("input_asinh_scale")  # Only with input_scaling = "asinh"
    # Each target's label scaling, shaped to broadcast over its map (or radial curve)
    stats_shape = (-1, 1) if "radial_bins" in metadata else (-1, 1, 1)
    label_offset, label_scale = (np.reshape(stats, stats_shape) for stats in metadata["label_stats"])
    label_asinh_scale = metadata.get("label_asinh_scale")  # Only with label_scaling = "asinh"
    if label_asinh_scale is not None:
        label_asinh_scale = np.reshape(label_asinh_scale, stats_shape)
    label_scaling = LabelScaling(label_offset, label_scale, label_asinh_scale)
    dataset = CoNNGaFitImageInferenceDataset(
        image_paths, transform=image_transform(image_mean, image_stdv, input_asinh_scale)
    )
    for name, image in zip(dataset.names, dataset):
        cube = image[None].float().to(device)
        with torch.no_grad():
            if metadata["network"] in DIFFUSION_NETWORKS:
                samples = model.sample(cube, int(metadata["n_samples"]))[:, 0]  # (n_samples, n_maps, nY, nX)
            else:
                output = model(cube, save_latent_images)
                mean, logvar = output if model.predict_variance else (output, None)
        if metadata["network"] in DIFFUSION_NETWORKS:
            # Each posterior sample in physical units, then their center and spread (see summarize_samples): their
            # mean and standard deviation, or, with label_scaling = "asinh", their median and half 15.9th-84.1st
            # percentile width, which a few samples in the tails of asinh's exponential inverse don't dominate
            samples = label_scaling.to_physical(samples.cpu().numpy())
            if return_samples:
                yield name, samples
                continue
            pred, std = (t.numpy() for t in summarize_samples(torch.from_numpy(samples), model.summary))
        else:
            scaled = mean.cpu().numpy()[0]
            pred = label_scaling.to_physical(scaled)  # Back to physical units
            std = None
            if logvar is not None:  # The 1-sigma, exp(logvar / 2), in physical units
                std = label_scaling.sigma_to_physical(scaled, torch.exp(0.5 * logvar).cpu().numpy()[0])
        if not return_std:
            yield name, pred
            continue
        yield name, pred, std


def ring_radii_kpc(path, n_bins):
    """Ring centers in kpc for path's radial curve (see radial_profile), or None if path doesn't record its size."""
    with h5py.File(path, "r") as hf:
        if "fov_kpc" in hf.attrs:  # VOF outputs
            fov_kpc = hf.attrs["fov_kpc"]
        elif "pixel_res_kpc" in hf:  # fits_to_conngafit.py outputs
            fov_kpc = hf["pixel_res_kpc"][()] * hf["spectra"].shape[1]
        else:
            return None
    return ring_radii(fov_kpc, n_bins)


def save_radial_curve(curve, radii, output, param_label, unit_label, uncertainty=None):
    """Save a predicted radial curve to output + "radialPlot.png" and output + "radialPlot.hdf5". With uncertainty
    (the predicted 1-sigma of each ring), its +/-1 sigma is shaded around the curve and saved too."""
    x = np.arange(len(curve)) if radii is None else radii
    plt.figure()
    plt.plot(x, curve, "k", lw=2.5, label="Prediction")
    if uncertainty is not None:
        plt.fill_between(x, curve - uncertainty, curve + uncertainty, color="k", alpha=0.2, lw=0, label=r"$\pm1\sigma$")
    plt.axhline(0, color="k", ls="--", lw=1.5, label="Zero line")
    plt.xlabel("Radial bin" if radii is None else "Radius [kpc]")
    plt.ylabel(param_label + " " + unit_label)
    plt.legend()
    plt.savefig(output + "radialPlot.png", bbox_inches="tight")  # "tight" keeps the y-axis label in the figure
    plt.close()

    with h5py.File(output + "radialPlot.hdf5", "w") as hf:
        hf.create_dataset("prediction", data=curve)
        if uncertainty is not None:
            hf.create_dataset("uncertainty", data=uncertainty)
        if radii is not None:
            hf.create_dataset("r_plot", data=radii)


def run_inferences(model_path, image_paths, output_prefix, save_latent_images=False):
    """Run the network at model_path (no .pt/.hdf5 extension) on each datacube in image_paths, saving a PNG and an
    hdf5 of each prediction under output_prefix: <name>_projectionMap for maps, <name>_radialPlot for radial curves.
    Each target's outputs are named <name>_<target>_. Networks trained with predict_variance also save and plot each
    prediction's 1-sigma uncertainty."""
    logger.info("Using %s device", device)
    model, metadata = load_model(model_path)
    targets = metadata["target"]
    logger.info("Loaded %s (%s, %s network)", model_path, ", ".join(targets), metadata["network"])

    image_paths = list(image_paths)
    os.makedirs(os.path.dirname(output_prefix) or ".", exist_ok=True)
    predictions = predict(model, metadata, image_paths, save_latent_images, return_std=True)
    for path, (name, preds, stds) in zip(image_paths, predictions):
        for m, target in enumerate(targets):
            param_label, unit_label, _ = TARGET_SETTINGS[target]
            pred = preds[m]
            std = None if stds is None else stds[m]
            output = f"{output_prefix}{name}_{target}_"
            if pred.ndim == 1:
                radii = ring_radii_kpc(path, len(pred))
                save_radial_curve(pred, radii, output, param_label, unit_label, uncertainty=std)
            else:
                # Predictions are already in physical units
                make_image(
                    pred,
                    output,
                    sim_to_physical_units=1,
                    param_label=param_label,
                    unit_label=unit_label,
                    uncertainty=std,
                )
            logger.info("Saved %s", output)

    logger.info("Done!")


def read_image_list(path):
    """Datacube paths from a text/CSV file: the first comma-separated field of each non-blank line."""
    with open(path) as f:
        return [line.split(",")[0].strip() for line in f if line.strip()]
