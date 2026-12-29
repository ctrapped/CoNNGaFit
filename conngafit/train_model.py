"""Train a CoNNGaFit network: train() takes the hyperparameters and datasets as dicts, with the same keys as the
files in configs/ (see configs/*.toml for what each one does; networks.py lists each network's hyperparameter keys).
scripts/train_model_unet.py runs it from the command line on those files.

train() saves the trained network to <network_dir>/<run_name>.pt and .hdf5, and diagnostic images and plots to
<output_dir>/images/ and <output_dir>/diagnostics/.
"""

import json
import logging
import os
import random
import tomllib
from dataclasses import dataclass
from functools import partial

import h5py
import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader

from conngafit import plotting
from conngafit.datasets import (
    INPUT_SCALINGS,
    LABEL_SCALINGS,
    TARGET_SETTINGS,
    AsinhCompress,
    CoNNGaFitImageDataset,
    LabelScaling,
    image_transform,
    inclination_folders,
)
from conngafit.models.unet3d_ddpm import GaussianDiffusion
from conngafit.networks import (
    DIFFUSION_NETWORKS,
    HYPERPARAM_KEYS,
    OPTIONAL_HYPERPARAM_KEYS,
    build_model,
    model_summary,
)

logger = logging.getLogger(__name__)

# Keys every datasets dict must have, and may have
DATASET_KEYS = {
    "target",
    "augment",
    "inclinations",
    "radial_bins",
    "radial_projection",
    "training",
    "validation",
    "testing",
}
OPTIONAL_DATASET_KEYS = {"data_dir", "suffix"}
# Predictions within this many standard deviations of their target's training labels count as accurate
ACCURACY_TOLERANCE = 0.1
# The hyperparameters' checkpoint_every when it isn't set: save the network every this many epochs
DEFAULT_CHECKPOINT_EVERY = 5
# label_scaling = "asinh" stays linear up to this percentile of the nonzero |label|
ASINH_SCALE_PERCENTILE = 90


def check_keys(params, keys, optional_keys, name):
    """Raise ValueError if params is missing any of keys, or has a key that isn't in keys or optional_keys, so typos
    aren't silently ignored."""
    missing, unknown = keys - params.keys(), params.keys() - keys - optional_keys
    if missing or unknown:
        raise ValueError(f"{name}: missing keys {sorted(missing)}, unrecognized keys {sorted(unknown)}")


def to_toml(params):
    """TOML text of a parameter dict: each value, then each dict value as a [table] (JSON literals are valid TOML for
    strings, numbers, booleans and lists)."""

    def line(key, value):
        key = key if key.isidentifier() else json.dumps(key)
        return f"{key} = {json.dumps(value, default=str)}"  # default=str writes Paths as strings

    values = [line(key, value) for key, value in params.items() if not isinstance(value, dict)]
    tables = []
    for name, table in params.items():
        if isinstance(table, dict):
            tables += [f"[{name}]"] + [line(str(key), value) for key, value in table.items()]
    return "\n".join(values + tables) + "\n"


def load_hyperparams(path):
    """The hyperparameters in a TOML file, as a dict for train()."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_datasets(path):
    """The datasets in a TOML file, as a dict for train(). Its galaxy directories are relative to data_dir, which is
    itself relative to the file's folder (and is the file's folder if not given)."""
    with open(path, "rb") as f:
        datasets = tomllib.load(f)
    data_dir = os.path.expanduser(datasets.get("data_dir", ""))
    datasets["data_dir"] = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), data_dir))
    return datasets


def dataset_sources(section, name, data_dir=None):
    """Check a datasets section ({VOF output directory: snapshots}) and resolve each directory relative to data_dir
    (default: the current directory). Returns the dict datasets.py expects."""
    if not isinstance(section, dict):
        raise ValueError(f"datasets: {name} should be a dict of VOF output directories and their snapshots")
    base = os.path.expanduser(str(data_dir or ""))
    return {os.path.abspath(os.path.join(base, os.path.expanduser(d))): snaps for d, snaps in section.items()}


def check_hyperparams(hyperparams):
    """Raise ValueError if hyperparams is missing a key its network needs, has an unrecognized key, or has an
    invalid value."""
    network = hyperparams.get("network")  # Sets which keys hyperparams must have
    if network not in HYPERPARAM_KEYS:
        raise ValueError(f"hyperparams: network = {network!r} should be one of {sorted(HYPERPARAM_KEYS)}")
    check_keys(hyperparams, HYPERPARAM_KEYS[network], OPTIONAL_HYPERPARAM_KEYS[network], "hyperparams")
    label_scaling = hyperparams["label_scaling"]
    if label_scaling not in LABEL_SCALINGS:
        raise ValueError(
            f'hyperparams: label_scaling = {label_scaling!r} should be "none", "symmetric", "one-sided" or "asinh"'
        )
    mass_weight_power = hyperparams.get("mass_weight_power", 0)
    if not mass_weight_power >= 0:
        raise ValueError(f"hyperparams: mass_weight_power = {mass_weight_power!r} should be 0 or more")
    predict_variance = hyperparams.get("predict_variance", False)
    if not isinstance(predict_variance, bool):
        raise ValueError(f"hyperparams: predict_variance = {predict_variance!r} should be true or false")
    if predict_variance and label_scaling == "none":
        raise ValueError(
            'hyperparams: predict_variance = true needs label_scaling = "symmetric", "one-sided" or "asinh", '
            "since nn.GaussianNLLLoss floors the variance at 1e-6 in the units of the labels it trains on"
        )
    gaussian_beta = hyperparams.get("gaussian_beta", 0)
    if isinstance(gaussian_beta, bool) or not (isinstance(gaussian_beta, (int, float)) and 0 <= gaussian_beta <= 1):
        raise ValueError(f"hyperparams: gaussian_beta = {gaussian_beta!r} should be in [0, 1]")
    if gaussian_beta > 0 and not predict_variance:
        raise ValueError(f"hyperparams: gaussian_beta = {gaussian_beta!r} needs predict_variance = true")
    predict_every = hyperparams["predict_every"]
    if not (isinstance(predict_every, int) and predict_every >= 1):
        raise ValueError(f"hyperparams: predict_every = {predict_every!r} should be an integer of 1 or more")
    ema_decay = hyperparams.get("ema_decay", 0.999)  # On by default for every network; 0 uses the raw weights
    if not 0 <= ema_decay < 1:
        raise ValueError(f"hyperparams: ema_decay = {ema_decay!r} should be in [0, 1)")
    max_grad_norm = hyperparams["max_grad_norm"]  # 0: no gradient clipping
    if not max_grad_norm >= 0:
        raise ValueError(f"hyperparams: max_grad_norm = {max_grad_norm!r} should be 0 or more")
    optimizer_name = hyperparams.get("optimizer", "adam")
    if optimizer_name not in ("adam", "adamw"):
        raise ValueError(f'hyperparams: optimizer = {optimizer_name!r} should be "adam" or "adamw"')
    upsample_mode = hyperparams.get("upsample_mode", "interpolation")  # Each network's class sets the default
    if upsample_mode not in ("conv_transpose", "interpolation"):
        raise ValueError(
            f'hyperparams: upsample_mode = {upsample_mode!r} should be "conv_transpose" or "interpolation"'
        )
    input_scaling = hyperparams.get("input_scaling", "linear")
    if input_scaling not in INPUT_SCALINGS:
        raise ValueError(f'hyperparams: input_scaling = {input_scaling!r} should be "linear" or "asinh"')
    checkpoint_every = hyperparams.get("checkpoint_every", DEFAULT_CHECKPOINT_EVERY)
    if not (isinstance(checkpoint_every, int) and not isinstance(checkpoint_every, bool) and checkpoint_every >= 0):
        raise ValueError(f"hyperparams: checkpoint_every = {checkpoint_every!r} should be an integer of 0 or more")


def check_datasets(datasets):
    """Raise ValueError if datasets is missing a key, has an unrecognized key, or has invalid inclinations or suffix.
    The training, validation and testing sources are checked by dataset_sources, and the targets by the datasets."""
    check_keys(datasets, DATASET_KEYS, OPTIONAL_DATASET_KEYS, "datasets")
    inclination_folders(datasets["inclinations"], "datasets")
    suffix = datasets.get("suffix", "")
    if not isinstance(suffix, str):
        raise ValueError(f"datasets: suffix = {suffix!r} should be a string")


@dataclass
class TrainingResult:
    """What train() returns: the trained network's path (without .pt/.hdf5), each epoch's losses (the training
    objective), MSEs of the predicted mean and validation accuracies (NaN on epochs between predict_every; the
    training MSE is always NaN for the DDPMs, which don't predict the training set), each
    validation sample's accuracy every epoch, (n_validation, epochs), and the test set's final loss, MSE, accuracy and
    accuracy of each sample. With beta-NLL (gaussian_beta > 0), the *_nlls and final_test_nll also give the plain
    Gaussian NLL (otherwise NaN)."""

    model_path: str
    training_losses: np.ndarray
    validation_losses: np.ndarray
    training_mses: np.ndarray
    validation_mses: np.ndarray
    validation_accuracies: np.ndarray
    specific_accuracies: np.ndarray
    final_test_loss: float
    final_test_mse: float
    final_test_accuracy: float
    final_test_specific_accuracy: np.ndarray
    training_nlls: np.ndarray
    validation_nlls: np.ndarray
    final_test_nll: float


def weighted_mse_loss(pred, y, w):
    """Mean squared error, each pixel (or ring) weighted by w; all ones is plain MSE."""
    return torch.mean(w * nn.functional.mse_loss(pred, y, reduction="none"))


def weighted_gaussian_nll_loss(pred, y, logvar, w):
    """Gaussian NLL of (pred, exp(logvar)), each pixel (or ring) weighted by w; all ones is nn.GaussianNLLLoss."""
    return torch.mean(w * nn.functional.gaussian_nll_loss(pred, y, logvar.exp(), reduction="none"))


def weighted_beta_nll_loss(pred, y, logvar, w, beta=0.5):
    """beta-NLL (Seitzer et al. 2022) of (pred, exp(logvar)), each pixel (or ring) weighted by w: the Gaussian NLL of
    each value times its predicted variance ** beta, with no gradient through that factor. beta=0 is
    weighted_gaussian_nll_loss; beta=1 should train similarly to an MSE loss."""
    var = logvar.exp()
    nll = nn.functional.gaussian_nll_loss(pred, y, var, reduction="none")
    return torch.mean(w * var.detach().clamp(min=1e-6) ** beta * nll)


def compute_loss(model, x, y, w, t=None, noise=None):
    """The training loss for a batch of cubes x and labels y, each value weighted by w.
    If loss function is beta-NLL, also returns plain Gaussian NLL for monitoring.

    resblock: Gaussian NLL of (mean, exp(logvar)) if the network predicts its variance (beta-NLL with
        model.gaussian_beta > 0), otherwise MSE.
    ddpm: MSE between the noise added to y at timesteps t and the network's prediction of it. t and noise are drawn at random
        unless specified.
    """
    if isinstance(model, GaussianDiffusion):
        pred_noise, noise = model(x, y, t=t, noise=noise)
        return weighted_mse_loss(pred_noise, noise, w), None

    output = model(x)
    if model.predict_variance:
        pred, logvar = output
        if model.gaussian_beta > 0:
            loss = weighted_beta_nll_loss(pred, y, logvar, w, beta=model.gaussian_beta)
            return loss, weighted_gaussian_nll_loss(pred.detach(), y, logvar.detach(), w)
        return weighted_gaussian_nll_loss(pred, y, logvar, w), None
    return weighted_mse_loss(output, y, w), None


def predict_batch(model, x, n_samples=None):
    """(prediction, 1-sigma) for a batch of cubes x, in scaled label units.

    resblock: the predicted mean, and its 1-sigma exp(logvar / 2) if the network predicts its variance, otherwise None.
    ddpm: the mean and standard deviation of n_samples posterior samples.
    """
    if isinstance(model, GaussianDiffusion):
        return model.predict_with_uncertainty(x, n_samples)

    output = model(x)
    if model.predict_variance:
        pred, logvar = output
        return pred, torch.exp(0.5 * logvar)
    return output, None


def count_accurate(pred, y, tolerance):
    """Return (each sample's accuracy [%], number of accurate values) for a batch of predictions and labels, in the
    same units as tolerance: the values within tolerance of their label. tolerance is a number, or an array (such as each value's predicted
    1-sigma) that broadcasts against pred."""
    within = np.abs(pred - y) < tolerance
    return within.mean(axis=tuple(range(1, within.ndim))) * 100, within.sum()  # Over each sample's every value


def save_batch_outputs(
    x,
    y,
    pred,
    sigma,
    idx,
    dataset,
    image_output,
    epoch,
    targets,
    label_scaling,
    radial_bins,
    comp_images=True,
    saved=None,
    dataset_indices=None,
):
    """Save each sample's map (or curve) of each target in a batch as an hdf5 snapshot (and, with comp_images, a
    comparison image), named after its image via its dataset index (idx), so names stay correct with shuffled
    batches, after the target and after the epoch.

    x, y, pred, sigma: the batch's cubes, labels, predictions and their 1-sigma (see predict_batch, or None), in
        scaled label units; label_scaling (a datasets.LabelScaling) converts them back to physical units.
    saved: if given, a list the batch's (predictions, labels) in physical units are appended to, for
        plotting.save_correlation_plots.
    dataset_indices: if given, save only the samples with these dataset indices.
    """
    np_x = x.cpu().float().detach().numpy()
    np_y = label_scaling.to_physical(y.cpu().float().detach().numpy())
    scaled_pred = pred.cpu().detach().numpy()
    np_pred = label_scaling.to_physical(scaled_pred)
    np_sigma = None if sigma is None else label_scaling.sigma_to_physical(scaled_pred, sigma.cpu().detach().numpy())
    # Radial curves are plotted as curves, not maps
    make_comp_image = plotting.make_comp_image_1d if radial_bins is not None else plotting.make_comp_image
    for m, target in enumerate(targets):
        param_label, unit_label, bin_op = TARGET_SETTINGS[target]
        target_sigma = None if np_sigma is None else np_sigma[:, m]
        for tt in range(len(idx)):
            if dataset_indices is not None and int(idx[tt]) not in dataset_indices:
                continue
            output_name = f"{image_output}_{dataset.names[int(idx[tt])]}_{target}_Epoch{epoch}"
            if comp_images:
                # Radial curves are plotted against the radius of each ring, from the image's field of view
                radii = {"radii": dataset.radii(int(idx[tt]))} if radial_bins is not None else {}
                make_comp_image(
                    np_pred[:, m],
                    np_y[:, m],
                    np_x,
                    output_name + ".png",
                    tt,
                    sim_to_physical_units=1,
                    param_label=param_label,
                    unit_label=unit_label,
                    bin_op=bin_op,
                    uncertainty=target_sigma,
                    **radii,
                )  # Labels are already in physical units
            plotting.save_hdf5(np_y[:, m], np_pred[:, m], output_name + ".hdf5", tt, uncertainty=target_sigma)
    if saved is not None:
        saved.append((np_pred, np_y))


def comparison_samples(dataset, n_examples):
    """The dataset indices of n_examples images spread evenly through dataset, each unaugmented (such as no copies with rotations and flips), for the snapshots made every snapshot_every epochs."""
    n_files, n_augmentations = len(dataset.img_paths), len(dataset.augmentations)
    files = np.linspace(0, n_files - 1, min(n_examples, n_files)).astype(int)
    return set((files * n_augmentations).tolist())


def train_loop(
    model, dataloader, optimizer, device, predict, ema_model, max_grad_norm, n_samples=None, save_batch=None
):
    """Run one training epoch: iterate the dataloader and backprop compute_loss each batch. Clips the total
    gradient norm to max_grad_norm (if > 0) and logs the epoch's mean gradient norm and how often it was clipped.

    predict: also predict each batch, to score the MSE of the predicted mean (made every predict_every epochs).
    save_batch: if given, called with each batch's (x, y, pred, sigma, idx) to save its outputs (see
        save_batch_outputs); only called on batches that are predicted.
    ema_model: an AveragedModel of model, updated after every optimizer step. Every prediction comes from it
        instead of the raw model.
    Returns (loss, MSE of the predicted mean, Gaussian NLL), each averaged over all batches in the epoch; the MSE is
    NaN if no batch was predicted. Gaussian NLL is NaN unless loss is beta-NLL (see compute_loss).
    """
    model.train()
    epoch_loss, epoch_mse, epoch_nll = 0.0, 0.0, 0.0
    n_predicted = 0  # Batches with predictions, made every predict_every epochs
    num_batches = len(dataloader)
    epoch_grad_norm, n_clipped = 0.0, 0  # Total gradient norm before clipping, and how many batches were clipped

    for batch, (x, y, w, idx) in enumerate(dataloader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        w = w.to(device, non_blocking=True)

        loss, nll = compute_loss(model, x.float(), y.float(), w.float())
        epoch_loss += loss.item()
        if nll is not None:
            epoch_nll += nll.item()

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        # clip_grad_norm_ rescales all gradients together (keeping their direction) when their total norm exceeds
        # clip_at, and returns the norm before clipping; with an infinite limit it only measures it
        clip_at = max_grad_norm if max_grad_norm > 0 else float("inf")
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip_at).item()
        epoch_grad_norm += grad_norm
        if grad_norm > clip_at:
            n_clipped += 1
        optimizer.step()
        ema_model.update_parameters(model)

        if predict:
            with torch.no_grad():
                pred, sigma = predict_batch(ema_model.module, x.float(), n_samples)
            n_predicted += 1
            epoch_mse += nn.functional.mse_loss(pred, y.float()).item()
            if save_batch is not None:
                save_batch(x, y, pred, sigma, idx)

        if batch % 100 == 0:
            logger.info("loss: %7f [%5d/%5d]", loss.item(), batch * len(x), len(dataloader.dataset))

    logger.info(
        "Mean gradient norm %.3g, clipped in %d of %d batches", epoch_grad_norm / num_batches, n_clipped, num_batches
    )
    epoch_nll = epoch_nll / num_batches if nll is not None else np.nan
    if nll is not None:
        logger.info("Training: avg Gaussian NLL %8f", epoch_nll)
    return epoch_loss / num_batches, (epoch_mse / n_predicted if n_predicted else np.nan), epoch_nll


def evaluate(
    model,
    dataloader,
    device,
    predict,
    accuracy_tolerance,
    name,
    n_samples=None,
    save_batch=None,
    fixed_draws=None,
    to_physical=None,
):
    """Evaluate the model on the validation or test set (no gradient updates). Accuracy is the percentage of values
    (pixels or rings) within accuracy_tolerance of their label, in the units to_physical converts the scaled labels and
    predictions to (physical units, from train; None leaves them scaled). If the model gives an uncertainty (predict_variance,
    or the ddpm's posterior spread), the log line also gives the percentage whose predicted 1-sigma interval includes
    their label.

    predict: also predict each batch, to score the MSE of the predicted mean and the accuracy (made every
        predict_every epochs and on the final epoch).
    save_batch: if given, called with each batch's (x, y, pred, sigma, idx) to save its outputs (see
        save_batch_outputs).
    fixed_draws: for the ddpm network, one (t, noise) pair per batch, so every epoch's denoising
        loss scores the same noisy maps; None draws new ones.
    Returns (loss, mse, accuracy, specific_accuracy, nll) where mse is the MSE of the predicted mean,
    specific_accuracy is the accuracy of every sample in the set and nll is the Gaussian NLL. The mse and accuracies
    are NaN without predict, and nll unless the loss is beta-NLL (see compute_loss).
    """
    model.eval()
    num_batches = len(dataloader)
    summed_loss, summed_mse, summed_nll, correct = 0, 0, 0, 0
    correct_1sigma = 0  # Values whose predicted 1-sigma includes their label, with an uncertainty
    total = 0
    has_sigma = False
    specific_accuracy = np.full(len(dataloader.dataset), np.nan)

    with torch.no_grad():
        for batch, (x, y, w, idx) in enumerate(dataloader):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            w = w.to(device, non_blocking=True)

            t, noise = fixed_draws[batch] if fixed_draws is not None else (None, None)
            loss, nll = compute_loss(model, x.float(), y.float(), w.float(), t=t, noise=noise)
            summed_loss += loss.item()
            if nll is not None:
                summed_nll += nll.item()
            if not predict:  # Predictions are made every predict_every epochs
                continue
            pred, sigma = predict_batch(model, x.float(), n_samples)
            summed_mse += nn.functional.mse_loss(pred, y.float()).item()

            np_pred = pred.cpu().float().detach().numpy()
            np_y = y.cpu().float().detach().numpy()

            # Accuracy within a tolerance in physical units, the same for every value whatever the label scaling
            physical = to_physical or (lambda a: a)
            specific_accuracy[idx.numpy()], n_correct = count_accurate(
                physical(np_pred), physical(np_y), accuracy_tolerance
            )
            if sigma is not None:  # Also count the labels within their predicted 1-sigma, in scaled units
                has_sigma = True
                correct_1sigma += count_accurate(np_pred, np_y, sigma.cpu().float().detach().numpy())[1]
            correct += n_correct
            total += np.size(np_y)

            if save_batch is not None:
                save_batch(x, y, pred, sigma, idx)

    accuracy = correct / total * 100 if total else np.nan
    mean_loss = summed_loss / num_batches
    mse = summed_mse / num_batches if total else np.nan
    mean_nll = summed_nll / num_batches if nll is not None else np.nan  # Every batch has one, or none does
    if has_sigma:
        logger.info(
            "%s: accuracy %.1f%%, within 1-sigma %.1f%%, avg loss %8f, avg MSE %8f",
            name,
            accuracy,
            correct_1sigma / total * 100,
            mean_loss,
            mse,
        )
    else:
        logger.info("%s: accuracy %.1f%%, avg loss %8f, avg MSE %8f", name, accuracy, mean_loss, mse)
    if np.isfinite(mean_nll):
        logger.info("%s: avg Gaussian NLL %8f", name, mean_nll)

    return mean_loss, mse, accuracy, specific_accuracy, mean_nll


def training_statistics(dataset, asinh_scale=None):
    """One pass over the training files, one cube in memory at a time: the image normalization (the mean and
    standard deviation of every pixel of every cube, after asinh(cube / asinh_scale) if asinh_scale is given) and each
    file's label, (n_maps, nY, nX) or (n_maps, n_rings)."""
    compress = None if asinh_scale is None else AsinhCompress(asinh_scale)
    # Every cube has the same size, so the training set's mean (and mean of squares) is the mean of each cube's
    cube_means, cube_mean_squares, labels = [], [], []
    for i in range(len(dataset.img_paths)):
        cube = dataset.image(i)
        if compress is not None:
            cube = compress(cube)
        cube_means.append(cube.mean(dtype=np.float64))
        cube_mean_squares.append(np.square(cube, dtype=np.float64).mean())
        labels.append(dataset.label(i))
    training_mean = np.mean(cube_means)
    training_stdv = np.sqrt(np.mean(cube_mean_squares) - training_mean**2)  # var = E[x²] - E[x]²
    after = "" if asinh_scale is None else f" (after asinh(x / {asinh_scale:.4g}))"
    logger.info("Image normalization%s: mean = %.4g, stdv = %.4g", after, training_mean, training_stdv)
    return training_mean, training_stdv, labels


def calc_label_scaling(labels, label_scaling, targets):
    """Each target's label scaling, from every training label: labels are scaled for training and predictions, and
    scaled back to physical units for every saved output and plot.
      "none"      - unscaled
      "symmetric" - divide by max(|label|), to [-1, 1] (e.g. radial momentum)
      "one-sided" - map [min(label), max(label)] to [-1, 1] (e.g. rotational velocity)
      "asinh"     - asinh(label / s), then divided by its max(|.|), to [-1, 1]: linear for |label| << s and
                    logarithmic above, so a few extreme values don't squeeze the rest toward 0 (e.g. radial velocity
                    or mass flux, with outflows far faster than most of the gas). s is the ASINH_SCALE_PERCENTILE
                    (90th) percentile of the nonzero |label|: the extremes, which inflate the standard deviation,
                    don't move it, and the many faint pixels that set the median don't make it so small that the
                    compression is extreme. The larger max|label| / s, the more a small error in the scaled units is
                    magnified in physical units, which matters most for the DDPM's samples
    Also gives an accuracy tolerance, in physical units: ACCURACY_TOLERANCE label standard deviations.

    Returns (datasets.LabelScaling, accuracy_tolerance), each target's statistics shaped to broadcast over its map or
    curve: (n_maps, 1, 1) for maps, (n_maps, 1) for radial curves.
    """
    n_maps = len(targets)
    all_labels = np.concatenate([label.reshape(n_maps, -1) for label in labels], axis=1)  # (n_maps, every value)
    label_std = np.std(all_labels, axis=1, keepdims=True)
    label_offset, label_scale, asinh_scale = np.zeros((n_maps, 1)), np.ones((n_maps, 1)), None
    if label_scaling == "symmetric":
        label_scale = np.max(np.abs(all_labels), axis=1, keepdims=True)
    elif label_scaling == "one-sided":
        label_max = np.max(all_labels, axis=1, keepdims=True)
        label_min = np.min(all_labels, axis=1, keepdims=True)
        label_offset = (label_max + label_min) / 2
        label_scale = (label_max - label_min) / 2
    elif label_scaling == "asinh":
        # Labels of 0 (e.g. pixels with no gas) are left out, so they don't pull s to 0
        nonzero = [np.abs(values[values != 0]) for values in all_labels]
        if not all(len(values) for values in nonzero):
            zero = [target for target, values in zip(targets, nonzero) if not len(values)]
            raise ValueError(f"label_scaling = 'asinh' needs {zero} training labels that aren't all 0")
        asinh_scale = np.array([[np.percentile(values, ASINH_SCALE_PERCENTILE)] for values in nonzero])
        label_scale = np.max(np.abs(np.arcsinh(all_labels / asinh_scale)), axis=1, keepdims=True)
    if label_scaling != "none":
        for m, target in enumerate(targets):
            if not label_scale[m, 0] > 0:
                raise ValueError(
                    f"label_scaling = {label_scaling!r} needs {target} training labels that aren't constant"
                )
            asinh = "" if asinh_scale is None else f"asinh scale = {asinh_scale[m, 0]:.4g}, "
            logger.info(
                "Label scaling of %s (%s): %soffset = %.4g, scale = %.4g",
                target,
                label_scaling,
                asinh,
                label_offset[m, 0],
                label_scale[m, 0],
            )

    accuracy_tolerance = ACCURACY_TOLERANCE * label_std
    for target, tolerance in zip(targets, accuracy_tolerance[:, 0]):
        logger.info("Accuracy tolerance of %s = %.4g (physical units)", target, tolerance)

    # Shape each target's statistics, (n_maps, 1) so far, to broadcast over its map (or curve)
    per_target = (n_maps,) + (1,) * (labels[0].ndim - 1)
    scaling = LabelScaling(
        label_offset.reshape(per_target),
        label_scale.reshape(per_target),
        None if asinh_scale is None else asinh_scale.reshape(per_target),
    )
    return scaling, accuracy_tolerance.reshape(per_target)


def default_num_workers():
    """Default number of workers for data loading. Gives up to 8 of the CPUs, leaving one for the main process.
    Set to 0 when training on a CPU."""
    if not torch.cuda.is_available():
        return 0
    try:
        n_cpus = len(os.sched_getaffinity(0))  # The CPUs allocated to this process (Linux)
    except AttributeError:  # macOS and Windows
        n_cpus = os.cpu_count() or 1
    return max(0, min(8, n_cpus - 1))


def make_dataloaders(training_data, validation_data, test_data, batch_size=None, test_batch_size=None, num_workers=0):
    """DataLoaders for the training, validation and test sets. The training set is reshuffled every epoch.

    batch_size: training batch size. Default: about a tenth of the training set, at least 2 (BatchNorm needs more
        than 1 sample per batch while training); 0 trains on the whole set as one batch.
    test_batch_size: validation and testing batch size. Default: about a tenth of the validation set, at least 1
        (evaluation uses BatchNorm's stored statistics, so 1 is safe); with batch_size 0, the whole validation set.
    num_workers: worker processes that read and transform samples in parallel, preparing the next batches while the
        GPU trains on the current one. 0 loads each batch in the main process.
    """
    if batch_size is None:
        batch_size = max(2, len(training_data) // 10)
    if batch_size == 0:  # Full-batch training, and evaluation
        batch_size, test_batch_size = len(training_data), len(validation_data)
    elif test_batch_size is None:
        test_batch_size = max(1, len(validation_data) // 10)
    loader_settings = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    if num_workers > 0:
        # Keep the workers (and the dataset caches they fill) alive between epochs, and have each prepare 2 batches ahead
        loader_settings.update(persistent_workers=True, prefetch_factor=2)
    training_loader = DataLoader(training_data, batch_size=batch_size, shuffle=True, **loader_settings)
    validation_loader = DataLoader(validation_data, batch_size=test_batch_size, **loader_settings)
    test_loader = DataLoader(test_data, batch_size=test_batch_size, **loader_settings)
    logger.info(
        "Data loaded: %d training batches of up to %d samples per epoch, %d loading workers",
        len(training_loader),
        batch_size,
        num_workers,
    )
    return training_loader, validation_loader, test_loader


def save_checkpoint(
    model_path,
    model,
    *,
    image_stats,
    label_scaling,
    hyperparams,
    hyperparams_text,
    datasets_text,
    run_name,
    input_shape,
    targets,
    radial_bins,
    radial_projection,
    input_asinh_scale=None,
    epochs_trained=None,
):
    """Save the trained network's weights to model_path + ".pt", and to model_path + ".hdf5" everything needed to
    rebuild and use it (see use_model.load_model): the image normalization (image_stats, its mean and standard
    deviation, and input_asinh_scale with input_scaling = "asinh"), each target's label scaling (label_stats, its
    offset and scale, and label_asinh_scale with label_scaling = "asinh"; see datasets.LabelScaling), every
    hyperparameter, the parameter text of both files, and epochs_trained if given."""
    torch.save(model.state_dict(), model_path + ".pt")

    with h5py.File(model_path + ".hdf5", "w") as hf_norm:
        hf_norm.create_dataset("image_stats", data=np.array(image_stats))
        if input_asinh_scale is not None:  # image_stats are then of asinh(cube / input_asinh_scale)
            hf_norm.create_dataset("input_asinh_scale", data=input_asinh_scale)
        hf_norm.create_dataset(
            "label_stats", data=np.stack([label_scaling.offset.ravel(), label_scaling.scale.ravel()])
        )  # (2, n_maps): an offset and a scale for each target
        if label_scaling.asinh_scale is not None:  # (n_maps,): label_stats are then of asinh(label / label_asinh_scale)
            hf_norm.create_dataset("label_asinh_scale", data=label_scaling.asinh_scale.ravel())
        for key, value in hyperparams.items():  # Every hyperparameter of the network, including network itself
            hf_norm.create_dataset(key, data=value)
        hf_norm.create_dataset("run_name", data=run_name)
        hf_norm.create_dataset("input_shape", data=input_shape)  # Needed to rebuild the network for inference
        # In the order of the network's output maps
        hf_norm.create_dataset("target", data=np.array(targets, dtype=h5py.string_dtype()))
        if radial_bins is not None:
            hf_norm.create_dataset("radial_bins", data=radial_bins)
            hf_norm.create_dataset("radial_projection", data=radial_projection)
        # The full parameter files, so every trained model records exactly what it was trained with
        hf_norm.create_dataset("hyperparams_text", data=hyperparams_text)
        hf_norm.create_dataset("datasets_text", data=datasets_text)
        if epochs_trained is not None:  # How far training got: less than epochs for a checkpoint saved during it
            hf_norm.create_dataset("epochs_trained", data=epochs_trained)


def save_history(output, result, training_names, validation_names, testing_names):
    """Save a run's loss history (a TrainingResult) and its sets' sample names to output + "_LossesAndAccuracies.hdf5"."""
    with h5py.File(output + "_LossesAndAccuracies.hdf5", "w") as hf_diagnostic:
        hf_diagnostic.create_dataset("training_losses", data=result.training_losses)
        hf_diagnostic.create_dataset("validation_losses", data=result.validation_losses)
        hf_diagnostic.create_dataset("training_mses", data=result.training_mses)
        hf_diagnostic.create_dataset("validation_mses", data=result.validation_mses)
        hf_diagnostic.create_dataset("validation_accuracies", data=result.validation_accuracies)
        hf_diagnostic.create_dataset("specific_accuracies", data=result.specific_accuracies)
        hf_diagnostic.create_dataset("training_names", data=training_names)
        hf_diagnostic.create_dataset("validation_names", data=validation_names)
        hf_diagnostic.create_dataset("testing_names", data=testing_names)
        hf_diagnostic.create_dataset("final_test_loss", data=result.final_test_loss)
        hf_diagnostic.create_dataset("final_test_mse", data=result.final_test_mse)
        hf_diagnostic.create_dataset("final_test_accuracy", data=result.final_test_accuracy)
        hf_diagnostic.create_dataset("final_test_specific_accuracy", data=result.final_test_specific_accuracy)
        hf_diagnostic.create_dataset("training_nlls", data=result.training_nlls)
        hf_diagnostic.create_dataset("validation_nlls", data=result.validation_nlls)
        hf_diagnostic.create_dataset("final_test_nll", data=result.final_test_nll)


def train(
    hyperparams,
    datasets,
    run_name=None,
    network_dir="NetworkWeights",
    output_dir="DiagnosticOutputs",
    save_diagnostics=True,
    batch_size=None,
    test_batch_size=None,
    num_workers=None,
    compare_every=0,
    compare_examples=4,
):
    """Train the network hyperparams["network"] on datasets, and return a TrainingResult.

    hyperparams, datasets: dicts with the keys of the files in configs/. Galaxy directories are relative to
        datasets["data_dir"], if given, or the current directory.
    run_name: names the network and every diagnostic output. Default: the targets.
    network_dir: where the trained network is saved.
    output_dir: where diagnostic outputs are saved.
    save_diagnostics: if False, save only the network and the loss history
        (<output_dir>/diagnostics/<run_name>_LossesAndAccuracies.hdf5), not the final-epoch snapshots, comparison
        images, or loss, accuracy and correlation plots.
    batch_size: training batch size. Default: about a tenth of the training set (at least 2); 0 trains on the whole
        set as one batch.
    test_batch_size: validation and testing batch size. Default: about a tenth of the validation set.
    num_workers: data loading worker processes. 0 loads every batch in the main process.
        Defaults to 8 CPUs if available (leaving 1 CPU for the main process)
    compare_every: every this many epochs, save X training and validation comparison
    images (+ .hdf5) where X is compare_examples. Saved in <output_dir>/images. 0 saves none.
    compare_examples: how many training and validation comparison images to save every compare_every epochs. 0 saves none.
    """
    check_hyperparams(hyperparams)
    check_datasets(datasets)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info("Using %s device", device)

    # Weight initialization, dropout and the order training batches are drawn in all come from these generators
    seed = hyperparams["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # Seeds the CPU and every GPU

    network = hyperparams["network"]
    epochs = hyperparams["epochs"]
    predict_every = hyperparams["predict_every"]
    label_scaling = hyperparams["label_scaling"]
    mass_weight_power = hyperparams.get("mass_weight_power", 0)  # 0: unweighted loss
    predict_variance = hyperparams.get("predict_variance", False)  # resblock only
    ema_decay = hyperparams.get("ema_decay", 0.999)  # 0 uses the raw weights
    max_grad_norm = hyperparams["max_grad_norm"]  # 0: no gradient clipping
    optimizer_name = hyperparams.get("optimizer", "adam")
    input_scaling = hyperparams.get("input_scaling", "linear")
    checkpoint_every = hyperparams.get("checkpoint_every", DEFAULT_CHECKPOINT_EVERY)  # 0: only the final network

    # One target name, or a list of them: the network predicts a map (or radial curve) of each
    targets = [datasets["target"]] if isinstance(datasets["target"], str) else datasets["target"]
    n_maps = len(targets)
    training_sources = dataset_sources(datasets["training"], "training", datasets.get("data_dir"))
    validation_sources = dataset_sources(datasets["validation"], "validation", datasets.get("data_dir"))
    testing_sources = dataset_sources(datasets["testing"], "testing", datasets.get("data_dir"))
    augment_training = None if datasets["augment"] == "none" else datasets["augment"]  # TOML has no None
    radial_bins = datasets["radial_bins"] or None  # 0 means train on maps
    radial_projection = datasets["radial_projection"]

    run_name = run_name or "_".join(targets)

    # Output directories
    os.makedirs(network_dir, exist_ok=True)
    if save_diagnostics or compare_every > 0:
        os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "diagnostics"), exist_ok=True)

    image_output_training = os.path.join(output_dir, "images", run_name + "_training")
    image_output_validation = os.path.join(output_dir, "images", run_name + "_validation")
    image_output_final_test = os.path.join(output_dir, "images", run_name + "_test")

    diagnostic_output = os.path.join(output_dir, "diagnostics", run_name)
    model_output_path = os.path.join(network_dir, run_name)

    # Load the data, with the image normalization and label scaling of the training set
    dataset_settings = dict(
        radial_bins=radial_bins,
        radial_projection=radial_projection,
        inclinations=datasets["inclinations"],  # "all" or a list, for every set
        suffix=datasets.get("suffix", ""),  # VOF's outputSuffix in the filenames, for every set
        mass_weight_power=mass_weight_power,
    )
    training_data = CoNNGaFitImageDataset(training_sources, targets, augment=augment_training, **dataset_settings)
    training_mean, training_stdv, labels = training_statistics(training_data)
    input_asinh_scale = None
    if input_scaling == "asinh":
        # Linear below the training set's standard deviation and logarithmic above it; then normalize what that gives
        input_asinh_scale = training_stdv
        training_mean, training_stdv, _ = training_statistics(training_data, input_asinh_scale)
    label_scaler, accuracy_tolerance = calc_label_scaling(labels, label_scaling, targets)
    scale_labels = label_scaler.to_scaled

    transform = image_transform(training_mean, training_stdv, input_asinh_scale)
    training_data.transform = transform
    training_data.target_transform = scale_labels
    validation_data = CoNNGaFitImageDataset(
        validation_sources, targets, transform=transform, target_transform=scale_labels, **dataset_settings
    )
    # Loaded before training, so a mistake in the testing sources is found right away
    test_data = CoNNGaFitImageDataset(
        testing_sources, targets, transform=transform, target_transform=scale_labels, **dataset_settings
    )
    if num_workers is None:
        num_workers = default_num_workers()
    train_dataloader, validation_dataloader, test_dataloader = make_dataloaders(
        training_data, validation_data, test_data, batch_size, test_batch_size, num_workers
    )

    # The network
    input_shape = tuple(
        training_data[0][0].shape
    )  # (nSpec, nY, nX) after ToTensor; the output map has one value per (nY, nX) pixel
    output_shape = (radial_bins,) if radial_bins is not None else None  # A radial curve, or a map on the cube's grid
    model = build_model(network, input_shape, hyperparams, output_shape=output_shape, n_maps=n_maps).to(device)
    logger.info("Network:\n%s", model_summary(model, input_shape))  # Layers, output shapes and parameter counts

    # Loss and optimizer
    n_samples = hyperparams.get("n_samples")  # ddpm only: posterior samples per prediction
    if network in DIFFUSION_NETWORKS:
        loss_label = "Denoising MSE"
    else:
        gaussian_beta = hyperparams.get("gaussian_beta", 0)
        nll_label = f"β-NLL (β = {gaussian_beta})" if gaussian_beta > 0 else "Gaussian NLL"
        loss_label = ("Weighted " if mass_weight_power > 0 else "") + (nll_label if predict_variance else "MSE")

    # What save_batch_outputs needs to name every output and convert it back to physical units
    output_settings = dict(targets=targets, label_scaling=label_scaler, radial_bins=radial_bins)

    learning_rate = hyperparams["learning_rate"]
    weight_decay = hyperparams["weight_decay"]
    if optimizer_name == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    else:
        # AdamW Optimizer
        # Only conv and linear weights (ndim > 1), which set how strongly each layer responds to its input, are
        # decayed. Biases and the GroupNorm/BatchNorm scales and shifts (ndim <= 1) set offsets and activation scales
        # rather than model complexity, so decaying them would bias the outputs.
        decay_params = [p for p in model.parameters() if p.ndim > 1]
        no_decay_params = [p for p in model.parameters() if p.ndim <= 1]
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=learning_rate,
        )
    logger.info("Optimizer: %s", optimizer_name)

    # Exponential moving average (EMA) of the weights. With a constant learning rate the raw weights jitter around a
    # minimum. Training (loss, gradients) still updates the raw weights, but validation, testing, the ddpm's posterior samples
    # and the saved model all use the EMA.
    # ema_decay = 0 copies the raw weights, which reproduces training without an EMA.
    # use_buffers=True also averages buffers with the same EMA: the resblock network's BatchNorm running mean and
    # variance then follow the averaged weights, rather than being the raw model's statistics (use_buffers=False).
    ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(ema_decay), use_buffers=True)
    eval_model = ema_model.module  # The weights every evaluation uses and that are saved
    # The EMA copy is never trained, so it stays in eval mode: dropout is off whenever it is evaluated
    eval_model.eval()

    # Fixed validation noise (ddpm): one (t, noise) draw per validation batch, made once here, so every epoch's
    # validation loss scores the same noisy maps and its changes reflect the model rather than the draw. The
    # validation dataloader is not shuffled, so batch i holds the same cubes every epoch.
    validation_draws = None
    if network in DIFFUSION_NETWORKS:
        # One timestep per validation cube, stratified over the whole set (see GaussianDiffusion.sample_timesteps), so
        # the fixed draws cover the noise levels evenly; batch i takes the next len(batch) of them, in dataset order.
        validation_t = model.sample_timesteps(len(validation_data), device=device)
        validation_draws = []
        start = 0
        for _, y, _, _ in validation_dataloader:
            n = y.shape[0]
            validation_draws.append((validation_t[start : start + n], torch.randn(y.shape, device=device)))
            start += n

    # The training and validation images snapshotted every snapshot_every epochs
    training_running_comparisons = comparison_samples(training_data, compare_examples)
    validation_running_comparisons = comparison_samples(validation_data, compare_examples)

    # Each epoch's losses and accuracies
    training_losses = np.zeros((epochs))
    validation_losses = np.zeros((epochs))
    training_mses = np.zeros((epochs))
    validation_mses = np.zeros((epochs))
    training_nlls = np.zeros((epochs))  # Plain Gaussian NLL, with beta-NLL; NaN otherwise
    validation_nlls = np.zeros((epochs))
    validation_accuracies = np.zeros((epochs))
    specific_accuracies = np.zeros((len(validation_data), epochs))  # Each validation sample's accuracy, every epoch

    # save_current_checkpoint is called to save network checkpoints during training and the final network.
    save_current_checkpoint = partial(
        save_checkpoint,
        model=eval_model,  # The EMA weights, with the same keys as model
        image_stats=(training_mean, training_stdv),
        label_scaling=label_scaler,
        hyperparams=hyperparams,
        hyperparams_text=to_toml(hyperparams),  # The full parameters, saved with the model
        datasets_text=to_toml(datasets),
        run_name=run_name,
        input_shape=input_shape,
        targets=targets,
        radial_bins=radial_bins,
        radial_projection=radial_projection,
        input_asinh_scale=input_asinh_scale,
    )

    # Train
    for t in range(epochs):
        logger.info("Epoch %d/%d", t + 1, epochs)
        final = t == epochs - 1
        make_comp_plot = compare_every > 0 and (t + 1) % compare_every == 0
        # The ddpm doesn't predict every epoch: sampling is slow. Snapshots need the epoch's predictions
        predict = final or make_comp_plot or (t + 1) % predict_every == 0
        # Nor does it predict the training set: every cube costs n_samples * n_timesteps denoiser passes, so its
        # training MSE is NaN and it saves no training snapshots. The validation and test sets are predicted as usual
        predict_training = predict and network not in DIFFUSION_NETWORKS
        save_training = save_validation = None
        validation_outputs = []  # The final epoch's validation predictions and labels, for the correlation plots
        if final and save_diagnostics:  # Save every sample's prediction/label snapshot of the final epoch
            save_training = partial(
                save_batch_outputs,
                dataset=training_data,
                image_output=image_output_training,
                epoch=t,
                comp_images=False,
                **output_settings,
            )
            save_validation = partial(
                save_batch_outputs,
                dataset=validation_data,
                image_output=image_output_validation,
                epoch=t,
                saved=validation_outputs,
                **output_settings,
            )
        elif make_comp_plot:  # Save only the snapshot images (the final epoch's full save above already includes them)
            save_training = partial(
                save_batch_outputs,
                dataset=training_data,
                image_output=image_output_training,
                epoch=t,
                dataset_indices=training_running_comparisons,
                **output_settings,
            )
            save_validation = partial(
                save_batch_outputs,
                dataset=validation_data,
                image_output=image_output_validation,
                epoch=t,
                dataset_indices=validation_running_comparisons,
                **output_settings,
            )
        training_losses[t], training_mses[t], training_nlls[t] = train_loop(
            model,
            train_dataloader,
            optimizer,
            device,
            predict_training,
            ema_model,
            max_grad_norm,
            n_samples,
            save_training if predict_training else None,
        )
        (
            validation_losses[t],
            validation_mses[t],
            validation_accuracies[t],
            specific_accuracies[:, t],
            validation_nlls[t],
        ) = evaluate(
            eval_model,
            validation_dataloader,
            device,
            predict,
            accuracy_tolerance,
            "Validation",
            n_samples,
            save_validation,
            validation_draws,
            label_scaler.to_physical,
        )
        if validation_outputs and radial_bins is None:  # Correlation plots compare maps
            plotting.save_correlation_plots(
                validation_outputs, targets, diagnostic_output + "_ValidationCorrelationPlot", t
            )
        if checkpoint_every and (t + 1) % checkpoint_every == 0 and not final:  # The final network is saved below
            checkpoint_path = f"{model_output_path}_Epoch{t + 1}"
            save_current_checkpoint(checkpoint_path, epochs_trained=t + 1)
            logger.info("Checkpoint after epoch %d: %s", t + 1, checkpoint_path)

    save_current_checkpoint(model_output_path, epochs_trained=epochs)

    testing_names = test_data.names

    save_test = None
    test_outputs = []  # The test predictions and labels, for the correlation plots
    if save_diagnostics:
        save_test = partial(
            save_batch_outputs,
            dataset=test_data,
            image_output=image_output_final_test,
            epoch=epochs - 1,
            saved=test_outputs,
            **output_settings,
        )
    final_test_loss, final_test_mse, final_test_accuracy, final_test_specific_accuracy, final_test_nll = evaluate(
        eval_model,
        test_dataloader,
        device,
        True,
        accuracy_tolerance,
        "Test",
        n_samples,
        save_test,
        to_physical=label_scaler.to_physical,
    )
    if test_outputs and radial_bins is None:  # Correlation plots compare maps
        plotting.save_correlation_plots(test_outputs, targets, diagnostic_output + "_TestCorrelationPlot", epochs - 1)
    logger.info("Testing set loss = %g", final_test_loss)
    logger.info("Testing set MSE = %g", final_test_mse)
    if np.isfinite(final_test_nll):
        logger.info("Testing set Gaussian NLL = %g", final_test_nll)
    logger.info("Testing set accuracy = %g", final_test_accuracy)
    logger.info("Testing set specific accuracies:")
    for name, accuracy in zip(testing_names, final_test_specific_accuracy):
        logger.info("  %s: %.1f%%", name, accuracy)

    result = TrainingResult(
        model_path=model_output_path,
        training_losses=training_losses,
        validation_losses=validation_losses,
        training_mses=training_mses,
        validation_mses=validation_mses,
        validation_accuracies=validation_accuracies,
        specific_accuracies=specific_accuracies,
        final_test_loss=final_test_loss,
        final_test_mse=final_test_mse,
        final_test_accuracy=final_test_accuracy,
        final_test_specific_accuracy=final_test_specific_accuracy,
        training_nlls=training_nlls,
        validation_nlls=validation_nlls,
        final_test_nll=final_test_nll,
    )
    if save_diagnostics:
        accuracy_label = f"within {ACCURACY_TOLERANCE:g} label std. dev."
        plotting.plot_history(diagnostic_output, result, validation_data.names, loss_label, accuracy_label)
    save_history(diagnostic_output, result, training_data.names, validation_data.names, testing_names)
    return result
