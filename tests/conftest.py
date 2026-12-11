"""Shared fixtures: small, CPU-sized models and input cubes for the network tests, and a script runner, a
single-image training run and their helpers for the end-to-end tests."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import pytest
import torch

from conngafit.models import spectral_unet2d, unet3d_dilated_resnet, unet3d_resblock

INPUT_SHAPE = (16, 16, 16)  # (nSpec, nX, nY)
BATCH_SIZE = 2
SEED = 0
SCRIPT_TIMEOUT_S = 600

REPO = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = REPO / "scripts" / "train_model_unet.py"
CONFIG_DIR = REPO / "configs"

# One committed VOF image (examples/demo_data/, made by examples/make_demo_data.py), used as the training,
# validation and testing set of the pipeline tests
GALAXY = "vflat220"
INCLINATION = 45
SNAPSHOT = 600
IMAGE_NAME = f"{GALAXY}_i{INCLINATION}_pa0_{SNAPSHOT}_image_fullSpectra.hdf5"
IMAGE = REPO / "examples" / "demo_data" / GALAXY / f"i{INCLINATION}" / IMAGE_NAME
TARGET = "rotational_velocity"  # The demo images carry mass and rotational velocity annotations
with h5py.File(IMAGE, "r") as hf:
    IMAGE_SHAPE = hf["spectra"].shape  # (n_y, n_x, n_spec), as VOF writes it

# Constructor arguments shared by every regression network, plus per-network arguments that keep it small
COMMON_KWARGS = dict(input_shape=INPUT_SHAPE, n_filt0=4)
SMALL_KWARGS = {
    unet3d_resblock: dict(kernel_stem=(3, 3, 3), kernel_coder=(3, 3, 3), n_fc=8, n_stages=3),
    unet3d_dilated_resnet: dict(
        kernel_stem=(3, 3, 3), kernel_coder=(3, 3, 3), n_fc=8, n_blocks=1, dilation_rates=(1, 2, 1)
    ),
    spectral_unet2d: dict(kernel_encoder=(3, 3, 3), kernel_size=(3, 3), n_stages=3),
}
NETWORK_CLASSES = {
    unet3d_resblock: unet3d_resblock.NeuralNetwork,
    unet3d_dilated_resnet: unet3d_dilated_resnet.NeuralNetwork,
    spectral_unet2d: spectral_unet2d.SpectralResNet2d,
}


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(SEED)


@pytest.fixture(params=[unet3d_resblock, unet3d_dilated_resnet], ids=lambda module: module.__name__)
def network(request):
    """Each 3-d network module in turn, for the tests of their shared heads and shape checks."""
    return request.param


@pytest.fixture
def make_model():
    """Factory for a small regression network of a module; head (None for a network with one fixed head) and the
    keyword arguments override the defaults. A network whose output conv starts at zero (the 2-d network) gets random
    output weights instead, so its prediction depends on its input as a trained network's does; randomize_output=False
    keeps the zero start."""

    def make(module, head=None, randomize_output=True, **overrides):
        kwargs = {**COMMON_KWARGS, **SMALL_KWARGS[module], **overrides}
        if head is not None:
            kwargs["head"] = head
        model = NETWORK_CLASSES[module](**kwargs)
        if randomize_output and module is spectral_unet2d:
            torch.nn.init.normal_(model.head.out.weight)
            torch.nn.init.normal_(model.head.out.bias)
        return model

    return make


@pytest.fixture
def make_cube():
    """Factory for a random batch of datacubes of shape (BATCH_SIZE, *input_shape)."""

    def make(input_shape=INPUT_SHAPE):
        return torch.randn(BATCH_SIZE, *input_shape)

    return make


@pytest.fixture(scope="session")
def run_script():
    """Run a Python script in a subprocess, as from the command line; fails the test with the end of its output
    if it exits with an error."""

    def run(script, *args, cwd=None):
        result = subprocess.run(
            [sys.executable, str(script), *(str(a) for a in args)],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=SCRIPT_TIMEOUT_S,
        )
        assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
        return result

    return run


def expected_shape(radial_bins=0, n_maps=None):
    """A map has one value per sky pixel of the cube; a curve has one value per ring. With n_maps, the shape of
    n_maps such maps or curves stacked, as predicted for that many targets."""
    n_y, n_x, _ = IMAGE_SHAPE
    shape = (radial_bins,) if radial_bins else (n_y, n_x)
    return shape if n_maps is None else (n_maps, *shape)


def saved_test_outputs(run_dir, name, target=TARGET):
    """The prediction of target and its 1-sigma uncertainty (None if the network gave none) the training script
    saved for IMAGE at the end of training."""
    saved = next((run_dir / "diag" / "images").glob(f"{name}_test_{IMAGE.stem}_{target}_Epoch*.hdf5"))
    with h5py.File(saved, "r") as hf:
        return hf["prediction"][()], (hf["uncertainty"][()] if "uncertainty" in hf else None)


@pytest.fixture(scope="session")
def train_on_image(tmp_path_factory, run_script):
    """Run the training script on IMAGE with a hyperparameters dict, in a new folder, and return the folder. The
    network is written to nets/<name>, the diagnostic outputs to diag/. target is a target name or a list of them."""

    def train(name, hyperparams, radial_bins=0, target=TARGET):
        run_dir = tmp_path_factory.mktemp(name)
        image_dir = run_dir / "vof" / GALAXY / f"i{INCLINATION}"
        image_dir.mkdir(parents=True)
        shutil.copy(IMAGE, image_dir)
        datasets = dict(
            target=target, augment="none", inclinations=[INCLINATION], radial_bins=radial_bins, radial_projection="sky"
        )
        # Flat key = value TOML lines: JSON literals are valid TOML for strings, numbers and lists
        hyperparams_lines = [f"{key} = {json.dumps(value)}" for key, value in hyperparams.items()]
        datasets_lines = [f"{key} = {json.dumps(value)}" for key, value in datasets.items()]
        for split in ("training", "validation", "testing"):
            datasets_lines += [f"[{split}]", f'"vof/{GALAXY}" = {SNAPSHOT}']
        (run_dir / "hyperparams.toml").write_text("\n".join(hyperparams_lines) + "\n")
        (run_dir / "datasets.toml").write_text("\n".join(datasets_lines) + "\n")

        run_script(
            TRAIN_SCRIPT,
            "--hyperparams", "hyperparams.toml",
            "--datasets", "datasets.toml",
            "--run-name", name,
            "--network-dir", "nets",
            "--output-dir", "diag",
            cwd=run_dir,
        )  # fmt: skip
        return run_dir

    return train
