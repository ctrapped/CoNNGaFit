"""networks: each network's hyperparameter keys, the config files that set them, and the model build_model makes."""

import tomllib

import pytest
from conftest import CONFIG_DIR

from conngafit.models.blocks import Upsample
from conngafit.models.spectral_unet2d import SpectralResNet2d
from conngafit.models.unet3d_ddpm import GaussianDiffusion
from conngafit.models.unet3d_resblock import NeuralNetwork
from conngafit.networks import (
    DIFFUSION_NETWORKS,
    HYPERPARAM_KEYS,
    OPTIONAL_HYPERPARAM_KEYS,
    build_model,
    model_summary,
)
from conngafit.train_model import check_hyperparams

CONFIG_FILES = sorted(CONFIG_DIR.glob("hyperparams_*.toml"))
# Big enough for the default four encoder stages, which the config files don't override
BUILD_SHAPE = (32, 32, 32)  # (nSpec, nY, nX)
# Overrides that make each config file's network small enough to build in a moment
SMALL_HYPERPARAMS = dict(n_filt0=2, k0=3, k1=3, n_fc=8, n_timesteps=10)
NETWORK_CLASSES = {
    "resblock": NeuralNetwork,
    "ddpm": GaussianDiffusion,
    "resblock_2d": SpectralResNet2d,
    "ddpm_2d": GaussianDiffusion,
}


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_config_files_have_their_networks_keys(path):
    with open(path, "rb") as f:
        hyperparams = tomllib.load(f)
    network = hyperparams["network"]
    assert HYPERPARAM_KEYS[network] <= hyperparams.keys()  # every key the network needs
    assert hyperparams.keys() - HYPERPARAM_KEYS[network] <= OPTIONAL_HYPERPARAM_KEYS[network]  # and no others


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_build_model_matches_network(path):
    with open(path, "rb") as f:
        hyperparams = {**tomllib.load(f), **SMALL_HYPERPARAMS}
    model = build_model(hyperparams["network"], BUILD_SHAPE, hyperparams)
    assert isinstance(model, NETWORK_CLASSES[hyperparams["network"]])
    if isinstance(model, GaussianDiffusion):
        assert model.denoiser.input_shape == BUILD_SHAPE  # built for the cube


@pytest.mark.parametrize("upsample_mode", ["conv_transpose", "interpolation"])
@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_build_model_sets_upsample_mode(path, upsample_mode):
    with open(path, "rb") as f:
        hyperparams = {**tomllib.load(f), **SMALL_HYPERPARAMS, "upsample_mode": upsample_mode}
    model = build_model(hyperparams["network"], BUILD_SHAPE, hyperparams)
    # every decoder stage (and conv_halfres's extra stage) upsamples the same way
    assert {m.mode for m in model.modules() if isinstance(m, Upsample)} == {upsample_mode}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("upsample_mode", "nearest"),
        ("input_scaling", "log"),
        ("label_scaling", "log"),
        ("checkpoint_every", -1),
        ("checkpoint_every", 2.5),
    ],
)
@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_check_hyperparams_rejects_unknown_options(path, key, value):
    with open(path, "rb") as f:
        hyperparams = tomllib.load(f)
    check_hyperparams(hyperparams)  # the config file itself is valid
    with pytest.raises(ValueError, match=key):
        check_hyperparams({**hyperparams, key: value})


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_every_network_accepts_asinh_label_scaling(path):
    with open(path, "rb") as f:
        check_hyperparams({**tomllib.load(f), "label_scaling": "asinh"})


@pytest.mark.parametrize(("label_scaling", "summary"), [("symmetric", "mean"), ("asinh", "median")])
@pytest.mark.parametrize("network", ["ddpm", "ddpm_2d"])
def test_ddpm_summarizes_asinh_samples_by_their_median(network, label_scaling, summary):
    with open(CONFIG_DIR / f"hyperparams_{network}.toml", "rb") as f:
        hyperparams = {**tomllib.load(f), **SMALL_HYPERPARAMS, "label_scaling": label_scaling}
    assert build_model(network, BUILD_SHAPE, hyperparams).summary == summary


def test_ddpm_rejects_radial_curves():
    with open(CONFIG_DIR / "hyperparams_ddpm.toml", "rb") as f:
        hyperparams = {**tomllib.load(f), **SMALL_HYPERPARAMS}
    with pytest.raises(ValueError, match="predicts maps"):
        build_model("ddpm", BUILD_SHAPE, hyperparams, output_shape=(10,))


def test_mass_weight_power_is_resblock_only():
    assert "mass_weight_power" in OPTIONAL_HYPERPARAM_KEYS["resblock"]  # the resblock network may weight its loss
    # but the ddpm network's denoising loss is unweighted, so its files can't set it
    assert "mass_weight_power" not in HYPERPARAM_KEYS["ddpm"] | OPTIONAL_HYPERPARAM_KEYS["ddpm"]


RESBLOCK_CONFIG_FILES = [path for path in CONFIG_FILES if path.name.startswith("hyperparams_resblock")]


@pytest.mark.parametrize("path", RESBLOCK_CONFIG_FILES, ids=lambda path: path.name)
def test_build_model_sets_gaussian_beta(path):
    with open(path, "rb") as f:
        hyperparams = {**tomllib.load(f), "predict_variance": True, "label_scaling": "symmetric", "gaussian_beta": 0.5}
    check_hyperparams(hyperparams)  # a valid setting
    hyperparams.update(SMALL_HYPERPARAMS)
    assert build_model(hyperparams["network"], BUILD_SHAPE, hyperparams).gaussian_beta == 0.5  # read by compute_loss


@pytest.mark.parametrize("gaussian_beta", [-0.5, 1.5, True, "0.5"])
@pytest.mark.parametrize("path", RESBLOCK_CONFIG_FILES, ids=lambda path: path.name)
def test_check_hyperparams_rejects_gaussian_beta_outside_0_1(path, gaussian_beta):
    with open(path, "rb") as f:
        hyperparams = {**tomllib.load(f), "predict_variance": True, "label_scaling": "symmetric"}
    with pytest.raises(ValueError, match="gaussian_beta"):
        check_hyperparams({**hyperparams, "gaussian_beta": gaussian_beta})


@pytest.mark.parametrize("path", RESBLOCK_CONFIG_FILES, ids=lambda path: path.name)
def test_gaussian_beta_needs_predict_variance(path):
    with open(path, "rb") as f:
        hyperparams = {**tomllib.load(f), "predict_variance": False, "gaussian_beta": 0.5}
    with pytest.raises(ValueError, match="predict_variance"):
        check_hyperparams(hyperparams)


def test_gaussian_beta_is_resblock_only():
    for network in DIFFUSION_NETWORKS:  # the DDPMs train by denoising, with no NLL to weight
        assert "gaussian_beta" not in HYPERPARAM_KEYS[network] | OPTIONAL_HYPERPARAM_KEYS[network]


@pytest.mark.parametrize("path", CONFIG_FILES, ids=lambda path: path.name)
def test_model_summary_counts_every_parameter(path):
    with open(path, "rb") as f:
        hyperparams = {**tomllib.load(f), **SMALL_HYPERPARAMS}
    model = build_model(hyperparams["network"], BUILD_SHAPE, hyperparams)
    # A DDPM's table is its denoiser's
    summarized = model.denoiser if hyperparams["network"] in DIFFUSION_NETWORKS else model
    assert model_summary(model, BUILD_SHAPE).total_params == sum(p.numel() for p in summarized.parameters())
