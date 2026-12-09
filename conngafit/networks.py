"""The networks train_model.train trains and use_model.py runs, named by the hyperparameters' network key:
"resblock"    - the residual U-Net in unet3d_resblock.py, predicting maps or radial curves
"ddpm"        - the conditional diffusion model in unet3d_ddpm.py, predicting maps
"resblock_2d" - the spectral encoder + 2-d residual U-Net in spectral_unet2d.py, predicting maps
"ddpm_2d"     - the diffusion model with spectral_unet2d.py's spectral encoder + 2-d U-Net denoiser, predicting maps
"""

import torch
import torchinfo

from conngafit.models.spectral_unet2d import SpectralDenoisingUNet2d, SpectralResNet2d
from conngafit.models.unet3d_ddpm import DenoisingUNet3d, GaussianDiffusion
from conngafit.models.unet3d_resblock import NeuralNetwork

# Keys every hyperparameter file must have, and may have, for each network (see configs/hyperparams_<network>*.toml)
SHARED_KEYS = {
    "network",
    "learning_rate",
    "weight_decay",
    "epochs",
    "n_filt0",
    "k0",
    "k1",
    "block_dropout_rate",
    "label_scaling",
    "predict_every",
    "seed",
    "ema_decay",
    "max_grad_norm",
}
# Optional keys every network's hyperparameter file may have
SHARED_OPTIONAL_KEYS = {"upsample_mode", "input_scaling", "checkpoint_every"}
HYPERPARAM_KEYS = {
    "resblock": SHARED_KEYS | {"dropout_rate", "output_head", "predict_variance"},
    "ddpm": SHARED_KEYS | {"n_timesteps", "schedule", "n_samples"},
    "resblock_2d": SHARED_KEYS | {"dropout_rate", "predict_variance"},
    "ddpm_2d": SHARED_KEYS | {"n_timesteps", "schedule", "n_samples"},
}
OPTIONAL_HYPERPARAM_KEYS = {
    "resblock": {
        "n_fc",
        "mass_weight_power",
        "gaussian_beta",
        "optimizer",
        "block_architecture",
        "attention_stages",
        "n_stages",
        "n_head_blocks",
    }
    | SHARED_OPTIONAL_KEYS,
    "ddpm": {"optimizer", "time_encoding_dim", "block_architecture", "attention_stages", "n_stages", "n_head_blocks"}
    | SHARED_OPTIONAL_KEYS,
    "resblock_2d": {
        "mass_weight_power",
        "gaussian_beta",
        "optimizer",
        "block_architecture",
        "attention_stages",
        "n_spectral_layers",
        "n_stages",
        "n_head_blocks",
    }
    | SHARED_OPTIONAL_KEYS,
    "ddpm_2d": {
        "optimizer",
        "time_encoding_dim",
        "block_architecture",
        "attention_stages",
        "n_spectral_layers",
        "n_stages",
        "n_head_blocks",
    }
    | SHARED_OPTIONAL_KEYS,
}
# Optional keys passed straight to each network's constructor; any left out take its defaults
NETWORK_KEYS = {
    "resblock": ("n_fc", "block_architecture", "attention_stages", "n_stages", "n_head_blocks", "upsample_mode"),
    "ddpm": (
        "time_encoding_dim",
        "block_architecture",
        "attention_stages",
        "n_stages",
        "n_head_blocks",
        "upsample_mode",
    ),
    "resblock_2d": (
        "block_architecture",
        "attention_stages",
        "n_spectral_layers",
        "n_stages",
        "n_head_blocks",
        "upsample_mode",
    ),
    "ddpm_2d": (
        "time_encoding_dim",
        "block_architecture",
        "attention_stages",
        "n_spectral_layers",
        "n_stages",
        "n_head_blocks",
        "upsample_mode",
    ),
}
# The networks trained by denoising and predicted by sampling, rather than regressed
DIFFUSION_NETWORKS = {"ddpm", "ddpm_2d"}


def build_model(network, input_shape, hyperparams, output_shape=None, n_maps=1):
    """The network for cubes of input_shape (nSpec, nY, nX), predicting a map on the cube's grid (output_shape None),
    or a radial curve of output_shape (n_bins,) (resblock only), for each of n_maps targets."""
    kernel_stem = (hyperparams["k0"],) * 3
    kernel_coder = (hyperparams["k1"],) * 3
    # The 2-d networks: k0 is the spectral encoder's spectral kernel, k1 every spatial kernel
    kernel_encoder = (hyperparams["k0"], hyperparams["k1"], hyperparams["k1"])
    kernel_size = (hyperparams["k1"],) * 2
    network_kwargs = {key: hyperparams[key] for key in NETWORK_KEYS[network] if key in hyperparams}
    if network == "resblock":
        return NeuralNetwork(
            input_shape,
            hyperparams["n_filt0"],
            kernel_stem,
            kernel_coder,
            head_dropout_rate=hyperparams["dropout_rate"],
            block_dropout_rate=hyperparams["block_dropout_rate"],
            head=hyperparams["output_head"],
            output_shape=output_shape,
            predict_variance=hyperparams["predict_variance"],
            gaussian_beta=hyperparams.get("gaussian_beta", 0.0),
            n_maps=n_maps,
            **network_kwargs,
        )

    if output_shape is not None:
        raise ValueError(
            f"the {network} network predicts maps of size equal to the input pixel shape (nY, nX). "
            "output_shape must be set to None."
        )
    if network == "resblock_2d":
        return SpectralResNet2d(
            input_shape,
            hyperparams["n_filt0"],
            kernel_encoder,
            kernel_size,
            head_dropout_rate=hyperparams["dropout_rate"],
            block_dropout_rate=hyperparams["block_dropout_rate"],
            predict_variance=hyperparams["predict_variance"],
            gaussian_beta=hyperparams.get("gaussian_beta", 0.0),
            n_maps=n_maps,
            **network_kwargs,
        )

    if network == "ddpm":
        denoiser = DenoisingUNet3d(
            input_shape,
            hyperparams["n_filt0"],
            kernel_stem,
            kernel_coder,
            block_dropout_rate=hyperparams["block_dropout_rate"],
            n_maps=n_maps,
            **network_kwargs,
        )
    else:
        denoiser = SpectralDenoisingUNet2d(
            input_shape,
            hyperparams["n_filt0"],
            kernel_encoder,
            kernel_size,
            block_dropout_rate=hyperparams["block_dropout_rate"],
            n_maps=n_maps,
            **network_kwargs,
        )
    return GaussianDiffusion(
        denoiser,
        n_timesteps=hyperparams["n_timesteps"],
        schedule=hyperparams["schedule"],
        clip_range=None if hyperparams["label_scaling"] == "none" else (-1.0, 1.0),
        # Through asinh's exponential inverse, a mean of the samples is dominated by the few in the tails
        summary="median" if hyperparams["label_scaling"] == "asinh" else "mean",
    )


def model_summary(model, input_shape, depth=3):
    """A table of a network's layers with each one's output shape and parameter count (torchinfo.summary), from one
    forward pass on a blank cube of input_shape (nSpec, nY, nX). For the DDPM, the table is of its denoiser.
    depth sets how many levels of nested layers are listed."""
    device = next(model.parameters()).device
    cube = torch.zeros(1, *input_shape, device=device)
    if isinstance(model, GaussianDiffusion):
        noisy_maps = torch.zeros(1, model.n_maps, *model.output_shape, device=device)
        timestep = torch.zeros(1, dtype=torch.long, device=device)
        return torchinfo.summary(
            model.denoiser, input_data=[cube, noisy_maps, timestep], depth=depth, mode="eval", verbose=0
        )
    return torchinfo.summary(model, input_data=[cube], depth=depth, mode="eval", verbose=0)
