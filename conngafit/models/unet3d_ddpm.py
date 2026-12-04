import math

import torch
import torch.nn.functional as F
from torch import nn

from conngafit.models.blocks import MapHead3d, Stem, check_stage_compatibility
from conngafit.models.unet import UNet

# Conditional Denoising Diffusion Probabilistic Model (DDPM) for HI 21cm spectral datacubes.
# Architecture inspired from Xu et al. (2023).
# Learns p(maps | cube): one or more 2-d target maps (e.g. mass and rotational momentum) are diffused with
# Gaussian noise and a 3-d residual U-Net, the shared UNet of unet.py, learns to remove it
# while looking at the datacube. Sampling many maps per cube gives their joint posterior (mean + uncertainty).
#
#   DenoisingUNet3d   - the noise-prediction network eps_theta(cube, y_t, t)
#   GaussianDiffusion - noise schedule, training loss, and DDPM sampling
#
# Like unet3d_resblock.NeuralNetwork, the denoiser is built for one (nSpec, nX, nY) cube size, (nX, nY) target map size
# and number of maps.


#### Noise schedule ####
def make_beta_schedule(name, n_timesteps):
    """Per-step noise variances beta_t.
    'linear' - Ho et al. (2020). 'cosine' - Nichol & Dhariwal (2021); destroys signal more
    gradually, which helps for small, low-resolution maps. Both are clamped to beta <= 0.999 so
    alpha_bar stays positive; the linear schedule's 1000/T scaling otherwise reaches beta >= 1
    for T <= 20."""
    if name == "linear":
        scale = 1000.0 / n_timesteps
        betas = torch.linspace(scale * 1e-4, scale * 2e-2, n_timesteps, dtype=torch.float64)
        return betas.clamp(max=0.999)
    if name == "cosine":
        s = 0.008
        steps = torch.arange(n_timesteps + 1, dtype=torch.float64) / n_timesteps
        alpha_bar = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
        betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
        return betas.clamp(max=0.999)
    raise ValueError(f"unknown schedule {name!r}; use 'linear' or 'cosine'")


#### Timestep embedding ####
class TimestepEmbedding(nn.Module):
    """Fixed sinusoidal encoding of t (as in Transformers) followed by a learned MLP.
    Gives the network a smooth, learnable representation of the noise level.

    encoding_dim // 2 frequencies are spaced geometrically from 1 down to 1/10000; each contributes sin(t*f)
    and cos(t*f), so low frequencies separate distant timesteps and high ones separate neighbours.
    An odd encoding_dim gets one zero-padded entry. embed_dim: width of the learned embedding passed to every
    block."""

    def __init__(self, encoding_dim, embed_dim, activation=nn.SiLU):
        super().__init__()
        self.encoding_dim = encoding_dim
        self.mlp = nn.Sequential(nn.Linear(encoding_dim, embed_dim), activation(), nn.Linear(embed_dim, embed_dim))

    def forward(self, t):
        half = self.encoding_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = t.float()[:, None] * freqs[None]  # (B, dim // 2): every timestep times every frequency
        emb = torch.cat([args.sin(), args.cos()], dim=1)
        if self.encoding_dim % 2:  # pad odd dims
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


#### Noise-prediction network ####
class DenoisingUNet3d(nn.Module):
    """eps_theta(cube, y_t, t): predicts the noise added to n_maps 2-d maps, conditioned on a 3-d cube.

    Layout mirrors unet3d_resblock.NeuralNetwork, minus its fixed-size FC head:
      input  - cube (1 ch) + noisy maps resized to (nX, nY) and tiled along nSpec (n_maps ch)
      stem   - Stem with 1 + n_maps input channels, every axis -> ceil(N/4)
      unet   - UNet: n_stages encoder stages of 2 ResidualBlocks (channels n_filt0 * 2**i, axes halve after
               stage 0), n_stages-1 decoder stages of Upsample -> concat skip -> 2 DeconvBlocks, and
               SelfAttention after every stage in attention_stages
      head   - MapHead3d: spectral attention pool -> resize to map size -> concat y_t at full resolution ->
               2-d res blocks -> eps
    Every block uses GroupNorm (BatchNorm would mix samples at different noise levels) and is
    FiLM-conditioned on the timestep embedding, which is as wide as the widest encoder stage
    (n_filt0 * 2**(n_stages - 1)) so it can set the scale and shift of every channel there. The cube and map sizes
    are fixed at
    construction: input_shape is checked against n_stages (check_stage_compatibility) and forward()
    rejects any other size. No weight depends on them, so a trained denoiser's state_dict loads into
    one built for another size (with the same n_maps).

    Parameters:
        input_shape: (nSpec, nX, nY) of one cube.
        n_filt0: channels of encoder stage 0 (doubles per stage).
        kernel_stem, kernel_coder: 3-tuple kernel sizes for the stem and all encoder/decoder blocks.
        n_stages: encoder depth (>= 2).
        time_encoding_dim: width of the fixed sinusoidal timestep encoding (default 128, as in Ho et al. 2020).
        n_head_blocks: number of full-resolution 2-d blocks in the head (>= 0).
        block_dropout_rate: channel-wise dropout inside every 3-d block.
        stem_activation, block_activation: zero-arg callables returning nn.Modules.
        upsample_mode: 'interpolation' (default; no checkerboard artifacts, which would look like
            structured noise to the model) or 'conv_transpose'.
        max_groups: upper bound on GroupNorm groups (actual = gcd(channels, max_groups)).
        output_shape: (H, W) of each map (default (nX, nY) from input).
        n_maps: number of maps denoised together (default 1).
        block_architecture: architecture of every residual block, 'post_activation' (default) or 'identity_skip'
            (see blocks.ResidualBlock).
        attention_stages: encoder stage indices (0 to n_stages - 1) that get self-attention (default none). Its
            cost grows as the square of the stage's voxel count, so use coarse stages.
    """

    def __init__(
        self,
        input_shape,
        n_filt0,
        kernel_stem,
        kernel_coder,
        n_stages=4,
        time_encoding_dim=128,
        n_head_blocks=2,
        block_dropout_rate=0.0,
        stem_activation=nn.LeakyReLU,
        block_activation=nn.SiLU,
        upsample_mode="interpolation",
        max_groups=8,
        output_shape=None,
        n_maps=1,
        block_architecture="post_activation",
        attention_stages=(),
    ):
        super().__init__()
        if n_stages < 2:
            raise ValueError("n_stages must be >= 2 (need at least one skip connection)")
        input_shape = tuple(int(v) for v in input_shape)
        if len(input_shape) != 3:
            raise ValueError(f"input_shape must be (nSpec, nX, nY); got {input_shape}")
        self.input_shape = input_shape
        if output_shape is None:
            output_shape = input_shape[1:]
        self.output_shape = tuple(int(v) for v in output_shape)
        self.n_maps = n_maps
        check_stage_compatibility(input_shape, n_stages)  # Raises if the cube is too small
        self.n_stages = n_stages
        time_embed_dim = n_filt0 * 2 ** (n_stages - 1)  # As wide as the widest encoder stage
        self.n_filt0, self.time_embed_dim, self.max_groups = n_filt0, time_embed_dim, max_groups
        self.kernel_stem, self.kernel_coder = tuple(kernel_stem), tuple(kernel_coder)

        self.time_embed = TimestepEmbedding(time_encoding_dim, time_embed_dim)
        self.stem = Stem(n_filt0, self.kernel_stem, stem_activation, in_channels=1 + n_maps)

        self.unet = UNet(
            n_filt0,
            n_stages,
            self.kernel_coder,
            n_dims=3,
            dropout_rate=block_dropout_rate,
            activation=block_activation,
            max_groups=max_groups,
            time_embed_dim=time_embed_dim,
            architecture=block_architecture,
            upsample_mode=upsample_mode,
            attention_stages=attention_stages,
        )

        # The stem works at 1/4 resolution, but eps is pixel-scale white noise, so the head re-injects the noisy
        # maps y_t at full resolution: the U-Net supplies what the cube says about each pixel, this skip the
        # pixel-level noise pattern to subtract.
        self.head = MapHead3d(
            n_filt0,
            out_channels=n_maps,
            extra_channels=n_maps,
            n_blocks=n_head_blocks,
            activation=block_activation,
            max_groups=max_groups,
            time_embed_dim=time_embed_dim,
            architecture=block_architecture,
            zero_init_output=True,
        )

    def encode(self, cube):
        """cube: (B, nSpec, nX, nY), with (nSpec, nX, nY) = input_shape. Returns the cube with a channel axis,
        (B, 1, nSpec, nX, nY): the stem sees the noisy maps alongside the cube."""
        if tuple(cube.shape[1:]) != self.input_shape:
            raise ValueError(
                f"cube {tuple(cube.shape[1:])} doesn't match the input_shape {self.input_shape} this model was built for"
            )
        return cube.unsqueeze(1)

    def denoise(self, features, y_t, t):
        """features: encode()'s output; y_t: (B, n_maps, H, W) noisy maps, with (H, W) = output_shape;
        t: (B,) timesteps. Returns predicted noise, shape (B, n_maps, H, W)."""
        maps_shape = (self.n_maps, *self.output_shape)
        if tuple(y_t.shape[1:]) != maps_shape:
            raise ValueError(
                f"maps {tuple(y_t.shape[1:])} don't match the (n_maps, *output_shape) {maps_shape} this model was "
                "built for"
            )
        _, _, n_spec, n_x, n_y = features.shape
        t_emb = self.time_embed(t)

        # Put the noisy maps on the cube grid (a no-op when map_shape == (nX, nY)) and tile them along
        # the spectral axis, so the stem sees the cube and the current maps at every voxel.
        y_vol = F.interpolate(y_t, size=(n_x, n_y), mode="bilinear", align_corners=False)
        y_vol = y_vol.unsqueeze(2).expand(-1, -1, n_spec, -1, -1)
        h = self.stem(torch.cat([features, y_vol], dim=1))

        h, _ = self.unet(h, t_emb)
        return self.head(h, y_t.shape[-2:], extra=y_t, t_emb=t_emb)

    def forward(self, cube, y_t, t):
        """cube: (B, nSpec, nX, nY); y_t: (B, n_maps, H, W) noisy maps; t: (B,) timesteps.
        Returns predicted noise, shape (B, n_maps, H, W)."""
        return self.denoise(self.encode(cube), y_t, t)


#### Diffusion process ####
# The quantiles of a Gaussian at -1 and +1 sigma: half the width between them is the 1-sigma of a Gaussian
ONE_SIGMA_QUANTILES = (0.15865525393145707, 0.8413447460685429)
SAMPLE_SUMMARIES = ("mean", "median")


def sample_quantiles(samples, quantiles):
    """The quantiles of samples along their first axis, interpolating linearly between order statistics as
    torch.quantile and numpy.quantile do, but by sorting, which has no limit on the size of samples."""
    ordered = samples.sort(dim=0).values
    positions = [q * (len(ordered) - 1) for q in quantiles]
    lower = [math.floor(p) for p in positions]
    upper = [min(i + 1, len(ordered) - 1) for i in lower]
    return [ordered[i] + (p - i) * (ordered[j] - ordered[i]) for p, i, j in zip(positions, lower, upper)]


def summarize_samples(samples, summary="mean"):
    """The center and 1-sigma spread of posterior samples along their first axis.
    "mean"   - their mean and (unbiased) standard deviation.
    "median" - their median and half the width between their 15.9th and 84.1st percentiles, which are a Gaussian's
               ±1 sigma. A few stray samples don't move either, and both keep their meaning through a monotone
               conversion of the samples, such as an asinh label scaling: each is a sample (or lies between the two
               nearest samples), and converting the samples keeps their order."""
    if summary == "mean":
        std, mean = torch.std_mean(samples, dim=0)  # std uses the unbiased (n_samples - 1) estimator
        return mean, std
    if summary == "median":
        low, median, high = sample_quantiles(samples, (ONE_SIGMA_QUANTILES[0], 0.5, ONE_SIGMA_QUANTILES[1]))
        return median, (high - low) / 2
    raise ValueError(f"unknown summary {summary!r}; use one of {SAMPLE_SUMMARIES}")


class GaussianDiffusion(nn.Module):
    """Forward noising, training objective, and reverse sampling for a conditional DDPM.

    Training: pick t ~ U{0..T-1}, form y_t = sqrt(abar_t) y_0 + sqrt(1 - abar_t) eps, and
    regress eps with MSE (Ho et al. 2020 'simple' loss).
    Sampling: start from pure noise and step back through all T steps with the learned eps (DDPM
    sampling, Ho et al. 2020).

    Parameters:
        denoiser: an eps-prediction network with input_shape, output_shape and n_maps, e.g. DenoisingUNet3d. Its
            n_maps maps are sampled together at its output_shape (H, W).
        n_timesteps: number of diffusion steps T.
        schedule: 'cosine' or 'linear' (see make_beta_schedule).
        clip_range: bounds for the predicted clean map during sampling (labels normalized with
            'symmetric' lie in [-1, 1]); None disables clipping.
        summary: how predict_with_uncertainty summarizes the samples, "mean" or "median" (see summarize_samples).
            "median" is for labels scaled nonlinearly, where a mean is dominated by the few samples in the tails.

    alpha_bar is a buffer saved in state_dict, so a checkpoint only loads into a model built with the
    same schedule and n_timesteps (a different n_timesteps raises a size mismatch on load).
    """

    def __init__(
        self,
        denoiser,
        n_timesteps=1000,
        schedule="cosine",
        clip_range=(-1.0, 1.0),
        summary="mean",
    ):
        super().__init__()
        if summary not in SAMPLE_SUMMARIES:
            raise ValueError(f"unknown summary {summary!r}; use one of {SAMPLE_SUMMARIES}")
        self.denoiser = denoiser
        self.summary = summary
        self.n_timesteps = n_timesteps
        self.schedule = schedule
        self.output_shape = tuple(denoiser.output_shape)
        self.n_maps = denoiser.n_maps
        self.clip_range = clip_range
        alpha_bar = torch.cumprod(1 - make_beta_schedule(schedule, n_timesteps), dim=0)
        # buffers move with .to(device) and are saved in state_dict
        self.register_buffer("alpha_bar", alpha_bar.float())
        # alpha_bar_{t-1} for every t, with alpha_bar_{-1} = 1 (no noise before the first step). Derived from
        # alpha_bar, so it is not saved (persistent=False) and checkpoints only hold alpha_bar.
        self.register_buffer("alpha_bar_prev", F.pad(self.alpha_bar[:-1], (1, 0), value=1.0), persistent=False)

    def _gather(self, t, like):
        """abar_t reshaped to broadcast against (B, n_maps, H, W) maps."""
        return self.alpha_bar[t].view(-1, *([1] * (like.dim() - 1)))

    def sample_timesteps(self, n, device=None):
        """n training timesteps, stratified over 0..T-1 (the low-discrepancy sampler of Kingma et al. 2021).

        [0, 1) is split into n equal strata and every sample gets one stratum, so a batch always covers the noise
        levels evenly instead of clumping by chance. A single random offset shifts all strata together and the
        strata are handed out in random order, so each sample's t is still uniform over 0..T-1: the loss has the
        same expectation as with independent draws, but less variance over t.
        """
        strata = (torch.arange(n, device=device) + torch.rand((), device=device)) / n
        t = (strata * self.n_timesteps).long()[torch.randperm(n, device=device)]
        # Float rounding can land the top stratum exactly on 1.0, which would give t = T
        return t.clamp(max=self.n_timesteps - 1)

    def q_sample(self, y0, t, noise):
        """Forward process: jump straight from y_0 to y_t in closed form,
        y_t = sqrt(abar_t) y_0 + sqrt(1 - abar_t) eps (Ho et al. 2020, Eq. 4)."""
        ab = self._gather(t, y0)
        return ab.sqrt() * y0 + (1 - ab).sqrt() * noise

    def forward(self, cube, y0, t=None, noise=None):
        """Noise y0 to timesteps t and predict that noise: returns (predicted noise, true noise), each shaped like y0.
        Passing fixed t and noise makes the outputs repeatable

        t: (B,) integer timesteps; None draws them uniformly from 0..T-1, stratified across the batch
            (see sample_timesteps).
        noise: the eps added to y0, shaped like y0; None draws it from N(0, I).
        """
        y0 = y0.float()
        if t is None:
            t = self.sample_timesteps(y0.shape[0], device=y0.device)
        if noise is None:
            noise = torch.randn_like(y0)
        else:
            noise = noise.float()
        return self.denoiser(cube.float(), self.q_sample(y0, t, noise), t), noise

    # TODO: add DDIM sampling (Song et al. 2021): its update depends only on alpha_bar, so it can skip timesteps
    # for faster sampling, and its eta sets the noise added at each step (eta = 1 with all T steps is DDPM; eta = 0 is
    # deterministic given the starting noise). Expose its number of steps and eta as hyperparameters, and check the
    # calibration of the posterior standard deviation for each setting.
    @torch.no_grad()
    def sample(self, cube, n_samples=1, max_batch=None):
        """Draw joint posterior samples of the maps for each cube.

        cube: (B, nSpec, nX, nY).
        max_batch: cap on cubes per denoiser call to bound memory.
        Returns (n_samples, B, n_maps, H, W), with (H, W) = output_shape.
        """
        n_batch = cube.shape[0]
        shape = (self.n_maps, *self.output_shape)
        chunk = max_batch or n_batch * n_samples
        # Each cube's features don't depend on the timestep or the noisy maps, so they are computed once
        features = torch.cat([self.denoiser.encode(c) for c in cube.float().split(chunk)])
        features = torch.cat([features] * n_samples)  # one copy per sample
        out = torch.cat([self._reverse(f, shape) for f in features.split(chunk)])
        return out.view(n_samples, n_batch, *shape)

    def _reverse(self, features, shape):
        """Reverse diffusion from y_T ~ N(0, I) to y_0 for one batch of the denoiser's cube features, one step per
        timestep: each step draws y_{t-1} from the Gaussian posterior q(y_{t-1} | y_t, y_0) around the denoiser's
        estimate of y_0."""
        n_batch = features.shape[0]
        y = torch.randn(n_batch, *shape, device=features.device)
        for t in reversed(range(self.n_timesteps)):
            ab = self.alpha_bar[t]
            ab_prev = self.alpha_bar_prev[t]
            alpha = ab / ab_prev  # alpha_t = 1 - beta_t

            eps = self.denoiser.denoise(features, y, torch.full((n_batch,), t, device=features.device))
            # Invert the forward process y_t = sqrt(abar_t) y_0 + sqrt(1 - abar_t) eps (Ho et al. 2020, Eq. 4)
            # for the current guess of the clean map.
            y0 = (y - (1 - ab).sqrt() * eps) / ab.sqrt()
            if self.clip_range is not None:
                y0 = y0.clamp(*self.clip_range)

            # Gaussian posterior q(y_{t-1} | y_t, y_0) (Ho et al. 2020, Eqs. 6-7): its mean weights y_0 and y_t,
            # and its variance beta~_t = (1 - abar_{t-1}) / (1 - abar_t) * beta_t is 0 at t = 0, so the last
            # step adds no noise.
            mean = ab_prev.sqrt() * (1 - alpha) / (1 - ab) * y0 + alpha.sqrt() * (1 - ab_prev) / (1 - ab) * y
            variance = (1 - ab_prev) / (1 - ab) * (1 - alpha)
            y = mean + variance.sqrt() * torch.randn_like(y)
        return y

    def predict_with_uncertainty(self, cube, n_samples=30, **sample_kw):
        """The center and 1-sigma spread per pixel of each map's posterior from n_samples draws: their mean and
        standard deviation, or their median and half 15.9th-84.1st percentile width with summary = "median". sample_kw
        goes to sample()."""
        return summarize_samples(self.sample(cube, n_samples=n_samples, **sample_kw), self.summary)
