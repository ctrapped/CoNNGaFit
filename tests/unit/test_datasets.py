"""datasets: the transform from a datacube as read to the network's input."""

import numpy as np
import torch

from conngafit.datasets import AsinhCompress, image_transform

SCALE = 4.0


def test_asinh_compress_is_linear_below_its_scale_and_logarithmic_above():
    compress = AsinhCompress(SCALE)
    np.testing.assert_allclose(compress(np.array([1e-3 * SCALE])), [1e-3], rtol=1e-6)  # x / scale for small x
    # about log(2x / scale) for large x, so 1000 times brighter adds only log(1000)
    big = compress(np.array([1e6 * SCALE, 1e9 * SCALE]))
    np.testing.assert_allclose(np.diff(big), np.log(1000), rtol=1e-6)
    np.testing.assert_allclose(compress(np.array([-SCALE, SCALE])), [-np.arcsinh(1), np.arcsinh(1)])  # odd in x


def test_asinh_compress_gives_the_same_for_arrays_and_tensors():
    x = np.linspace(-100, 1000, 11)
    np.testing.assert_allclose(AsinhCompress(SCALE)(torch.from_numpy(x)).numpy(), AsinhCompress(SCALE)(x))


def test_image_transform_compresses_then_normalizes():
    cube = np.random.default_rng(0).exponential(100.0, size=(4, 5, 6))  # (nY, nX, nSpec), as read
    mean, stdv = 1.5, 0.5
    expected = (np.arcsinh(cube / SCALE) - mean) / stdv
    out = image_transform(mean, stdv, SCALE)(cube)
    np.testing.assert_allclose(out.numpy(), expected.transpose(2, 0, 1))  # spectral axis first, as ToTensor puts it
    # without an asinh scale (input_scaling = "linear"), only normalized
    np.testing.assert_allclose(image_transform(mean, stdv)(cube).numpy(), ((cube - mean) / stdv).transpose(2, 0, 1))
