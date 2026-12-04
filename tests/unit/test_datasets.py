"""datasets: the transform from a datacube as read to the network's input, and between physical and scaled labels."""

import numpy as np
import pytest
import torch

from conngafit.datasets import AsinhCompress, LabelScaling, image_transform
from conngafit.train_model import ACCURACY_TOLERANCE, ASINH_SCALE_PERCENTILE, calc_label_scaling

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


def heavy_tailed_labels(n_images=4, shape=(8, 8)):
    """Signed maps of one target, (1, *shape) each, whose bulk is about 100 times fainter than its extremes."""
    rng = np.random.default_rng(1)
    labels = [rng.normal(0, 10, size=(1, *shape)) for _ in range(n_images)]
    labels[0][0, 0, 0], labels[1][0, 0, 0] = 2000.0, -1000.0  # a fast outflow and inflow
    return labels


@pytest.mark.parametrize("label_scaling", ["none", "symmetric", "one-sided", "asinh"])
def test_label_scaling_round_trips(label_scaling):
    labels = heavy_tailed_labels()
    scaling, tolerance = calc_label_scaling(labels, label_scaling, ["radial_velocity"])
    for label in labels:
        np.testing.assert_allclose(scaling.to_physical(scaling.to_scaled(label)), label, atol=1e-9)
    # a tolerance in physical units, whatever the scaling
    np.testing.assert_allclose(tolerance, ACCURACY_TOLERANCE * np.std(labels), rtol=1e-12)


def test_asinh_label_scaling_spreads_the_bulk_over_its_range():
    labels = heavy_tailed_labels()
    asinh, _ = calc_label_scaling(labels, "asinh", ["radial_velocity"])
    symmetric, _ = calc_label_scaling(labels, "symmetric", ["radial_velocity"])
    scaled = np.concatenate([asinh.to_scaled(label).ravel() for label in labels])
    assert np.abs(scaled).max() == pytest.approx(1)  # to [-1, 1], as the DDPM and Gaussian NLL need
    assert asinh.to_scaled(np.zeros((1, 8, 8))).max() == 0  # 0 stays 0 and the sign is kept
    bulk = np.median(np.abs(scaled))
    assert bulk > 5 * np.median(np.abs(np.concatenate([symmetric.to_scaled(lbl).ravel() for lbl in labels])))


def test_linear_sigma_to_physical_is_sigma_times_scale():
    scaling = LabelScaling(np.array([[[3.0]]]), np.array([[[5.0]]]))
    np.testing.assert_allclose(scaling.sigma_to_physical(np.full((1, 2, 2), 0.4), np.full((1, 2, 2), 0.1)), 0.5)


def test_asinh_sigma_to_physical_keeps_the_interval_width():
    scaling = LabelScaling(np.zeros((1, 1)), np.full((1, 1), 2.0), asinh_scale=np.full((1, 1), 10.0))
    scaled, sigma = np.array([[0.0, 0.5, -0.5]]), np.full((1, 3), 0.1)
    width = scaling.to_physical(scaled + sigma) - scaling.to_physical(scaled - sigma)
    np.testing.assert_allclose(2 * scaling.sigma_to_physical(scaled, sigma), width)
    # the same scaled spread is wider in physical units farther from 0, and the same either side of it
    physical_sigma = scaling.sigma_to_physical(scaled, sigma)[0]
    assert physical_sigma[1] > physical_sigma[0] and physical_sigma[1] == pytest.approx(physical_sigma[2])


def test_asinh_scale_is_a_high_percentile_of_the_nonzero_labels():
    labels = [np.array([[[0.0, 0.0, 0.0, -2.0], [0.0, 4.0, -8.0, 0.0]]])]  # mostly empty pixels
    scaling, _ = calc_label_scaling(labels, "asinh", ["radial_velocity"])
    # the 90th percentile of |label| over the nonzero labels, 2, 4 and 8: the zeros don't pull it down
    assert scaling.asinh_scale.ravel() == pytest.approx([np.percentile([2.0, 4.0, 8.0], ASINH_SCALE_PERCENTILE)])
    with pytest.raises(ValueError, match="all 0"):
        calc_label_scaling([np.zeros((1, 2, 4))], "asinh", ["radial_velocity"])
