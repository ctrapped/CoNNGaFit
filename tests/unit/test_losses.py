"""train_model's training losses: the weighted Gaussian NLL and beta-NLL."""

import torch

from conngafit.train_model import weighted_beta_nll_loss, weighted_gaussian_nll_loss, weighted_mse_loss

SHAPE = (4, 2, 8, 8)  # (nBatch, n_maps, nY, nX)


def make_batch(seed=0):
    """Random (pred, y, logvar, w), with pred and logvar requiring gradients."""
    g = torch.Generator().manual_seed(seed)
    pred = torch.randn(SHAPE, generator=g, requires_grad=True)
    y = torch.randn(SHAPE, generator=g)
    logvar = torch.randn(SHAPE, generator=g).requires_grad_()
    w = torch.rand(SHAPE, generator=g)
    return pred, y, logvar, w


def test_beta_nll_with_beta_0_is_gaussian_nll():
    pred, y, logvar, w = make_batch()
    torch.testing.assert_close(
        weighted_beta_nll_loss(pred, y, logvar, w, beta=0), weighted_gaussian_nll_loss(pred, y, logvar, w)
    )


def test_beta_nll_with_beta_1_trains_the_mean_as_mse():
    """With beta = 1 the mean's gradient is half MSE's (the NLL's 1/2 (pred - y)^2 / var, times the detached var)."""
    pred, y, logvar, w = make_batch()
    (beta_grad,) = torch.autograd.grad(weighted_beta_nll_loss(pred, y, logvar, w, beta=1), pred)
    (mse_grad,) = torch.autograd.grad(weighted_mse_loss(pred, y, w), pred)
    torch.testing.assert_close(beta_grad, mse_grad / 2)


def test_beta_nll_weights_each_value_by_its_detached_variance():
    """Each value's beta-NLL is its Gaussian NLL times var ** beta, and that factor passes no gradient to logvar."""
    pred, y, logvar, w = make_batch()
    beta = 0.5
    (beta_grad,) = torch.autograd.grad(weighted_beta_nll_loss(pred, y, logvar, w, beta=beta), logvar)
    (nll_grad,) = torch.autograd.grad(weighted_gaussian_nll_loss(pred, y, logvar, w), logvar)
    torch.testing.assert_close(beta_grad, nll_grad * logvar.detach().exp() ** beta)
