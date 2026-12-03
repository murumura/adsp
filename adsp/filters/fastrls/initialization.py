"""Exact prewindowed startup and batch LS state reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from adsp.core import Array


@dataclass
class ExactLSInitializer:
  n_coef: int
  init_coef: Array | None = None
  eps: float = 1e-12
  dtype: object = np.float64
  scalar_type: type[np.floating] = field(init=False, repr=False)
  w: Array = field(init=False, repr=False)
  x_hist: Array = field(init=False, repr=False)
  d_hist: Array = field(init=False, repr=False)
  k: int = field(init=False, default=0)

  def __post_init__(self):
    if self.n_coef < 1:
      raise ValueError("n_coef must be positive")
    self.dtype = np.dtype(self.dtype)
    if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
      raise ValueError("Exact initialization supports real float32 or float64")
    self.scalar_type = self.dtype.type
    self.w = np.zeros(self.n_coef, dtype=self.dtype)
    if self.init_coef is not None:
      self.w[:] = self.init_coef
    self.x_hist = np.zeros(self.n_coef + 1, dtype=self.dtype)
    self.d_hist = np.zeros_like(self.x_hist)

  def step(self, xk: float, dk: float) -> dict:
    """Fit the newest constraint without disturbing earlier constraints."""
    xk, dk = self.scalar_type(xk), self.scalar_type(dk)
    k = self.k
    if k >= self.n_coef:
      raise RuntimeError("Exact fitting period completed")
    if k == 0 and abs(xk) <= self.eps:
      raise ValueError("Exact initialization requires a nonzero first input sample")
    self.x_hist[k], self.d_hist[k] = xk, dk

    # build reverse input start from index k
    # x_hist = [x_0, x_1, ..., x_{k-1}, x_k, 0, ...] ->  x_hist = [x_k, x_{k-1}, ..., x_1, x_0, 0, ....] 
    # as for the prewindowed data x_l = 0, if l < 0
    reg = self.x_hist[k::-1]

    # For k < N, skip multiplications with trailing zero-valued samples:
    # y(k) = sum_{i=0}^{k} w_i(k-1) * x(k-i)
    y = self.w[:k + 1] @ reg

    # a-priori error
    e = dk - y

    self.w[k] += e / self.x_hist[0] # Use += instead of = to support non-zero initial coefficients.
    
    # a-posteriori error
    eps=dk - self.w[:k + 1] @ reg
    
    self.k += 1
    return dict(y=y, e=e, eps=eps, w=self.w.copy())

  def finish(self, xk: float, dk: float, lam: float) -> dict:
    """At k=N, reconstruct all finite FTRLS states using weighted LS/QR."""
    n = self.n_coef
    if self.k != n:
      raise RuntimeError("Exact fitting period not completed")
    self.x_hist[n], self.d_hist[n] = xk, dk
    # Build the augmented regressor matrix with N+1 columns:
    # x(l,N+1) = [x(l), x(l-1), ..., x(l-N)]^T.
    #
    # The extra sample allows both forward and backward LS problems
    # to be constructed from the same augmented data matrix:
    #   Forward : predict x(l)   from x(l-1,N).
    #   Backward: predict x(l-N) from x(l,N).
    #   Joint   : predict d(l)   from x(l,N).
    padded = np.pad(self.x_hist.astype(np.float64), (n, 0))
    X_aug = np.lib.stride_tricks.sliding_window_view(padded, n + 1)[:, ::-1]
    # turn weighted LS problem into ordinary LS problem
    scale = np.sqrt(float(lam) ** np.arange(n, -1, -1))
    A = X_aug * scale[:, None] # weighted X_{arguement}
    weighted_d = self.d_hist * scale

    # Partition the weighted augmented matrix into three LS problems.
    #
    # Forward prediction:
    #   A_f @ wf approximates a_f = weighted x(l).
    #   A_f contains the previous N samples, x(l-1,N).
    A_f, a_f = A[:, 1:], A[:, 0]

    # Backward prediction:
    #   A_b @ wb approximates a_b = weighted x(l-N).
    #   A_b contains the current N samples, x(l,N).
    A_b, a_b = A[:, :-1], A[:, -1]

    a_f = A[:, 0]  # Weighted forward desired signal
    a_b = A[:, -1] # Weighted backward desired signal
    def fit(x: Array, target: Array) -> tuple[Array, float]:
      w, _, rank, _ = np.linalg.lstsq(x, target, rcond=None)
      if rank != n:
        raise np.linalg.LinAlgError("Rank-deficient exact FTRLS startup")
      r = target - x @ w
      return w, float(r @ r)
    
    # Reconstruct the forward predictor and its minimum LS energy.
    # Required by Eqs. (8.3), (8.4), (8.7), and (8.8).
    wf, xi_f = fit(A_f, a_f)

    # Reconstruct the backward predictor and its minimum LS energy.
    # Required by Eqs. (8.11), (8.13), (8.14), and (8.15).
    wb, xi_b = fit(A_b, a_b)


    # Reconstruct the joint-process estimator using the same regressor
    # matrix as the backward predictor, but with the external desired signal.
    # Its minimum LS energy is not required by Algorithm 8.1.
    w_joint, _ = fit(A_b, weighted_d)

    # A_b[:-1] includes the extra forgetting factor lambda for the prior covariance.
    prior = A_b[:-1]

    # Current N-dimensional regressor x(N,N).
    # Remove the oldest sample x(0) from the augmented vector x(N,N+1).
    x_curr = X_aug[-1, :-1]

    if np.linalg.matrix_rank(prior) != n:
      raise np.linalg.LinAlgError("Rank-deficient prior covariance at FTRLS handoff")
    _, r = np.linalg.qr(prior)

    # Solve R.T @ z = x_curr, followed by R @ phi_hat = z.
    # phi_hat(N,N) = inv(lambda * R_D(N-1,N)) @ x(N,N).
    phi_hat = np.linalg.solve(r, np.linalg.solve(r.T, x_curr))

    # Conversion factor from Eq. (8.29).
    gamma = 1.0 / (1.0 + x_curr @ phi_hat)
    if not (np.isfinite(gamma) and 0.0 < gamma <= 1.0 and xi_f > 0.0 and xi_b > 0.0):
      raise FloatingPointError("Invalid exact FTRLS handoff states")
    self.k += 1
    return dict(w=w_joint, wf=wf, wb=wb, xi_f=xi_f, xi_b=xi_b, phi_hat=phi_hat, gamma=float(gamma))

