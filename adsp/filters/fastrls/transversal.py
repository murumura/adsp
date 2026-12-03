"""Diniz Algorithm 8.1: real-valued fast transversal RLS."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Literal, Tuple
from adsp.core import Array
from adsp.filters.base import BaseLMS
from .initialization import ExactLSInitializer


@dataclass
class FastTransversalRLS(BaseLMS):
  """Algorithm 8.1 with textbook or exact weighted-LS/QR startup."""

  lam: float = 0.99
  epsilon: float = 1.0 #initialization constant in Eq. (8.23)
  eps: float = 1e-12 # avoid Exact initialization x(0) threshold too small cause overflow
  init_mode: Literal["regularized", "exact"] = "regularized"
  dtype: object = np.float64
  scalar_type: type[np.floating] = field(init=False, repr=False)
  wf: Array = field(init=False, repr=False)
  wb: Array = field(init=False, repr=False)
  phi_hat: Array = field(init=False, repr=False)
  delay_line: Array = field(init=False, repr=False)
  xi_f: np.floating = field(init=False)
  xi_b: np.floating = field(init=False)
  gamma: np.floating = field(init=False)
  k: int = field(init=False)
  _initializer: ExactLSInitializer | None = field(init=False, repr=False)

  def __post_init__(self):
    self.mu = None
    super().__post_init__()
    if self.n_coef < 1 or not 0.0 < self.lam <= 1.0:
      raise ValueError("Require nonnegative filter_order and 0 < lam <= 1")
    if not np.isfinite(self.epsilon) or self.epsilon <= 0 or not np.isfinite(self.eps) or self.eps <= 0:
      raise ValueError("epsilon and eps must be finite and positive")
    if self.init_mode not in ("regularized", "exact"):
      raise ValueError("Unsupported initialization mode")
    self.dtype = np.dtype(self.dtype)
    if self.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
      raise ValueError("Algorithm 8.1 supports real float32 or float64")
    self.scalar_type = self.dtype.type
    self.lam = self.scalar_type(self.lam)
    self.epsilon = self.scalar_type(self.epsilon)
    self.eps = self.scalar_type(self.eps)
    if not np.all(np.isfinite([self.lam, self.epsilon, self.eps])) or min(self.lam, self.epsilon, self.eps) <= 0:
      raise ValueError("lam, epsilon and eps must be representable in dtype")
    self.resetState()

  def resetState(self):
    n = self.n_coef
    self.w = np.zeros(n, dtype=self.dtype)
    if self.init_coef is not None:
      init = self._realArray(self.init_coef)
      if init.shape != (n,):
        raise ValueError("Invalid init_coef shape")
      self.w[:] = init
    self.wf = np.zeros_like(self.w)                           # (8.21)
    self.wb = np.zeros_like(self.w)
    self.phi_hat = np.zeros_like(self.w)
    self.delay_line = np.zeros(n + 1, dtype=self.dtype)
    self.gamma = self.scalar_type(1.0)                        # (8.22)
    self.xi_f = self.xi_b = self.epsilon                      # (8.23)
    self.k = 0
    self._initializer = None
    if self.init_mode == "exact":
      self.xi_f = self.xi_b = self.scalar_type(0.0)
      self._initializer = ExactLSInitializer(n, self.w, self.eps, self.dtype)

  def _realArray(self, x) -> Array:
    a = np.asarray(x)
    if np.iscomplexobj(a) and np.any(a.imag != 0):
      raise ValueError("Complex input is not supported by real Algorithm 8.1")
    a = np.asarray(a.real, dtype=self.dtype)
    if not np.all(np.isfinite(a)):
      raise ValueError("Non-finite input")
    return a

  def _trace(self, y, e, eps, ef, eps_f, eb, eps_b, gamma_aug, phi_hat_aug, phase) -> dict:
    return dict(y=y, e=e, eps=eps, ef=ef, eps_f=eps_f, eb=eb, eps_b=eps_b,
                gamma=self.gamma, gamma_aug=gamma_aug, xi_f=self.xi_f, xi_b=self.xi_b,
                phi_hat=self.phi_hat.copy(), phi_hat_aug=phi_hat_aug, wf=self.wf.copy(),
                wb=self.wb.copy(), w=self.w.copy(), phase=phase)

  def _exactStep(self, xk: float, dk: float, reg: Array) -> dict:
    init = self._initializer
    n, k = self.n_coef, self.k
    ef = xk - self.wf @ reg[1:]
    eb = reg[-1] - self.wb @ reg[:-1]
    y = self.w @ reg[:-1]
    e = dk - y
    if k < n:
      result = init.step(xk, dk)
      self.w = result["w"]
      # The forward predictor fits samples 1,...,k; x(0) remains unpredicted.
      if k > 0:
        self.wf[k - 1] += ef / init.x_hist[0]
      self.xi_f = xk * xk if k == 0 else self.lam * self.xi_f
      self.gamma = self.scalar_type(0.0)
      self.phi_hat.fill(np.nan)                               # Undefined until full prior rank.
      phase = "exact_fit"
    else:
      # Because there are already N prior observations and  N+1 total observations when k=N, 
      # a full-rank prior correlation matrix can be constructed.
      states = init.finish(xk, dk, self.lam)
      for key, value in states.items():
        value = np.asarray(value, dtype=self.dtype) if isinstance(value, np.ndarray) else self.scalar_type(value)
        setattr(self, key, value)
      self._initializer = None
      phase = "exact_seed"
    eps = dk - self.w @ reg[:-1]
    eps_f = xk - self.wf @ reg[1:]
    eps_b = reg[-1] - self.wb @ reg[:-1]
    # Even when valid gamma(N, N) and phi_hat(N, N) are obtained during the exact_seed stage,
    # finish() does not currently return augmented states, so these two augmented trace fields
    # remain placeholders.
    return self._trace(y, e, eps, ef, eps_f, eb, eps_b, self.scalar_type(0.0), np.full(n + 1, np.nan, dtype=self.dtype), phase)

  def step(self, xk: float, dk: float) -> dict:
    """Consume one sample, returning a-priori output/error and internal trace."""
    xk, dk = self._realArray(xk)[()], self._realArray(dk)[()]
    if not isinstance(xk, np.floating) or not isinstance(dk, np.floating):
      raise ValueError("step requires scalar inputs")
    reg = np.empty_like(self.delay_line)
    reg[0], reg[1:] = xk, self.delay_line[:-1]
    if self._initializer is not None:
      result = self._exactStep(xk, dk, reg)
    else:
      result = self._recursiveStep(xk, dk, reg)
    self.delay_line = reg
    self.k += 1
    return result

  def _recursiveStep(self, xk: float, dk: float, reg: Array) -> dict:
    x_curr, x_prev = reg[:-1], reg[1:]
    lam = self.lam
    one = self.scalar_type(1.0)
    f_prev, b_prev = lam * self.xi_f, lam * self.xi_b
    if min(f_prev, b_prev, self.gamma) <= 0.0:
      raise FloatingPointError(f"Invalid FTRLS prior state at k={self.k}")

    ef = xk - self.wf @ x_prev
    eps_f = ef * self.gamma                                   # (8.2)
    xi_f = f_prev + ef * eps_f                                # (8.3)
    wf = self.wf + self.phi_hat * eps_f                       # (8.8)
    alpha_f = ef / f_prev
    phi_hat_aug = np.empty_like(reg)
    phi_hat_aug[0] = alpha_f

    # Use the previous `self.wf` instead of the newly computed local `wf`.
    # Eq. (8.7) requires w_f(k-1, N) rather than w_f(k, N), which is why
    # the updated forward coefficients are temporarily stored in a local variable.
    phi_hat_aug[1:] = self.phi_hat - alpha_f * self.wf        # (8.7)
    gamma_aug = f_prev / xi_f * self.gamma                    # (8.4)

    phi_last = phi_hat_aug[-1]
    eb = b_prev * phi_last                                    # (8.15)
    gamma_inv = one / gamma_aug - phi_last * eb               # (8.17)
    if not np.isfinite(gamma_inv) or gamma_inv <= 0.0:
      raise FloatingPointError(f"Invalid conversion factor at k={self.k}: gamma_inv={gamma_inv}")
    gamma = one / gamma_inv
    eps_b = eb * gamma                                        # (8.9)
    xi_b = b_prev + eps_b * eb                                # (8.11)
    phi_hat = phi_hat_aug[:-1] + phi_last * self.wb           # (8.14)
    wb = self.wb + phi_hat * eps_b                            # (8.13)

    y = self.w @ x_curr
    e = dk - y                                                # (8.18)
    eps = gamma * e                                           # (8.19)
    w = self.w + phi_hat * eps                                # (8.20)

    if not (np.all(np.isfinite([xi_f, xi_b, gamma])) and xi_f > 0 and xi_b > 0 and gamma > 0
            and all(np.all(np.isfinite(v)) for v in (wf, wb, w, phi_hat))):
      raise FloatingPointError(f"Non-finite FTRLS state at k={self.k}")
    self.wf, self.wb, self.w = wf, wb, w
    self.xi_f, self.xi_b, self.gamma = xi_f, xi_b, gamma
    self.phi_hat = phi_hat
    return self._trace(y, e, eps, ef, eps_f, eb, eps_b, gamma_aug, phi_hat_aug, "recursive")

  def __call__(self, x: Array, d: Array, train: bool = True) -> Tuple[Array, Array, Array]:
    """Return y, a-priori e, and weights; continue stream when train=True."""
    x, d = self._realArray(x), self._realArray(d)
    if x.ndim != 1 or x.shape != d.shape:
      raise ValueError("x and d must have equal one-dimensional shapes")
    y, e = np.empty_like(x), np.empty_like(x)
    w_hist = np.empty((x.size + 1, self.n_coef), dtype=self.dtype)
    w_hist[0] = self.w
    reg = self.delay_line.copy()
    for i, (xk, dk) in enumerate(zip(x, d)):
      if train:
        out = self.step(xk, dk)
        y[i], e[i] = out["y"], out["e"]
      else:
        reg[1:], reg[0] = reg[:-1], xk
        y[i] = self.w @ reg[:-1]
        e[i] = dk - y[i]
      w_hist[i + 1] = self.w
    return y, e, w_hist
