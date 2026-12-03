"""equalization / nyquist inband algorithms and helpers."""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from adsp.core import Array
from scipy.signal import fftconvolve
from adsp.equalization.pulses import _requireScipy


@dataclass
class NyquistInband:
  """Four independent real FIR paths for Nyquist-inband equalization.

  Filter-bank input/output relation at symbol instants (consuming 2/T streams):

      [z_I]   [W_II  W_IQ] [I]
      [z_Q] = [W_QI  W_QQ] [Q]

  Here ``w[out, inp, tap]`` stores four independent real FIR filters sampled on
  the 2/T stream grid (with I/Q typically staggered by T/4). Unlike a standard
  complex equalizer that enforces W_II = W_QQ and W_IQ = -W_QI, lifting the
  conjugate-symmetry constraint allows the equalizer to compensate for nonideal
  phase-splitter gain mismatch and I/Q leakage.

  Note:
    The textbook specifies the four-independent-filter architecture, not a
    specific adaptation rule. ``fitNlms`` and ``fitWiener`` are explicit
    executable modeling choices for illustration and verification.
  """

  N_taps: int = 31
  step_size: float = 0.45
  eps: float = 1e-5

  w: Array = field(init=False, repr=False)       # Shape: (2, 2, N_taps) -> [out, inp, tap]
  w_index: Array = field(init=False, repr=False) # Centered odd-length lags on the 2/T grid
  trace: Array = field(init=False, repr=False)   # Sparse squared-error trace from fitNlms

  def __post_init__(self) -> None:
    if self.N_taps < 1 or self.N_taps % 2 != 1:
      raise ValueError("N_taps must be a positive odd integer")
    if not 0.0 < self.step_size < 1.0 or self.eps <= 0.0:
      raise ValueError("require 0 < step_size < 1 and eps > 0")

    half = self.N_taps // 2
    self.w_index = np.arange(-half, half + 1, dtype=int)
    self.w = np.zeros((2, 2, self.N_taps), dtype=np.float64)
    self.trace = np.zeros(0, dtype=np.float64)

  @staticmethod
  def _validateInputs(i_stream: Array, q_stream: Array) -> tuple[Array, Array]:
    """Validate and flatten the paired real 2/T I/Q input streams."""
    i = np.asarray(i_stream, dtype=np.float64).reshape(-1)
    q = np.asarray(q_stream, dtype=np.float64).reshape(-1)
    if len(i) == 0 or len(i) != len(q):
      raise ValueError("I and Q streams must have the same nonzero length")
    return i, q

  def makeRegressor(
    self,
    i_stream: Array,
    q_stream: Array,
    symbol_index: int,
  ) -> Array:
    """Return the concatenated 2*N_taps real regressor for one symbol instant.

    Symbol instant ``k`` aligns with sample ``2*k`` on the 2/T stream grid;
    centered taps read indices ``2*k - w_index`` from both I and Q streams.
    """
    i, q = self._validateInputs(i_stream, q_stream)
    j = 2 * symbol_index - self.w_index
    if j.min() < 0 or j.max() >= len(i):
      raise IndexError("need more input/guard samples for centered taps")
    return np.concatenate((i[j], q[j]))

  def fitNlms(
    self,
    i_stream: Array,
    q_stream: Array,
    desired_passband: Array,
    start: int,
    stop: int,
    epochs: int = 2,
  ) -> Array:
    """Supervised 2x2 real NLMS training over symbol range ``[start, stop)``.

    Updates ``coef = self.w.reshape(2, 2*N_taps)`` in place using:
      err = [Re(d_k), Im(d_k)]^T - coef @ u_k
      coef += step_size * outer(err, u_k) / (eps + ||u_k||^2)
    """
    i, q = self._validateInputs(i_stream, q_stream)
    target = np.asarray(desired_passband, dtype=np.complex128).reshape(-1)

    if start < 0 or stop > len(target) or start >= stop or epochs < 1:
      raise ValueError("invalid training range or epochs")
    if (
      2 * start - self.w_index.max() < 0
      or 2 * (stop - 1) - self.w_index.min() >= len(i)
    ):
      raise ValueError("training range exceeds available centered FIR inputs")

    # View of self.w with shape (2, 2 * N_taps); row 0 = [W_II, W_IQ], row 1 = [W_QI, W_QQ].
    coef = self.w.reshape(2, -1)
    trace: list[float] = []

    for _ in range(epochs):
      for k in range(start, stop):
        taps = 2 * k - self.w_index
        u = np.concatenate((i[taps], q[taps]))
        desired = np.array([target[k].real, target[k].imag], dtype=np.float64)

        err = desired - coef @ u
        coef += self.step_size * np.outer(err, u) / (self.eps + np.dot(u, u))

        # Log instantaneous squared error sparsely to monitor convergence.
        if k % 128 == 0:
          trace.append(float(np.dot(err, err)))

    self.trace = np.asarray(trace, dtype=np.float64)
    return self.w.copy()

  def fitWiener(
    self,
    i_stream: Array,
    q_stream: Array,
    desired_passband: Array,
    start: int,
    stop: int,
    ridge: float = 1e-4,
  ) -> Array:
    """Finite-FIR ridge-regularized least-squares (Wiener) baseline.

    Solves (U^T U / M + ridge * I) W^T = (U^T D) / M jointly for I and Q outputs.
    """
    i, q = self._validateInputs(i_stream, q_stream)
    target = np.asarray(desired_passband, dtype=np.complex128).reshape(-1)

    if not (0 <= start < stop <= len(target)) or ridge <= 0.0:
      raise ValueError("invalid range or ridge")

    # Build 2D tap-index matrix of shape (stop - start, N_taps) on the 2/T grid.
    idx = 2 * np.arange(start, stop)[:, None] - self.w_index[None, :]
    if idx.min() < 0 or idx.max() >= len(i):
      raise ValueError("not enough I/Q samples for design")

    u = np.hstack((i[idx], q[idx]))                                   # Shape: (M, 2*N_taps)
    d = np.stack((target[start:stop].real, target[start:stop].imag), axis=1)  # Shape: (M, 2)

    scale = len(u)
    normal = (u.T @ u) / scale + ridge * np.eye(u.shape[1])
    solution = np.linalg.solve(normal, (u.T @ d) / scale)
    self.w[:] = solution.T.reshape(2, 2, self.N_taps)
    return self.w.copy()

  def apply(self, i_stream: Array, q_stream: Array, N_symbols: int) -> Array:
    """Apply the 2x2 real FIR bank and decimate to symbol-rate outputs (1/T).

    Computes 4 fast linear convolutions on the 2/T streams, then samples only at
    aligned symbol instants ``p = 2*k - w_index[0]`` with boundary protection.
    """
    _requireScipy()
    i, q = self._validateInputs(i_stream, q_stream)
    input_streams = (i, q)

    out = np.zeros((2, N_symbols), dtype=np.float64)
    p = 2 * np.arange(N_symbols, dtype=int) - self.w_index[0]

    for output in range(2):
      for inp in range(2):
        conv = fftconvolve(input_streams[inp], self.w[output, inp], mode="full")
        valid = (p >= 0) & (p < len(conv))
        out[output, valid] += conv[p[valid]]

    return out[0] + 1j * out[1]

  def symmetryMismatch(self) -> float:
    """Measure deviation from standard complex-FIR conjugate symmetry.

    Returns 0.0 iff W_II == W_QQ and W_IQ == -W_QI (ordinary complex convolution).
    Nonzero values indicate active compensation of I/Q splitter impairments.
    """
    diag_diff = np.sum((self.w[0, 0] - self.w[1, 1]) ** 2)
    cross_sum = np.sum((self.w[0, 1] + self.w[1, 0]) ** 2)
    return float(np.sqrt(diag_diff + cross_sum))


__all__ = ["NyquistInband"]

