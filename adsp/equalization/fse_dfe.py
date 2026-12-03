"""Cioffi Ch. 3.6 polyphase fractionally spaced MMSE-DFE and ZF-DFE.

The input is the *high-rate* anti-alias-filtered receive stream.  Feedforward
processing is polyphase, while decision feedback remains symbol-rate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
from scipy.signal import fftconvolve
from adsp.core import Array
from adsp.equalization.canonical_dfe import BaseCanonicalDfe
from adsp.equalization.fse import BaseFse


@dataclass
class BaseFractionallySpacedDfe(BaseCanonicalDfe):
  """Ideal polyphase DFE plus finite per-branch FIR and symbol-rate feedback.

  The polyphase convention is shared with BaseFse:
    Y_i[k] = r[ell*k-i], H_i(D) = sum_m g[ell*m-i] D**m.
    z[k] = sum_i sum_m w_branch[i,m] Y_i[k-m].

  The branch FF frequency response is
    W_i(D) = H_i*(D**(-*)) / (ell*||h||**2*factor_scale*G*(D**(-*)))
  and the feedback response is 1-G(D), or 1-G_U(D) when unbiased.

  Receiver noise normalization matches BaseFse:
    R_{N_i N_j}(D) = ell*noise_var*delta_ij.
    SNR_MFB = E_x*||h||**2/noise_var.

  ``N_taps`` is the number of finite FIR taps PER polyphase branch.
  This implementation is a centered truncation of the ideal polyphase FF;
  it is not the optimal finite-length jointly designed DFE.
  Feedforward defaults to branch convolution; the composite FIR is a reference.
  """

  g: Array = field(default_factory=lambda: np.array([1.0 + 0j]))
  g_index: Array = field(default_factory=lambda: np.array([0]))
  oversampling: int = 2
  symbol_energy: float = 1.0
  noise_var: float = 0.1
  N_taps: int = 129
  N_fft: Optional[int] = getattr(BaseCanonicalDfe, "N_fft", None)  # Support the canonical FFT name.
  feedforward_method: Literal["polyphase", "composite"] = "polyphase"

  h_branch: Array = field(init=False, repr=False)
  h_index: Array = field(init=False, repr=False)
  h_bins: Array = field(init=False, repr=False)
  w_branch: Array = field(init=False, repr=False)
  w_branch_index: Array = field(init=False, repr=False)
  w_branch_bins: Array = field(init=False, repr=False)

  def __post_init__(self) -> None:
    if self.N_taps <= 0 or self.N_taps % 2 != 1:
      raise ValueError('polyphase N_taps must be a positive odd integer')
    if self.symbol_energy <= 0 or self.noise_var <= 0:
      raise ValueError('symbol_energy and noise_var must be positive')

    if self.feedforward_method not in ("polyphase", "composite"):
      raise ValueError("feedforward_method must be 'polyphase' or 'composite'")

    # Preserve the existing FSE pulse indexing, matched energy and Q(D).
    # The LE baseline is used only as a polyphase geometry/reference object.
    reference = BaseFse(
      g=self.g, g_index=self.g_index, oversampling=self.oversampling,
      N_taps=self.N_taps, N_fft=self.N_fft, criterion=self.criterion,
      symbol_energy=self.symbol_energy, noise_var=self.noise_var, eps=self.eps,
    )
    self.q = reference.q.copy()
    self.q_zero_index = int(np.flatnonzero(reference.q_index == 0)[0])
    self.h_norm = reference.h_norm
    self.snr_mfb = float(self.symbol_energy * self.h_norm**2 / self.noise_var)
    self.h_branch = reference.h_branch.copy()
    self.h_index = reference.h_index.copy()
    self.h_bins = reference.h_bins.copy()
    super().__post_init__()

  @classmethod
  def fromPulse(cls, g_index: Array, g: Array, **kwargs):
    return cls(g_index=g_index, g=g, **kwargs)

  def design(self) -> Array:
    """Design canonical feedback and per-phase fractionally spaced feedforward."""
    super().design()
    # A matched-filter observation formed from polyphase samples is
    # Y_MF(D) = sum_i H_i*(D**(-*)) Y_i(D) / (ell*||h||).
    # Cascading canonical W_DFE with this observation gives each W_i.
    self.w_branch_bins = (
      np.conj(self.h_bins) * self._w_bins[np.newaxis, :] / (self.oversampling * self.h_norm)
    )
    half = self.N_taps // 2
    self.w_branch_index = np.arange(-half, half + 1, dtype=int)
    periodic = np.fft.ifft(self.w_branch_bins, axis=1)
    self.w_branch = periodic[:, np.mod(self.w_branch_index, self.N_fft)].astype(self.dtype)
    return self.w_branch.copy()

  def polyphaseQBins(self) -> Array:
    """Q_FS(D)=sum_i |H_i(D)|^2/(ell*||h||^2), on the native FFT grid."""
    return np.sum(np.abs(self.h_bins)**2, axis=0) / (self.oversampling * self.h_norm**2)

  def branchFrequencyResponse(self, centered: bool = True) -> tuple[Array, Array]:
    """Return the ideal complex frequency response of every symbol-rate branch."""
    if centered:
      return np.fft.fftshift(self._omega_bins), np.fft.fftshift(self.w_branch_bins, axes=1)
    return self._omega_bins.copy(), self.w_branch_bins.copy()

  def compositeTaps(self) -> tuple[Array, Array]:
    """Interleave w_branch[i,m] as high-rate lag ell*m+i (as in BaseFse)."""
    # build high rate lag for each interleaved high-rate coeffs
    lag = (self.oversampling * self.w_branch_index[np.newaxis, :] + np.arange(self.oversampling)[:, np.newaxis]).ravel()
    values = self.w_branch.ravel()
    index = np.arange(lag.min(), lag.max() + 1, dtype=int)
    taps = np.zeros(index.size, dtype=np.complex128)
    taps[lag - index[0]] = values
    return index, taps.astype(self.dtype)

  def feedforwardPolyphase(self, received: Array, N_symbols: Optional[int] = None) -> Array:
    """Convolve the symbol-rate branches Y_i[k] = r[ell*k-i] and sum."""
    received = np.asarray(received, dtype=self.dtype).reshape(-1).astype(np.complex128, copy=False)
    ell = self.oversampling
    if N_symbols is None:
      N_symbols = received.size // ell
    if N_symbols < 0:
      raise ValueError('N_symbols must be nonnegative')

    output = np.zeros(N_symbols, dtype=np.complex128)
    if received.size == 0 or N_symbols == 0:
      return output.astype(self.dtype, copy=False)

    k = np.arange(N_symbols, dtype=int)
    for i in range(ell):
      # The first valid branch sample has physical symbol index start.
      phase = (-i) % ell
      start = (phase + i) // ell
      y = received[phase::ell]
      if y.size == 0:
        continue

      taps = self.w_branch[i].astype(np.complex128, copy=False)
      filtered = fftconvolve(y, taps, mode='full')
      indices = k - start - self.w_branch_index[0]
      valid = (indices >= 0) & (indices < filtered.size)
      output[valid] += filtered[indices[valid]]

    return output.astype(self.dtype, copy=False)

  def feedforwardComposite(self, received: Array, N_symbols: Optional[int] = None) -> Array:
    """Reference high-rate convolution followed by symbol-rate sampling."""
    received = np.asarray(received, dtype=self.dtype).reshape(-1).astype(np.complex128, copy=False)
    if N_symbols is None:
      N_symbols = received.size // self.oversampling
    if N_symbols < 0:
      raise ValueError('N_symbols must be nonnegative')

    output = np.zeros(N_symbols, dtype=np.complex128)
    if received.size == 0 or N_symbols == 0:
      return output.astype(self.dtype, copy=False)

    index, taps = self.compositeTaps()
    filtered = fftconvolve(received, taps.astype(np.complex128, copy=False), mode='full')
    indices = self.oversampling * np.arange(N_symbols, dtype=int) - index[0]
    valid = (indices >= 0) & (indices < filtered.size)
    output[valid] = filtered[indices[valid]]
    return output.astype(self.dtype, copy=False)

  def feedforwardSamples(
    self,
    received: Array,
    N_symbols: Optional[int] = None,
    method: Optional[Literal["polyphase", "composite"]] = None,
  ) -> Array:
    """Select the FF implementation; inherited apply() uses feedforward_method."""
    method = self.feedforward_method if method is None else method
    if method == "polyphase":
      return self.feedforwardPolyphase(received, N_symbols)
    if method == "composite":
      return self.feedforwardComposite(received, N_symbols)
    raise ValueError("method must be 'polyphase' or 'composite'")

  def finiteCascade(self) -> tuple[Array, Array]:
    """Return symbol-domain equivalent channel of the actual finite FS feedforward."""
    cascade = sum(
      np.convolve(self.w_branch[i], self.h_branch[i])
      for i in range(self.oversampling)
    )
    start = int(self.w_branch_index[0] + self.h_index[0])
    return np.arange(start, start + cascade.size), cascade


@dataclass
class MMSEFSDFE(BaseFractionallySpacedDfe):
  """Polyphase MMSE-DFE with optional unbiased/biased decision processing."""
  criterion: Literal['mmse'] = 'mmse'


@dataclass
class ZFFSDFE(BaseFractionallySpacedDfe):
  """Polyphase ZF-DFE with postcursor decision feedback."""
  criterion: Literal['zf'] = 'zf'


__all__ = ['BaseFractionallySpacedDfe', 'MMSEFSDFE', 'ZFFSDFE']