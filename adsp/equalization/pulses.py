"""equalization / pulses algorithms and helpers."""

from __future__ import annotations

import numpy as np
from adsp.core import Array
from scipy.signal import fftconvolve, hilbert

_scipy_import_error = None

def _requireScipy() -> None:
  if fftconvolve is None or hilbert is None:
    raise ImportError("SciPy is required for the FSE / Nyquist-inband illustration helpers.") from _scipy_import_error

def rootRaisedCosine(t: Array, beta: float = 0.35, symbol_period: float = 1.0) -> Array:
  """Unit-energy root-raised-cosine pulse used by the FSE illustrations.

  This is a numerical pulse generator for the executable examples; it is not a
  new equalizer assumption.  ``beta=0`` reduces to the sinc pulse used by the
  textbook's orthonormal shifted-sinc examples.
  """
  if not 0.0 <= beta <= 1.0 or symbol_period <= 0.0:
    raise ValueError("beta must be in [0, 1] and symbol_period > 0")

  u = np.asarray(t, dtype=np.float64) / symbol_period
  if beta == 0.0:
    return np.sinc(u) / np.sqrt(symbol_period)

  result = np.empty_like(u)
  at_zero = np.isclose(u, 0.0, atol=1e-12)
  at_special = np.isclose(np.abs(u), 1.0 / (4.0 * beta), atol=1e-12)
  other = ~(at_zero | at_special)

  result[at_zero] = (1.0 + beta * (4.0 / np.pi - 1.0)) / np.sqrt(symbol_period)

  result[at_special] = (
      beta
      / np.sqrt(2.0 * symbol_period)
      * (
          (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
          + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
      )
  )

  v = u[other]
  result[other] = (
      (
          np.sin(np.pi * (1.0 - beta) * v)
          + 4.0 * beta * v * np.cos(np.pi * (1.0 + beta) * v)
      )
      / (np.pi * v * (1.0 - (4.0 * beta * v) ** 2))
      / np.sqrt(symbol_period)
  )

  return result


def sampledPulse(
  channel: Array,
  oversampling: int,
  span_symbols: int = 12,
  timing_offset: float = 0.0,
  rolloff: float = 0.35,
) -> tuple[Array, Array]:
  """Build the high-rate receive pulse ``g[n]`` used by the FSE examples.

  With T=1,

    g[n] = sum_j h[j] p(n/ell + timing_offset - j),

  where ``p`` is an RRC pulse (sinc when ``rolloff=0``).  The textbook's
  anti-alias gain sqrt(T) is one under this T=1 normalization.  The finite pulse
  span is an explicit simulation approximation.
  """
  if oversampling < 2 or span_symbols < 2:
    raise ValueError("oversampling >= 2 and span_symbols >= 2 required")
  c = np.asarray(channel, dtype=np.complex128).reshape(-1)
  if c.size == 0 or not np.any(c):
    raise ValueError("channel must contain nonzero taps")

  idx = np.arange(
    -span_symbols * oversampling,
    (span_symbols + c.size - 1) * oversampling + 1,
    dtype=int,
  )
  t = idx / oversampling + float(timing_offset)
  # g[n]=h[0]p(t_n)+h[1]p(t_n-1)+....+h[L_h-1]p(t_n-(L_h-1)).
  g = sum(coef * rootRaisedCosine(t - j, rolloff) for j, coef in enumerate(c))
  return idx, np.asarray(g, dtype=np.complex128)


def sampleChannelOutput(
  x: Array,
  g_index: Array,
  g: Array,
  oversampling: int,
) -> Array:
  """Generate r[n] = sum_k x[k] * g_phys[n - oversampling*k].

  g_phys denotes the pulse indexed by physical sample lag:
      g_phys[g_index[j]] = g[j].

  Symbols and pulse coefficients outside their finite supports are zero.
  Return the physical-time window n = 0, ..., oversampling*len(x) - 1.
  """
  _requireScipy()

  # Flatten the inputs. Each pulse[j] belongs to physical lag idx[j].
  x_arr = np.asarray(x, dtype=np.complex128).reshape(-1)
  idx = np.asarray(g_index, dtype=int).reshape(-1)
  pulse = np.asarray(g, dtype=np.complex128).reshape(-1)

  if x_arr.size == 0 or pulse.size == 0 or idx.size != pulse.size:
    raise ValueError("x and g must be nonempty; g_index must match g")

  # Convolution treats adjacent array entries as consecutive samples,
  # so the physical pulse indices must also increase by one.
  if np.any(np.diff(idx) != 1):
    raise ValueError("g_index must contain consecutive physical sample indices")

  if not isinstance(oversampling, (int, np.integer)) or oversampling < 2:
    raise ValueError("oversampling must be an integer >= 2")

  # Place symbol x[k] at high-rate time n = oversampling*k.
  # The samples between symbols remain zero.
  # Example: x = [1, 2], oversampling = 2 -> up = [1, 0, 2, 0].
  up = np.zeros(oversampling * x_arr.size, dtype=np.complex128)
  up[::oversampling] = x_arr

  # Compute the complete linear convolution, including both boundary tails.
  #
  # Because pulse[j] = g_phys[j + idx[0]],
  #   full[q] = sum_m up[m] * pulse[q - m]
  #           = sum_m up[m] * g_phys[q - m + idx[0]]
  #           = r[q + idx[0]].
  #
  # Therefore, full[0] corresponds to physical time idx[0].
  full = fftconvolve(up, pulse, mode="full")

  # Select physical times n = 0, ..., up.size - 1.
  # From n = q + idx[0], the corresponding array position is q = n - idx[0].
  # Example: idx[0] = -1 -> physical time n = 0 reads full[1].
  sample_indices = np.arange(up.size, dtype=int)
  conv_indices = sample_indices - idx[0]

  # Initialize all requested samples to zero. Positions outside full's
  # stored range will remain zero, implementing zero extension.
  output = np.zeros(up.size, dtype=np.complex128)

  # Exclude invalid positions before indexing full:
  # negative NumPy indices would read from the end, while indices at or
  # above full.size would raise an IndexError.
  valid = (conv_indices >= 0) & (conv_indices < full.size)

  # Read only valid source positions and fill their corresponding outputs.
  output[valid] = full[conv_indices[valid]]

  return output

__all__ = ['rootRaisedCosine', 'sampledPulse', 'sampleChannelOutput']
