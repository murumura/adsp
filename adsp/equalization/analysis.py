"""Pole/residue checks of ideal two-sided inverse equalizers."""

import numpy as np
from scipy.signal import residue


def inversePolynomialResidues(h: np.ndarray, q: np.ndarray, reg: float):
  """Return polynomial, poles, partial-fraction residues and stable w[0].

  For centered q[-nu:nu], W(D) = ||h|| D**nu / P(D). Exterior
  poles contribute to the constant term; interior poles are anticausal.
  Repeated poles use scipy.signal.residue's ascending multiplicity order.
  """
  energy = float(np.vdot(h, h).real)
  q = np.asarray(q, dtype=np.complex128).reshape(-1)
  if energy <= 0 or not len(q) or len(q) % 2 != 1 or reg < 0:
    raise ValueError('h must have nonzero energy; q must be odd-length and centered; reg must be nonnegative')
  nu = len(q) // 2
  poly = energy * q[::-1].copy()
  poly[nu] += energy * reg
  h_norm = np.sqrt(energy)
  numerator = np.zeros(nu + 1, dtype=np.float64)
  numerator[0] = h_norm
  residues, roots, direct = residue(numerator, np.real_if_close(poly))
  if np.any(abs(abs(roots) - 1) < 1e-7):
    raise ValueError('The stable two-sided inverse requires a unit-circle ROC without poles')
  center = complex(direct[-1]) if len(direct) else 0j
  power = 0
  for i, (pole, value) in enumerate(zip(roots, residues)):
    power = power + 1 if i and pole == roots[i - 1] else 1
    if abs(pole) > 1:
      center += value / (-pole)**power
  order = sorted(range(len(roots)), key=lambda i: (abs(roots[i]) < 1.0, np.angle(roots[i])))
  roots, residues = (roots[order], residues[order])
  return (poly, roots, residues, center)
