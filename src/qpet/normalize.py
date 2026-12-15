"""Projection of RI coefficients onto a fixed integral: N for a density, 2S for spin.

The projection is the smallest shift of the coefficients, in a metric ``M``,
that sets the integral ``q·c`` to the target:

    Δc = (target - q·c) d,    d = M⁻¹q / (q·M⁻¹q),

with ``q_k = ∫ φ_k dr`` (:func:`aux_integrals`). The metrics are

* ``"coulomb"``: the two-centre Coulomb matrix ``J``, the shift of minimum
  electrostatic self-energy. It spreads the charge over the diffuse functions
  of every atom and is the one that repairs the potential outside the
  molecule. From :data:`ITERATIVE_COULOMB_NAUX` functions on, ``J⁻¹q`` is
  solved iteratively without forming ``J``.
* ``"overlap"``: the auxiliary overlap matrix, the shift of minimum L² norm of
  the density. Dense: use ``"coulomb"`` or ``"coulomb_atom"`` on large systems.
* ``"identity"``: the shift of minimum norm of the coefficients; only the s
  functions move, in proportion to their integrals.
* ``"coulomb_atom"``: ``J`` restricted to the one-centre blocks. Only s
  functions move, with a radial weighting towards the diffuse ones, and every
  atom of a species takes the same share; linear in the system size.

For a periodic system (``lattice``), ``"overlap"`` is the lattice-summed
overlap and ``"coulomb"`` the Γ-point Coulomb metric without the ``G = 0`` term,
as in PySCF's periodic density fitting. The ``G = 0`` term diverges for the
charged shift; dropping it gives the energy per cell with a uniform
neutralising background and tin-foil boundary conditions. This is a
convention: another compensating charge, or vacuum boundary conditions, would
give another direction. Both metrics are invariant to how the atoms are
wrapped into the cell, and ``"coulomb"`` tends to the metric of the isolated
system as the inverse cell volume.
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import scipy.linalg
from pyscf import gto

from qpet.basis import aux_integrals

Metric = Literal["coulomb", "overlap", "identity", "coulomb_atom"]

#: Auxiliary-basis size from which ``J⁻¹q`` is solved iteratively.
ITERATIVE_COULOMB_NAUX = 10000

_MIN_REGULARISATION = 1e-10
_MAX_REGULARISATION = 1e-4

_EWALD_OMEGA = 0.5
_EWALD_PRECISION = 1e-12
_G_CHUNK = 4096


def regularised_cho_factor(
    matrix: np.ndarray, name: str = "matrix"
) -> tuple[tuple[np.ndarray, bool], float]:
    """
    Cholesky factor of ``matrix + ε diag(matrix)`` with the smallest ``ε`` that works.

    ``ε`` is zero, then 1e-10 doubling up to 1e-4: a Tikhonov shift that damps
    the directions in which a positive semi-definite matrix is numerically
    singular (diffuse functions of many nearby atoms).

    :return: The factor as ``scipy.linalg.cho_factor`` gives it, and ``ε``.
    """
    diagonal = np.diag(matrix).copy()
    epsilon = 0.0
    while epsilon <= _MAX_REGULARISATION:
        shifted = matrix.copy()
        shifted[np.diag_indices_from(shifted)] += epsilon * diagonal
        try:
            return scipy.linalg.cho_factor(shifted, overwrite_a=True), epsilon
        except np.linalg.LinAlgError:
            epsilon = _MIN_REGULARISATION if epsilon == 0 else 2 * epsilon
    raise np.linalg.LinAlgError(
        f"{name} could not be factorised even with a relative diagonal shift "
        f"of {_MAX_REGULARISATION:g}."
    )


def _dense_solve(matrix: np.ndarray, q: np.ndarray, name: str) -> np.ndarray:
    factor, epsilon = regularised_cho_factor(matrix, name)
    if epsilon:
        warnings.warn(
            f"{name} is not positive definite (naux={len(q)}); the projection "
            f"used a relative diagonal shift of {epsilon:.1e}.",
            RuntimeWarning,
            stacklevel=3,
        )
    return scipy.linalg.cho_solve(factor, q)


def _atom_blocks_solve(auxmol: gto.Mole, q: np.ndarray) -> np.ndarray:
    x = np.zeros_like(q)
    solved: dict[str, np.ndarray] = {}
    for atom, (sh0, sh1, ao0, ao1) in enumerate(auxmol.aoslice_by_atom()):
        symbol = auxmol.atom_symbol(atom)
        if symbol not in solved:
            block = auxmol.intor("int2c2e", shls_slice=(sh0, sh1, sh0, sh1))
            solved[symbol] = scipy.linalg.cho_solve(
                scipy.linalg.cho_factor(block), q[ao0:ao1]
            )
        x[ao0:ao1] = solved[symbol]
    return x


def _periodic_metric(
    auxmol: gto.Mole, lattice: np.ndarray, metric: Literal["coulomb", "overlap"]
) -> np.ndarray:
    from pyscf.pbc import gto as pbcgto
    from pyscf.pbc.df.ft_ao import ft_ao

    log_eps = -np.log(_EWALD_PRECISION)
    alpha = min(auxmol.bas_exp(i).min() for i in range(auxmol.nbas))
    cell = pbcgto.Cell()
    cell.atom, cell.basis, cell.unit, cell.a = auxmol._atom, auxmol._basis, "B", lattice
    cell.cart, cell.spin, cell.verbose = auxmol.cart, None, 0
    cell.build(rcut=np.sqrt(log_eps * (1 / _EWALD_OMEGA**2 + 2 / alpha)))
    if metric == "overlap":
        return cell.pbc_intor("int1e_ovlp", hermi=1)

    with cell.with_range_coulomb(-_EWALD_OMEGA):
        matrix = cell.pbc_intor("int2c2e", hermi=1)
    g_max = 2 * _EWALD_OMEGA * np.sqrt(log_eps)
    mesh = [
        2 * int(np.ceil(g_max / np.linalg.norm(b))) + 1
        for b in cell.reciprocal_vectors()
    ]
    g = cell.get_Gv(mesh)
    g2 = np.einsum("gx,gx->g", g, g)
    keep = (g2 > 0) & (g2 < g_max**2)
    g, g2 = g[keep], g2[keep]
    weights = 4 * np.pi / cell.vol * np.exp(-g2 / (4 * _EWALD_OMEGA**2)) / g2
    for start in range(0, len(g2), _G_CHUNK):
        ft = ft_ao(cell, g[start : start + _G_CHUNK])
        matrix += ((ft.conj().T * weights[start : start + _G_CHUNK]) @ ft).real
    return matrix


def direction(
    auxmol: gto.Mole,
    metric: Metric = "coulomb",
    *,
    iterative: bool | None = None,
    lattice: np.ndarray | None = None,
) -> np.ndarray:
    """
    ``d = M⁻¹q / (q·M⁻¹q)``: a shift of the coefficients by ``t d`` adds ``t``.

    One direction serves every density on the same ``auxmol`` (total density,
    spin density, ensemble members).

    :param iterative: ``"coulomb"`` without ``lattice`` only: solve iteratively
        (``True``) or by Cholesky (``False``); ``None`` picks by the basis size.
    :param lattice: lattice vectors as rows (bohr): ``"coulomb"`` and
        ``"overlap"`` become the metrics of the periodic density (see the module
        docstring), solved densely.
    :return: Shape (naux,).
    """
    q = aux_integrals(auxmol)
    if lattice is not None and metric in ("coulomb", "overlap"):
        if auxmol.nao >= ITERATIVE_COULOMB_NAUX:
            raise ValueError(
                f"the periodic {metric!r} projection is solved densely and "
                f"{auxmol.nao} auxiliary functions are too many: use "
                "'coulomb_atom' or 'identity', or no projection"
            )
        matrix = _periodic_metric(auxmol, np.asarray(lattice, dtype=float), metric)
        x = _dense_solve(matrix, q, f"periodic {metric} metric")
    elif metric == "identity":
        x = q
    elif metric == "overlap":
        x = _dense_solve(auxmol.intor("int1e_ovlp"), q, "auxiliary overlap")
    elif metric == "coulomb_atom":
        x = _atom_blocks_solve(auxmol, q)
    elif metric == "coulomb":
        if iterative is None:
            iterative = auxmol.nao >= ITERATIVE_COULOMB_NAUX
        if iterative:
            try:
                from qpet._coulomb_solver import CoulombSolver
            except ImportError as err:
                raise ImportError(
                    f"the iterative solver for {auxmol.nao} auxiliary functions "
                    "needs numba and threadpoolctl: install `qpet[numba]`, or "
                    "pass iterative=False"
                ) from err

            x = CoulombSolver(auxmol).solve(q)
        else:
            x = _dense_solve(auxmol.intor("int2c2e"), q, "Coulomb metric")
    else:
        raise ValueError(
            f"unknown metric {metric!r}; use 'coulomb', 'overlap', 'identity' "
            "or 'coulomb_atom'"
        )
    return x / (q @ x)


def project(
    auxmol: gto.Mole,
    coeffs: np.ndarray,
    target: float,
    metric: Metric = "coulomb",
    *,
    lattice: np.ndarray | None = None,
) -> np.ndarray:
    """
    Coefficients moved by the smallest shift in ``metric`` to integrate to ``target``.

    :param coeffs: Shape (..., naux); every row is projected to ``target``.
    :param lattice: lattice vectors as rows (bohr) of a periodic system.
    :return: Same shape as ``coeffs``.
    """
    d = direction(auxmol, metric, lattice=lattice)
    return coeffs + (target - coeffs @ aux_integrals(auxmol))[..., None] * d
