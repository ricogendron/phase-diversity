#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Check that the 'eigen' modal basis is reproducible.

Circular pupil of 40x40 pixels (1184 phase points), Jmax = 30, 54 and 55:
  (a) canonical_eigenvectors() applied to the output of eigsh() for 6
      different random starting vectors (this mimics other machines) gives
      the same basis,
  (b) two calls to make_modal_basis() give the same basis,
  (c) the eigenvalues and the spanned subspace are the same as with the old
      computation, without canonicalisation (eigsh with no starting vector).
      When Jmax cuts a pair of degenerate modes, the old computation picked
      a random mode in the pair (it changes from one call to the next): the
      subspaces are then compared without this last mode.

Only needs numpy and scipy. Run from the root of the repository:
    python test/test_reproducible_basis.py
"""
import os
import sys
import numpy as np
from scipy.sparse.linalg import eigsh

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import diversity as div

TOL_BASIS = 1e-9     # max difference between two bases
TOL_PROJ = 1e-8      # max difference between two projectors B B^T
TOL_EIG = 1e-10      # max relative difference between eigenvalues


def disk_pupil(n=40):
    y, x = np.mgrid[-1:1:n*1j, -1:1:n*1j]
    m = (x**2 + y**2) < 1
    x, y = x[m], y[m]
    defoc = 2*(x**2 + y**2) - 1
    return x, y, defoc


def distance_matrix(x, y):
    # same matrix as in make_modal_basis()
    mat = ((x[:,None]-x[None,:])**2 + (y[:,None]-y[None,:])**2)**(5/6)
    nphi = x.size
    P = np.eye(nphi) - np.ones((nphi,nphi))/nphi
    return P @ mat @ P


def old_make_modal_basis(x, y, defoc, Jmax):
    # make_modal_basis() as it was before canonicalisation
    s_eig, B = eigsh(distance_matrix(x, y), k=Jmax)
    return s_eig, div.orthogonalize_basis_wrt_tiptiltdefoc(x, y, defoc, B)


def proj(B):
    return B @ B.T


x, y, defoc = disk_pupil()
mat = distance_matrix(x, y)
nphi = x.size
print(f'Circular pupil 40x40, nphi = {nphi}')
failures = []
for Jmax in (30, 54, 55):
    print(f'---- Jmax = {Jmax}')
    k = Jmax + 2

    # (a) independence wrt the starting vector of eigsh
    bases = []
    for seed in range(1, 7):
        v0 = np.random.default_rng(seed).standard_normal(nphi)
        s_eig, B = eigsh(mat, k=k, v0=v0)
        bases.append(div.canonical_eigenvectors(s_eig, B)[:,:Jmax])
    diff = [np.abs(b - bases[0]).max(axis=0) for b in bases[1:]]
    ndiff = max(np.sum(d > TOL_BASIS) for d in diff)
    maxdiff = max(d.max() for d in diff)
    print(f'(a) 6 starting vectors   : {ndiff} mode(s) differ, max difference {maxdiff:.1e}')
    if maxdiff > TOL_BASIS:
        failures.append(f'(a) Jmax={Jmax}')

    # (b) two calls to make_modal_basis
    B1 = div.make_modal_basis(x, y, defoc, Jmax)
    B2 = div.make_modal_basis(x, y, defoc, Jmax)
    d = np.abs(B1 - B2).max(axis=0)
    print(f'(b) 2 calls              : {np.sum(d > TOL_BASIS)} mode(s) differ, max difference {d.max():.1e}')
    if d.max() > TOL_BASIS:
        failures.append(f'(b) Jmax={Jmax}')

    # (c) same eigenvalues and same subspace as the old computation
    s_old, B_old = old_make_modal_basis(x, y, defoc, Jmax)
    s_new = eigsh(mat, k=k, v0=np.random.default_rng(0).standard_normal(nphi))[0]
    deig = np.abs(s_old - s_new[:Jmax]).max() / np.abs(s_old).max()
    cut_pair = np.abs(s_new[Jmax] - s_new[Jmax-1]) <= 1e-6 * np.abs(s_new[Jmax-1])
    nkeep = Jmax-1 if cut_pair else Jmax
    dproj = np.abs(proj(B_old[:,:nkeep]) - proj(B1[:,:nkeep])).max()
    note = f' (Jmax cuts a degenerate pair: compared on the first {nkeep} modes)' if cut_pair else ''
    print(f'(c) vs old computation   : eigenvalues {deig:.1e}, projectors {dproj:.1e}{note}')
    if deig > TOL_EIG or dproj > TOL_PROJ:
        failures.append(f'(c) Jmax={Jmax}')

if failures:
    print('FAILED:', ', '.join(failures))
    sys.exit(1)
print('OK: the eigen basis is reproducible.')
