#!/usr/bin/env python3
"""Expected tables of unit_tests/src/test_laguerre_transform.cu (nlaguerre = 9), and a check of that file.

GX's LaguerreTransform (src/laguerre_transform.cu) uses J Gauss-Laguerre nodes x_j with weights w_j normalised to sum
1, and stores, for ell = 0..L-1 (L = nlaguerre):
  toGrid[ell + L*j]     = (-1)^ell L_ell(x_j)
  toSpectral[j + J*ell] = (-1)^ell L_ell(x_j) w_j
  roots[j]              = x_j
J = grids->Nj = max(1, (3*nlaguerre - 1)/2) (src/grids.cu), the fewest nodes that integrate a product of three
Laguerre polynomials of degree L - 1 exactly (2 J - 1 >= 3 (L - 1)): 13 for nlaguerre 9 (it was 12 before, which is
not exact for odd nlaguerre).

Usage (needs numpy):
  python3 unit_tests/gen_laguerre_tables.py            print the tables as C initialisers
  python3 unit_tests/gen_laguerre_tables.py --check unit_tests/src/test_laguerre_transform.cu
      exit 1 unless (a) the file's node count J integrates every triple product L_a L_b L_c (a, b, c < L) like a
      40-node rule, to 1e-10 of the largest (J = 12 misses by 4.7e-3, J = 13 agrees to 9e-14), and (b) its three
      tables equal this script's tables for that J to 1e-7 relative (the file prints 9 significant digits; GX's
      test compares at 1e-4), and (c) that J is GX's Nj: src/grids.cu still initialises Nj with NJ_INITIALISER,
      the formula this script uses (GX's test loops over grids->Nj rows of the fixed-size tables).
"""
import re
import sys
from pathlib import Path

import numpy as np
from numpy.polynomial import laguerre as lag

NL = 9
GRIDS_CU = Path(__file__).resolve().parents[1] / "src" / "grids.cu"
NJ_INITIALISER = re.compile(r"Nj\s*\(\s*max\(1,\s*\(3\s*\*\s*pars->nl_in\s*-\s*1\)\s*/\s*2\)\s*\)")


def grids_nj(nl):
    """Grids::Nj for nlaguerre = nl, the formula of NJ_INITIALISER."""
    return max(1, (3 * nl - 1) // 2)
TABLES = ("toGrid_correct", "toSpectral_correct", "roots_correct")


def nodes(nj):
    x, w = lag.laggauss(nj)
    return x, w / w.sum()


def tables(nl, nj):
    x, w = nodes(nj)
    signed = np.array([(-1.0) ** ell * lag.lagval(x, np.eye(nl)[ell]) for ell in range(nl)])  # [ell, j]
    return {"toGrid_correct": signed.T.ravel(), "toSpectral_correct": (signed * w).ravel(), "roots_correct": x}


def triple_products(nl, nj):
    x, w = nodes(nj)
    poly = np.array([lag.lagval(x, np.eye(nl)[ell]) for ell in range(nl)])
    return np.einsum("j,aj,bj,cj->abc", w, poly, poly, poly)


def file_tables(path):
    src = open(path).read()
    out = {}
    for name in TABLES:
        body = re.search(name + r"\[\d+\]\s*=\s*\{(.*?)\}", src, re.S).group(1)
        out[name] = np.array([float(t) for t in re.split(r"[,\s]+", body.strip()) if t])
    return out


def check(path):
    stored = file_tables(path)
    nj = len(stored["roots_correct"])
    formula_unchanged = bool(NJ_INITIALISER.search(GRIDS_CU.read_text()))
    ok = formula_unchanged and nj == grids_nj(NL)
    print(f"{'ok  ' if ok else 'FAIL'} J = {nj}, GX's Nj = {grids_nj(NL)}, src/grids.cu Nj formula unchanged: "
          f"{formula_unchanged} (if it changed, update NJ_INITIALISER and grids_nj and regenerate the tables)")
    exact = triple_products(NL, 40)
    quadrature_err = float(np.max(np.abs(triple_products(NL, nj) - exact)) / np.max(np.abs(exact)))
    ok &= quadrature_err < 1e-10
    print(f"{'ok  ' if quadrature_err < 1e-10 else 'FAIL'} J = {nj}: triple products vs the 40-node rule, "
          f"max rel err {quadrature_err:.2e} "
          "(required < 1e-10)")
    expected = tables(NL, nj)
    for name in TABLES:
        same_size = stored[name].size == expected[name].size
        err = float(np.max(np.abs(stored[name] / expected[name] - 1))) if same_size else np.inf
        ok &= err < 1e-7
        print(f"{'ok  ' if err < 1e-7 else 'FAIL'} {name}[{stored[name].size}] vs generated, max rel diff {err:.2e} "
              "(required < 1e-7)")
    return ok


def c_block(vals, per_line):
    rows = (", ".join("%.8e" % v for v in vals[i:i + per_line]) for i in range(0, len(vals), per_line))
    return ",\n".join("    " + row for row in rows)


def main(argv):
    if argv[:1] == ["--check"]:
        return 0 if check(argv[1]) else 1
    nj = grids_nj(NL)
    t = tables(NL, nj)
    print("// nlaguerre %d, J = grids->Nj = %d" % (NL, nj))
    print("  float toGrid_correct[%d] = {\n%s\n  };" % (NL * nj, c_block(t["toGrid_correct"], NL)))
    print("  float toSpectral_correct[%d] = {\n%s\n  };" % (NL * nj, c_block(t["toSpectral_correct"], nj)))
    print("  float roots_correct[%d] = {\n%s\n  };" % (nj, c_block(t["roots_correct"], 7)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
