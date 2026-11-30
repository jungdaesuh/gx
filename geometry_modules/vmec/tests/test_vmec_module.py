#!/usr/bin/env python3
"""Regression tests of the C++ VMEC geometry module (geometry_modules/vmec), CPU only.

Build the module and run every test from the GX directory:
    make GK_SYSTEM=<system> geometry_modules/vmec/convert_VMEC_to_GX
    python3 geometry_modules/vmec/tests/test_vmec_module.py geometry_modules/vmec/convert_VMEC_to_GX
Name tests after the binary to run only those. Each test runs the module in a temporary directory on the W7-X
equilibria shipped with GX (benchmarks/nonlinear/w7x/wout_w7x.nc, iota B^zeta > 0, and
geometry_modules/vmec/equilibria/wout_w7x_standardConfig.nc, iota B^zeta < 0) and prints one line per check.
Exit status 1 if any test fails. Needs numpy, scipy and netCDF4 (GX's Python requirements).
"""
import operator
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import netCDF4
import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

GX = Path(__file__).resolve().parents[3]
WOUT_W7X = GX / "benchmarks/nonlinear/w7x/wout_w7x.nc"
WOUT_STD = GX / "geometry_modules/vmec/equilibria/wout_w7x_standardConfig.nc"
ARRAYS = ["bmag", "gradpar", "grho", "gds2", "gds21", "gds22", "gbdrift", "gbdrift0", "cvdrift", "cvdrift0", "bgrad"]
S_SURFACE = 0.64
INPUT = """[Dimensions]
 ntheta = {ntheta}
 nperiod = 1
[Domain]
 y0 = 21.0
 boundary = "{boundary}"
[Geometry]
 geo_option = "vmec_c"
 vmec_file = "{wout}"
 alpha = {alpha}
 desired_normalized_toroidal_flux = {s}
"""
CUTS = {"aspect": "fix aspect", "gds21": "exact periodic", "gbdrift0": "continuous drifts"}


def start_module(binary, rundir, wout, ntheta, boundary, alpha, npol_min=None, torflux=S_SURFACE, surface_option=None):
    """Runs the module in a new directory; returns the finished process."""
    rundir.mkdir(parents=True)
    (rundir / wout.name).symlink_to(wout)
    text = INPUT.format(ntheta=ntheta, boundary=boundary, wout=wout.name, alpha=alpha, s=torflux)
    text += f" npol_min = {npol_min}\n" if npol_min else ""
    text += f" vmec_surface_option = {surface_option}\n" if surface_option is not None else ""
    (rundir / "t.ing").write_text(text)
    return subprocess.run([binary, "t"], cwd=rundir, capture_output=True, text=True)


def run_module(binary, rundir, wout, ntheta, boundary, alpha, npol_min=None, torflux=S_SURFACE):
    """Runs the module in a new directory; returns (every nc variable as a float array, eik lines, stdout)."""
    proc = start_module(binary, rundir, wout, ntheta, boundary, alpha, npol_min, torflux)
    if proc.returncode != 0:
        raise RuntimeError(f"module exited with status {proc.returncode}: {(proc.stdout + proc.stderr)[-400:]}")
    (nc,) = rundir.glob("*_geo.nc")
    (eik,) = rundir.glob("*.eik.out")
    with netCDF4.Dataset(nc) as d:
        geo = {name: np.asarray(d[name][...], dtype=float) for name in d.variables}
    return geo, eik.read_text().splitlines(), proc.stdout


RELATIONS = {"<": operator.lt, "<=": operator.le, ">": operator.gt}


def check(label, value, relation, bound):
    ok = bool(RELATIONS[relation](value, bound))
    print(f"  {'ok  ' if ok else 'FAIL'} {label}: {value:.3e} (required {relation} {bound:g})")
    return ok


def test_bgrad_sign(binary, workdir):
    """Patches 01 and 16: the module's analytic bgrad is GX's gradpar dln(B)/dz, sign included, in the nc file and in
    the eik file's 'bgrad tgrid' block. Oracle: GX's z increases with gradpar > 0, so the integral of bgrad/gradpar
    over z (Simpson) must equal ln B(z) - ln B(z0). Tolerance 5e-3 of the ln B range: the quadrature error at ntheta
    384 is 5.2e-4 (standardConfig) and 1.9e-5 (wout_w7x); a reversed sign gives 1.4. The eik block is written with
    10 significant digits, hence 1e-9 against the nc values."""
    ok = True
    for wout in (WOUT_W7X, WOUT_STD):
        geo, eik, _ = run_module(binary, workdir / wout.stem, wout, 384, "fix aspect", 0.0)
        z, lnb, gradpar, bgrad = geo["theta"], np.log(geo["bmag"]), geo["gradpar"], geo["bgrad"]
        ok &= check(f"{wout.name}: min(gradpar, dz)", min(gradpar.min(), np.diff(z).min()), ">", 0.0)
        integral = cumulative_simpson(bgrad / gradpar, x=z, initial=0.0)
        ref = lnb - lnb[0]
        ok &= check(f"{wout.name}: max|int bgrad/gradpar dz - (ln B - ln B0)| / range(ln B)",
                    np.max(np.abs(integral - ref)) / np.ptp(lnb), "<", 5e-3)
        nrows = int(eik[1].split()[2]) + 1
        start = eik.index("bgrad tgrid") + 1
        block = np.array([[float(t) for t in line.split()] for line in eik[start:start + nrows]])
        gbstart = next(i for i, line in enumerate(eik) if line.split()[:1] == ["gbdrift"]) + 1
        tgrid = np.array([float(line.split()[3]) for line in eik[gbstart:gbstart + nrows]])
        ok &= check(f"{wout.name}: eik bgrad block vs nc bgrad, max rel diff",
                    np.max(np.abs(block[:, 0] - bgrad)) / np.max(np.abs(bgrad)), "<", 1e-9)
        ok &= check(f"{wout.name}: eik bgrad block tgrid vs gbdrift block tgrid, max diff",
                    np.max(np.abs(block[:, 1] - tgrid)), "<", 1e-12)
    return ok


def test_eik_header_precision(binary, workdir):
    """Patch 16 (review H22): the eik header carries rmaj, shat, q, scale, R_geo and rhoc at full precision. GX's
    Eik_geo derives the twist-and-shift factor and x0 from them; shat written to 6 digits (3.5e-6 relative) moved x0.
    Oracle: each header value parses to exactly the double the module writes to the nc file (17 significant digits
    round-trip any double), tolerance 0."""
    geo, eik, _ = run_module(binary, workdir / "w7x", WOUT_W7X, 48, "fix aspect", 0.0, npol_min=1.1)
    header = dict(zip(eik[0].split(), eik[1].split()))
    nc_names = {"rmaj": "Rmaj", "shat": "shat", "q": "q", "scale": "scale", "R_geo": "R_geo", "rhoc": "rhoc"}
    ok = True
    for key, name in nc_names.items():
        ok &= check(f"{key} = {header[key]}: |eik - nc| / |nc|", abs(float(header[key]) - geo[name]) / abs(geo[name]),
                    "<=", 0.0)
    return ok


FINAL_GRID_LINE = "Final (unscaled) theta grid goes from ["


def end_violation(mode, geo):
    """How far the tube ends are from allowed end points of the boundary condition (0 when exact):
    fix aspect: J = 2 shat gds21/gds22 is -m at the left end and +m at the right end, m a nonzero integer;
    exact periodic: gds21 = 0 at both ends; continuous drifts: gbdrift0 = 0 at both ends (relative to max |array|)."""
    if mode == "aspect":
        j = 2 * geo["shat"] * geo["gds21"] / geo["gds22"]
        m = round(j[-1])
        return max(abs(j[-1] - m), abs(j[0] + m)) if m != 0 else np.inf
    return max(abs(geo[mode][0]), abs(geo[mode][-1])) / np.max(np.abs(geo[mode]))


def test_cut_ends(binary, workdir):
    """Patches 15 and 16: where the module cuts the flux tube does not depend on ntheta, both ends are exact allowed
    end points, and npol_min is honoured. On W7-X, cut modes x alpha {0, 0.3} x ntheta {32, 48, 96}:
      ends     end_violation at every ntheta, tolerance 1e-10 (the cut is located by Brent to 1e-14 on the Fourier
               representation; measured <= 4e-14; before 16 it was 0.2 at alpha 0 and 2.6 at alpha 0.3);
      scale    the tube length at ntheta 32 and 48 against ntheta 96, relative, tolerance 1e-12 (the candidate
               crossings are sampled at a spacing independent of ntheta; stock picked a crossing at 2.52 instead of
               3.00 for some ntheta);
      arrays   every array at ntheta 48 against ntheta 96 at the common points, relative to max |array|, tolerance
               1e-10 (each point is evaluated exactly; measured 0; before 16 up to 1.2e-1 from double interpolation).
    With npol_min 1.1 at alpha 0.3 (ntheta 48), both ends must lie beyond 1.1 pi and be allowed."""
    ok = True
    for alpha in (0.0, 0.3):
        for mode, boundary in CUTS.items():
            runs = {nt: run_module(binary, workdir / f"a{alpha}_{mode}_nt{nt}", WOUT_W7X, nt, boundary, alpha)[0]
                    for nt in (32, 48, 96)}
            label = f"alpha {alpha} {boundary}"
            ok &= check(f"{label}: max end violation over ntheta",
                        max(end_violation(mode, g) for g in runs.values()), "<", 1e-10)
            ok &= check(f"{label}: max |scale(nt) / scale(96) - 1|, nt 32 and 48",
                        max(abs(runs[nt]["scale"] / runs[96]["scale"] - 1) for nt in (32, 48)), "<", 1e-12)
            ok &= check(f"{label}: max |a(48) - a(96)| / max|a(96)| at common points",
                        max(np.max(np.abs(runs[48][a] - runs[96][a][::2])) / np.max(np.abs(runs[96][a]))
                            for a in ARRAYS), "<", 1e-10)
    for mode, boundary in CUTS.items():
        geo, _, log = run_module(binary, workdir / f"npolmin_{mode}", WOUT_W7X, 48, boundary, 0.3, npol_min=1.1)
        left, right = (float(v) for v in log.split(FINAL_GRID_LINE)[1].split("]")[0].split(","))
        ok &= check(f"npol_min 1.1, alpha 0.3, {boundary}: ends [{left}, {right}], min(-left, right) / pi",
                    min(-left, right) / np.pi, ">", 1.1)
        ok &= check(f"npol_min 1.1, alpha 0.3, {boundary}: end violation", end_violation(mode, geo), "<", 1e-10)
    return ok


REF_ALPHA, REF_NTHETA = 0.3, 48  # the field line and resolution of the tests that use SurfaceReference
# asymmetric family -> (its symmetric counterpart, amplitude factor); a different factor per family, so a family
# evaluated with the wrong parity, or counted twice, changes the result
LASYM_FAMILIES = {"rmns": ("rmnc", 2.0e-3), "zmnc": ("zmns", -1.5e-3), "lmnc": ("lmns", 3.0e-3),
                  "bmns": ("bmnc", 2.5e-3), "gmns": ("gmnc", -2.0e-3), "bsupumns": ("bsupumnc", 1.0e-3),
                  "bsupvmns": ("bsupvmnc", 1.2e-3), "bsubumns": ("bsubumnc", -1.1e-3),
                  "bsubvmns": ("bsubvmnc", 0.9e-3), "bsubsmnc": ("bsubsmns", 1.7e-3)}


def make_lasym_wout(path):
    """W7-X with lasym = 1 and every asymmetric family VMEC writes set to a small multiple of its symmetric one."""
    path.write_bytes(WOUT_W7X.read_bytes())
    with netCDF4.Dataset(path, "a") as d:
        d["lasym__logical__"][...] = 1
        for name, (sym, factor) in LASYM_FAMILIES.items():
            d.createVariable(name, "f8", d[sym].dimensions)[:] = factor * np.asarray(d[sym][:])


class SurfaceReference:
    """Independent numpy evaluation of the module's coefficients on the surface s: linear radial interpolation between
    the two VMEC surfaces around s on each mesh (full mesh s_j = j/(ns-1), half mesh s_j = (j-1/2)/(ns-1); past the
    outermost pair it extrapolates from that pair), the module's finite differences, theta_vmec from stock's residual
    theta_vmec - theta_pest + sum (lmns sin + lmnc cos) = 0 (brentq), each family's Fourier sum with its own parity,
    and the module's metric formulas. parity="symmetric" gives the asymmetric families the symmetric parity (the
    module before 16); lmnc_twice=True also adds lmnc to the sine part of the theta_vmec solve (review H15). Both are
    negative controls."""

    def __init__(self, path, s=S_SURFACE, parity="correct", lmnc_twice=False):
        with netCDF4.Dataset(path) as d:
            g = {k: np.asarray(v[...], dtype=float) for k, v in d.variables.items() if v.dtype.kind in "fiu"}
        for name, (sym, _) in LASYM_FAMILIES.items():  # a stellarator-symmetric wout has no asymmetric families
            g.setdefault(name, np.zeros_like(g[sym]))
        ns = int(g["ns"])
        self.s = s
        ds = 1.0 / (ns - 1)
        f0 = min(int(np.floor(s * (ns - 1))), ns - 2)
        wf0 = f0 - s * (ns - 1) + 1
        h0 = min(max(int(np.floor(s * (ns - 1) + 0.5)), 2), ns - 2)
        wh0 = h0 - s * (ns - 1) + 0.5
        full, half = ((f0, wf0), (f0 + 1, 1 - wf0)), ((h0, wh0), (h0 + 1, 1 - wh0))

        def on(q, mesh):
            return sum(w * q[i] for i, w in mesh)

        def dhalf(q):  # d/ds of a half-mesh quantity, on the full mesh, ends extrapolated
            dq = np.zeros_like(q)
            dq[1:-1] = (q[2:] - q[1:-1]) / ds
            dq[0], dq[-1] = dq[1], dq[-2]
            return on(dq, full)

        def dfull(q):  # d/ds of a full-mesh quantity, on the half mesh
            dq = np.zeros_like(q)
            dq[1:] = (q[1:] - q[:-1]) / ds
            return on(dq, half)

        def radial_derivative(q):
            return np.concatenate([[0.0], np.diff(q) / ds])

        self.iota = on(g["iotas"], half)
        self.d_iota_ds = on(radial_derivative(g["iotaf"]), half)
        self.d_pressure_ds = on(radial_derivative(g["presf"]), half)
        self.shat = -2 * s / self.iota * self.d_iota_ds
        self.psi_edge = float(g["signgs"]) * g["phi"][-1] / (2 * np.pi)
        self.sign_psi = np.sign(g["phi"][-1])
        self.L = float(g["Aminor_p"])
        self.B_ref = abs(2 * self.psi_edge / self.L ** 2)
        self.xm, self.xn, self.xm_nyq, self.xn_nyq = g["xm"], g["xn"], g["xm_nyq"], g["xn_nyq"]

        def pair(c, s_):  # (cos part, sin part); "symmetric" puts both parts on the symmetric family's parity
            if parity == "correct":
                return c, s_
            return (c + s_, 0 * s_) if np.any(c) else (0 * c, c + s_)

        self.b = pair(on(g["bmnc"], half), on(g["bmns"], half))
        self.db = pair(dhalf(g["bmnc"]), dhalf(g["bmns"]))
        self.gs = pair(on(g["gmnc"], half), on(g["gmns"], half))
        self.bsupu = pair(on(g["bsupumnc"], half), on(g["bsupumns"], half))
        self.bsupv = pair(on(g["bsupvmnc"], half), on(g["bsupvmns"], half))
        self.bsubu = pair(on(g["bsubumnc"], half), on(g["bsubumns"], half))
        self.bsubv = pair(on(g["bsubvmnc"], half), on(g["bsubvmns"], half))
        bsubs = (on(g["bsubsmnc"], full), on(g["bsubsmns"], full))
        self.bsubs = bsubs if parity == "correct" else (0 * bsubs[0], bsubs[0] + bsubs[1])
        self.r = pair(on(g["rmnc"], full), on(g["rmns"], full))
        self.dr = pair(dfull(g["rmnc"]), dfull(g["rmns"]))
        sine_families = [(on(g["zmnc"], full), on(g["zmns"], full)), (dfull(g["zmnc"]), dfull(g["zmns"])),
                         (on(g["lmnc"], half), on(g["lmns"], half)), (dhalf(g["lmnc"]), dhalf(g["lmns"]))]
        if parity != "correct":
            sine_families = [(0 * c, c + s_) for c, s_ in sine_families]
        self.z, self.dz, self.lam, self.dlam = sine_families
        lmnc, lmns = on(g["lmnc"], half), on(g["lmns"], half)
        self.lam_solve = (lmnc, lmns + (lmnc if lmnc_twice else 0))

    def theta_vmec(self, theta_pest, zeta):
        c, s_ = self.lam_solve

        def residual(x):
            angle = self.xm * x - self.xn * zeta
            return x - theta_pest + np.sum(s_ * np.sin(angle) + c * np.cos(angle))

        return brentq(residual, theta_pest - 1, theta_pest + 1, xtol=1e-15, rtol=1e-15, maxiter=200)

    def coefficients(self, theta_pest):
        out = {k: [] for k in ARRAYS}
        for tp in theta_pest:
            zeta = (tp - REF_ALPHA) / self.iota
            tv = self.theta_vmec(tp, zeta)
            an, ann = self.xm_nyq * tv - self.xn_nyq * zeta, self.xm * tv - self.xn * zeta
            cn, sn, cc, sc = np.cos(an), np.sin(an), np.cos(ann), np.sin(ann)

            def val(h, c, s_):
                return np.sum(h[0] * c + h[1] * s_)

            def dang(h, c, s_):  # d/dangle per mode
                return h[1] * c - h[0] * s_

            B = val(self.b, cn, sn)
            dBt, dBz = np.sum(self.xm_nyq * dang(self.b, cn, sn)), -np.sum(self.xn_nyq * dang(self.b, cn, sn))
            dBs, sg = val(self.db, cn, sn), val(self.gs, cn, sn)
            Bu, Bv = val(self.bsupu, cn, sn), val(self.bsupv, cn, sn)
            Bsu, Bsv, Bss = val(self.bsubu, cn, sn), val(self.bsubv, cn, sn), val(self.bsubs, cn, sn)
            R = val(self.r, cc, sc)
            dRt, dRz = np.sum(self.xm * dang(self.r, cc, sc)), -np.sum(self.xn * dang(self.r, cc, sc))
            dRs = val(self.dr, cc, sc)
            dZt, dZz = np.sum(self.xm * dang(self.z, cc, sc)), -np.sum(self.xn * dang(self.z, cc, sc))
            dZs = val(self.dz, cc, sc)
            dLt, dLz = np.sum(self.xm * dang(self.lam, cc, sc)), -np.sum(self.xn * dang(self.lam, cc, sc))
            dLs = val(self.dlam, cc, sc)
            cz, sz = np.cos(zeta), np.sin(zeta)
            e_t, e_s = np.array([dRt * cz, dRt * sz, dZt]), np.array([dRs * cz, dRs * sz, dZs])
            e_z = np.array([dRz * cz - R * sz, dRz * sz + R * cz, dZz])
            grad_s, grad_t = np.cross(e_t, e_z) / sg, np.cross(e_z, e_s) / sg
            grad_z = np.array([-sz / R, cz / R, 0.0])
            grad_psi = grad_s * self.psi_edge
            sec = dLs - zeta * self.d_iota_ds  # zeta_center = 0
            grad_a = sec * grad_s + (1 + dLt) * grad_t + (-self.iota + dLz) * grad_z
            L, Bref, s, sh = self.L, self.B_ref, self.s, self.shat
            BxgsGa = (Bsv * (1 + dLt) - Bsu * (dLz - self.iota)) / sg
            BxgBGa = (Bss * dBt * (dLz - self.iota) + Bsu * dBz * sec + Bsv * dBs * (1 + dLt)
                      - Bsv * dBt * sec - Bsu * dBs * (dLz - self.iota) - Bss * dBz * (1 + dLt)) / sg
            gradpar = L * Bv * self.iota / B
            gb = self.sign_psi * 2 * Bref * L * L * np.sqrt(s) * BxgBGa / B ** 3
            gb0 = self.sign_psi * ((Bsu * dBz - Bsv * dBt) / sg) * (self.psi_edge * 2 * sh / (B ** 3 * np.sqrt(s)))
            mu0_dp_ds = 4e-7 * np.pi * self.d_pressure_ds
            cv = gb + self.sign_psi * 2 * Bref * L * L * np.sqrt(s) * mu0_dp_ds * BxgsGa / B ** 4
            vals = {"bmag": B / Bref, "gradpar": gradpar, "grho": np.linalg.norm(grad_psi) / (L * Bref * np.sqrt(s)),
                    "gds2": grad_a @ grad_a * L * L * s, "gds21": grad_a @ grad_psi * sh / Bref,
                    "gds22": grad_psi @ grad_psi * sh * sh / (L * L * Bref * Bref * s),
                    "gbdrift": gb, "gbdrift0": gb0, "cvdrift": cv, "cvdrift0": gb0,
                    "bgrad": np.sign(gradpar) * L * (Bu * dBt + Bv * dBz) / B ** 2}
            for k in ARRAYS:
                out[k].append(vals[k])
        return {k: np.array(v) for k, v in out.items()}

    def tube(self):
        """GX's 2 nzgrid + 1 equal-arc points on [-pi, pi]: Simpson integral of 1/|gradpar| on 8001 points, inverted
        by a cubic spline; gradpar = 2 pi / int dtheta/|gradpar|."""
        dense = np.linspace(-np.pi, np.pi, 8001)
        arc = cumulative_simpson(1 / np.abs(self.coefficients(dense)["gradpar"]), x=dense, initial=0.0)
        nz = REF_NTHETA // 2
        theta = CubicSpline(arc, dense)(arc[-1] * np.arange(2 * nz + 1) / (2 * nz))
        theta[0], theta[-1] = -np.pi, np.pi
        c = self.coefficients(theta)
        c["gradpar"] = np.full_like(theta, 2 * np.pi / arc[-1])
        return c


def max_rel_diff(arrays, reference):
    """max over ARRAYS of max |array - reference| / max |reference|"""
    return max(np.max(np.abs(arrays[k] - reference[k])) / np.max(np.abs(reference[k])) for k in ARRAYS)


def test_lasym_parity(binary, workdir):
    """Patch 16 (review H15): non-stellarator-symmetric (lasym) equilibria. A synthetic lasym wout (W7-X with every
    asymmetric family at 1e-3..3e-3 of its symmetric one) is run without a cut (alpha 0.3, ntheta 48). Every array
    must agree with SurfaceReference to 1e-8 of its maximum (measured 2.6e-12; the reference's equal-arc quadrature on
    8001 points limits it). The negative controls must differ by more than 1e-5 (measured 8.5e-3 for the symmetric
    parity, 9.6e-4 for lmnc counted twice), which shows that the oracle resolves both defects. The module before 16
    overran its Nyquist arrays on any lasym wout and crashed."""
    workdir.mkdir()
    wout = workdir / "wout_lasym.nc"
    make_lasym_wout(wout)
    geo = run_module(binary, workdir / "run", wout, REF_NTHETA, "linked", REF_ALPHA)[0]
    reference = SurfaceReference(wout).tube()
    ok = check("module vs numpy reference, max over arrays", max_rel_diff(geo, reference), "<", 1e-8)
    ok &= check("negative control, symmetric parity",
                max_rel_diff(SurfaceReference(wout, parity="symmetric").tube(), reference), ">", 1e-5)
    ok &= check("negative control, lmnc twice in the theta_vmec solve",
                max_rel_diff(SurfaceReference(wout, lmnc_twice=True).tube(), reference), ">", 1e-5)
    return ok


def test_edge_surface(binary, workdir):
    """Patch 16 (review K01): the radial interpolation at the plasma edge. At torflux 0.995 on wout_w7x (ns 99) the full
    mesh interpolates between its two outermost nodes (s 0.9898 and 1, weight 0.49 on the inner one), and the half mesh,
    past its outermost node (0.9949), extrapolates from its outermost pair; the module must agree with SurfaceReference
    to 1e-8 of each array's maximum, as at 0.64.
    The module before the fix took the full-mesh index floor(s ns) = 98, read one radial row past its arrays and
    returned arrays off by up to 4.9 of their maximum."""
    geo = run_module(binary, workdir / "run", WOUT_W7X, REF_NTHETA, "linked", REF_ALPHA, torflux=0.995)[0]
    reference = SurfaceReference(WOUT_W7X, s=0.995).tube()
    return check("module vs numpy reference at torflux 0.995, max over arrays", max_rel_diff(geo, reference), "<", 1e-8)


TORFLUX_ERROR = "must be in [0, 1]"


def test_torflux_range(binary, workdir):
    """Review round 4 (C1): a torflux outside [0, 1], or NaN, stops the module with exit status 1 and the range
    message for every vmec_surface_option. Before the fix only option 0 was checked: options 1 and 2 snapped the
    request to a grid node first, so on wout_w7x (ns 99) 1.2 ran at s = 0.9949 (option 1) or 1 (option 2), and NaN
    (every distance comparison false) at node 0, s = 0.0051 or 0. Positive control: torflux 0.64 runs with each
    option."""
    ok = True
    for option in (0, 1, 2):
        for torflux in (float("nan"), 1.2, -0.1):
            proc = start_module(binary, workdir / f"opt{option}_{torflux}", WOUT_W7X, REF_NTHETA, "linked", REF_ALPHA,
                                torflux=torflux, surface_option=option)
            stopped = proc.returncode == 1 and TORFLUX_ERROR in proc.stdout
            print(f"  {'ok  ' if stopped else 'FAIL'} vmec_surface_option {option}, torflux {torflux}: exit status "
                  f"{proc.returncode}, range message {'printed' if TORFLUX_ERROR in proc.stdout else 'missing'} "
                  f"(required 1, printed)")
            ok &= stopped
        proc = start_module(binary, workdir / f"opt{option}_valid", WOUT_W7X, REF_NTHETA, "linked", REF_ALPHA,
                            surface_option=option)
        print(f"  {'ok  ' if proc.returncode == 0 else 'FAIL'} vmec_surface_option {option}, torflux {S_SURFACE}: "
              f"exit status {proc.returncode} (required 0)")
        ok &= proc.returncode == 0
    return ok


TESTS = {"bgrad_sign": test_bgrad_sign, "eik_header_precision": test_eik_header_precision,
         "cut_ends": test_cut_ends, "lasym_parity": test_lasym_parity, "edge_surface": test_edge_surface,
         "torflux_range": test_torflux_range}


def main(binary, names):
    binary = str(Path(binary).resolve())
    failed = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in names or TESTS:
            print(f"{name}:")
            try:
                passed = TESTS[name](binary, Path(tmp) / name)
            except Exception:  # a module crash or a missing output variable fails this test, not the run
                traceback.print_exc(limit=1, file=sys.stdout)
                passed = False
            print(f"{'PASS' if passed else 'FAIL'} {name}")
            if not passed:
                failed.append(name)
    print(f"{len(names or TESTS) - len(failed)} passed, {len(failed)} failed {failed if failed else ''}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
