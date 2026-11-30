"""Fail when FP64 instructions appear in GX device code outside the kernels that are FP64 by design.

GX keeps all device state in fp32, but a double literal, a `double` parameter, `pow(float, int)` or a double math
call silently puts FP64 instructions into a kernel; on GeForce/RTX PRO/B300 parts FP64 runs at 1/53-1/64 of the FP32
rate, so one such slip can make a bandwidth-bound kernel FP64-issue-bound (audit 2026-10-20, sections 2 and 5.2).

What is checked: the SASS that will actually run. The device ELF images are extracted from the built binary
(`cuobjdump -xelf all`) and disassembled with `nvdisasm -c`, which, unlike `cuobjdump -sass`, resolves call targets
(`CALL.ABS.NOINC (__internal_accurate_pow)`). Every function is charged with its own FP64 instructions and with every
FP64 subroutine it reaches through calls, so an inlined helper and a called double-precision math routine are both
caught. A function violates the guard when it executes FP64 and its allowlist entry (below) does not cover all of it.

Usage:
  python3 -I fp64_sass_guard.py <gx binary | .o | .a> [--census] [--json OUT]
    --census   print every function that executes FP64 (allowed or not), not just the violations
    --json     write the per-function census to OUT
Exit status: 0 clean, 1 violations, 2 usage error or any failure to complete the check (a missing tool, no device
code, a disassembly that yields no functions or no instructions, or any unexpected error). Needs cuobjdump and nvdisasm (PATH, $CUDA_HOME/bin or
/usr/local/cuda/bin) and cu++filt. No GPU is needed.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

# FP64 instructions, from the instruction-set tables of NVIDIA's CUDA Binary Utilities documentation: the FP64 class
# (DADD, DFMA, DMMA, DMUL, DSETP; DSET and DMNMX on older architectures), the conversions F2F, F2I, I2F and FRND
# (round to integer) whenever a type modifier is F64 (e.g. F2F.F32.F64, I2F.F64.S64, FRND.F64.FLOOR), and the
# MUFU double reciprocal / reciprocal-square-root seeds.
FP64_ARITHMETIC = frozenset({"DADD", "DFMA", "DMMA", "DMUL", "DSETP", "DSET", "DMNMX"})
FP64_IF_F64_MODIFIER = frozenset({"F2F", "F2I", "I2F", "FRND"})
FP64_MUFU = frozenset({"RCP64H", "RSQ64H"})


def is_fp64(opcode: str) -> bool:
    base, *modifiers = opcode.split(".")
    return (base in FP64_ARITHMETIC or (base in FP64_IF_F64_MODIFIER and "F64" in modifiers)
            or (base == "MUFU" and bool(modifiers) and modifiers[0] in FP64_MUFU))
# Opcode used by a kernel that only converts a double input to float (the conversion and its range check).
CONVERT_ONLY = frozenset({"F2F.F32.F64", "DSETP.GEU.AND"})

# Allowlist: demangled base name (regex, full match) -> (allowed FP64 opcodes or None for any, reason).
# Keep it to code that is FP64 by design; anything else must be fixed in the source.
ALLOWLIST = {
    r"kxstar_phase_shift|init_kxstar_kxbar_phasefac": (
        None, "ExB flow shear: kx* = kx - t g_exb ky is accumulated in double on purpose (Grids::kxstar)"),
    r"ikxstar_kernel|i_kxstar|iKx_ntft_exb|geo_shift|geo_shift_ntft|fused_kxstar_to_float": (
        CONVERT_ONLY, "reads the double kx* and converts it to float once per element"),
    r"castDoubleToFloat": (CONVERT_ONLY, "converts a double array to float by definition"),
    r"J0fToGrid|J0phiAndBparToGrid": (
        frozenset({"I2F.F64.S64", "DMUL", "F2F.F32.F64", "DSETP.GEU.AND"}),
        "CUDA libm j0f/j1f: Payne-Hanek trig argument reduction for |x| > 105615, never reached by physical "
        "arguments (audit A-H3); the rest of the kernel must stay FP64-free"),
    r"init_m0": (None, "non-twisting flux tube setup, once per run: the integer shift m0 = round(...) is decided "
                       "in double so that it cannot flip relative to the reference implementation"),
    r"(?:void )?step_dt_kernel|linear_dt_terms_kernel": (
        None, "the adaptive dt of an RK3/RK4 step and the linear operator's dt-derived floats, one thread per step or "
              "rhs call: the host's double formulas bit for bit (B6 part 2b, include/step_dt.h)"),
    r"(?:void )?reduction_stage_f64": (
        frozenset({"DADD"}), "Reduction<double>::Sum's tree additions (src/reductions.cu); no GX caller instantiates "
                             "Reduction<double>, and its Max compares bit patterns (no FP64 instruction)"),
    # The second and later objects' copies of CUDA's double division: nvdisasm names a copy's call target one suffix
    # below its section (`CALL.ABS.NOINC (__cuda_sm20_div_rn_f64_full__4)` into `.text.__cuda_sm20_div_rn_f64_full__5`),
    # so the rule above that passes a subroutine through its callers cannot find them. A kernel outside this list that
    # divides in double still fails on its own inline part of the division (DFMA, MUFU.RCP64H).
    r"__cuda_sm20_div_rn_f64_full__\d+|__cuda_sm20_dblrcp_rn_slowpath_v3__\d+": (
        None, "CUDA's double division (suffixed copies; see the comment above)"),
}

LINE_INSN = re.compile(r"^\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z0-9_]+(?:\.[A-Z0-9_]+)*)\b(.*)$")
CALL_TARGET = re.compile(r"`\(([^)]+)\)")
SECTION = re.compile(r"^\.text\.(\S+):$")


class ToolError(Exception):
    """A CUDA binary tool is missing or the input has no device code (exit status 2)."""


def tool(name: str) -> str:
    for candidate in (shutil.which(name), Path(os.environ.get("CUDA_HOME", "/nonexistent")) / "bin" / name,
                      Path("/usr/local/cuda/bin") / name):
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise ToolError(f"{name} not found (PATH, $CUDA_HOME/bin, /usr/local/cuda/bin)")


def demangle(names: list) -> dict:
    out = subprocess.run([tool("cu++filt")], input="\n".join(names) + "\n", capture_output=True, text=True,
                         check=True).stdout
    return dict(zip(names, out.splitlines()))


def disassemble(binary: Path) -> str:
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([tool("cuobjdump"), "-xelf", "all", str(binary.resolve())], cwd=work, check=True,
                       capture_output=True)
        cubins = sorted(Path(work).glob("*.cubin"))
        if not cubins:
            raise ToolError(f"no device ELF in {binary}")
        return "\n".join(subprocess.run([tool("nvdisasm"), "-c", str(c)], check=True, capture_output=True,
                                        text=True).stdout for c in cubins)


def parse(listing: str) -> dict:
    """Mangled function name -> {"fp64": Counter of FP64 opcodes, "calls": set of callee names}."""
    funcs, current = {}, None
    for line in listing.splitlines():
        section = SECTION.match(line)
        if section:
            current = funcs.setdefault(section.group(1), {"fp64": Counter(), "calls": set(), "instructions": 0})
            continue
        insn = LINE_INSN.match(line) if current is not None else None
        if not insn:
            continue
        opcode, operands = insn.groups()
        current["instructions"] += 1
        if is_fp64(opcode):
            current["fp64"][opcode] += 1
        if opcode.startswith("CALL"):
            current["calls"].update(CALL_TARGET.findall(operands))
    return funcs


def reachable_fp64(funcs: dict) -> dict:
    """Function -> Counter of FP64 opcodes it executes, own plus every function reachable through calls."""
    total = {}
    for root in funcs:
        seen, stack, acc = {root}, [root], Counter()
        while stack:
            name = stack.pop()
            acc.update(funcs[name]["fp64"])
            for callee in funcs[name]["calls"]:
                if callee in funcs and callee not in seen:
                    seen.add(callee)
                    stack.append(callee)
        total[root] = acc
    return total


def allowed(base: str, opcodes: Counter):
    for pattern, (ops, reason) in ALLOWLIST.items():
        if re.fullmatch(pattern, base):
            return (ops is None or set(opcodes) <= ops), reason
    return False, None


def callers_of(funcs: dict) -> dict:
    callers = {name: set() for name in funcs}
    for name, info in funcs.items():
        for callee in info["calls"]:
            if callee in callers:
                callers[callee].add(name)
    return callers


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("binary", type=Path, help="built gx binary (or a .o / .a with device code)")
    parser.add_argument("--census", action="store_true", help="print every function that executes FP64")
    parser.add_argument("--json", type=Path, metavar="OUT", help="write the per-function census to OUT")
    args = parser.parse_args(argv)  # usage errors exit 2
    binary, census, json_out = args.binary, args.census, args.json
    funcs = parse(disassemble(binary))
    if not funcs or sum(f["instructions"] for f in funcs.values()) == 0:
        raise ToolError(f"no device functions or no SASS instructions parsed from {binary}")
    total = reachable_fp64(funcs)
    names = demangle(sorted(funcs))
    verdict = {}
    for mangled in funcs:
        base = names[mangled].split("(")[0].split("<")[0].split("::")[-1].strip()
        verdict[mangled] = allowed(base, total[mangled]) if total[mangled] else (True, None)
    # A subroutine (e.g. CUDA's double pow or division) is charged to its callers: it passes when every caller does.
    callers = callers_of(funcs)
    changed = True
    while changed:
        changed = False
        for mangled, ok_reason in verdict.items():
            if not ok_reason[0] and callers[mangled] and all(verdict[c][0] for c in callers[mangled]):
                verdict[mangled] = (True, "called only from allowlisted functions: " + ", ".join(
                    sorted(names[c].split("(")[0] for c in callers[mangled])))
                changed = True
    rows, violations = [], 0
    for mangled in sorted(funcs, key=lambda m: (-sum(total[m].values()), names[m])):
        if not total[mangled]:
            continue
        pretty = names[mangled]
        ok, reason = verdict[mangled]
        fp64_callees = sorted(c for c in funcs[mangled]["calls"] if c in total and total[c])
        rows.append({"function": pretty, "mangled": mangled, "own_fp64": sum(funcs[mangled]["fp64"].values()),
                     "reachable_fp64": sum(total[mangled].values()), "opcodes": dict(total[mangled].most_common()),
                     "fp64_callees": fp64_callees, "allowed": ok, "reason": reason})
        violations += not ok
    print(f"# FP64 SASS guard: {binary} ({len(funcs)} device functions, {len(rows)} execute FP64, "
          f"{violations} violations)")
    for row in rows:
        if census or not row["allowed"]:
            tag = "ok  " if row["allowed"] else "FAIL"
            top = ", ".join(f"{k} {v}" for k, v in list(row["opcodes"].items())[:6])
            calls = f" calls {','.join(row['fp64_callees'])}" if row["fp64_callees"] else ""
            print(f"{tag} {row['reachable_fp64']:5d} (own {row['own_fp64']:4d}) {row['function']} | {top}{calls}"
                  + (f" | allowlisted: {row['reason']}" if row["allowed"] else ""))
    if json_out:
        json_out.write_text(json.dumps({"binary": str(binary), "functions": len(funcs), "rows": rows}, indent=1) + "\n")
    return 1 if violations else 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except Exception as err:  # exit 1 means violations only; any failure to check is 2
        print(f"fp64_sass_guard: {type(err).__name__}: {err}", file=sys.stderr)
        sys.exit(2)
