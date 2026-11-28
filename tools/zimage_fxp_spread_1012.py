# 2026-10-12: zimage_fxp_1012.py showed the two TRUNC=4 runs differing (max|d| 1.15e-2) while the two TRUNC=2 runs were
# identical. HTP0 is not bit-deterministic in general (house rule: N >= 3) - is it the fixed-point path that spreads?
# Two more of each, alternating, on the same keep folder; every pair compared.
#   python zimage_fxp_spread_1012.py
import ctypes
import itertools

import numpy as np

import zimage_fa_ref_1009 as z


def main():
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFC)
    kd = z.OUT / "keep"
    t2 = {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "2"}
    t4 = {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "4"}
    lats = {}
    for tag, e in (("sp_t4c", t4), ("sp_t2c", t2), ("sp_t4d", t4), ("sp_t2d", t2)):
        lats[tag] = z.dit(kd, tag, e)
    for name in ("fx_t2", "fx_t2b", "fx_t4", "fx_t4b"):
        p = z.OUT / ("wd_" + name) / "lat_out.f32"
        if p.exists():
            lats[name] = np.fromfile(p, np.float32)
    for grp in ("t2", "t4"):
        tags = [t for t in lats if t.endswith(grp) or ("_" + grp) in t]
        for a, b in itertools.combinations(sorted(tags), 2):
            print("%-7s vs %-7s max|d| %.3e" % (a, b, float(np.abs(lats[a] - lats[b]).max())))
    for t in ("sp_t2c", "sp_t2d", "sp_t4c", "sp_t4d"):
        z.shutil.rmtree(z.OUT / ("wd_" + t), ignore_errors=True)


if __name__ == "__main__":
    main()
