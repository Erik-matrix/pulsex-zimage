# 2026-10-10 ("run point 1 and 2"): the 14-op flash-softmax exp2 (wan22\patch_ggml_fa_trunc_exp2.py + _trunc_qf.py;
# Wan 101.0 -> 92.9 ms, FLUX 1024^2 50.0 -> 47.8 s) on Z-Image 1024, against the CPU reference of zimage_fa_ref_1009.py on
# the SAME work folder (keep). Z-Image runs today with ggml's degree-2 exp2 (ZI_FA_FAST_EXP2=1) and no scale; the new
# recipe is degree 3 in 14 ops, so it can be both faster and more exact. It needs the SCALE bit, so K0 = 0 (floor -15):
#   today  -> control: bit-identical to the 10-09 'today' latent (rebuilt ggml-hexagon leaves the old path alone)
#   k0t2   = SCALE_EXP2=0 + TRUNC_EXP2=2 (14 ops, degree 3, floor -15)       k0t1 = the 15-op variant
#   k2t2   = SCALE_EXP2=2 + TRUNC_EXP2=2 (10-09: s2 35.26 dB vs exact 35.43, today 34.72)
# today and k0t2 run twice (time spread). Pictures through the same torch VAE; PSNR vs the CPU picture.
#   python zimage_trunc_1010.py
import ctypes

import numpy as np

import zimage_fa_ref_1009 as z

PREV = {"today": z.OUT / "today_1009_lat_out.f32"}   # copied before this run overwrites wd_today


def main():
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFC)
    kd = z.OUT / "keep"
    cpu = np.fromfile(z.OUT / "wd_cpu" / "lat_out.f32", np.float32)
    prev_today = np.fromfile(PREV["today"], np.float32)
    variants = [("today", {}), ("k0t2", {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "2"}),
                ("k0t1", {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "1"}),
                ("k2t2", {"GGML_HEXAGON_FA_SCALE_EXP2": "2", "GGML_HEXAGON_FA_TRUNC_EXP2": "2"}),
                ("today2", {}), ("k0t2b", {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "2"})]
    lats = {t: z.dit(kd, t, e) for t, e in variants}
    print("control: today vs 10-09 today: max|d| %.3e | today2 vs today %.3e | k0t2b vs k0t2 %.3e" % (
        float(np.abs(lats["today"] - prev_today).max()), float(np.abs(lats["today2"] - lats["today"]).max()),
        float(np.abs(lats["k0t2b"] - lats["k0t2"]).max())), flush=True)
    print("--- latents vs the CPU reference (rel L2); 10-09: today 6.4821e-02, exact 6.1074e-02, s2 7.0311e-02")
    for t in ("today", "k0t2", "k0t1", "k2t2"):
        print("  %-6s %.4e" % (t, z.rel(lats[t], cpu)), flush=True)
    cpx = np.asarray(z.Image.open(z.OUT / "dec_cpu.png").convert("RGB"), np.float32)
    print("--- pictures (same torch VAE) vs the CPU picture: PSNR; 10-09: today 34.72, exact 35.43, s2 35.26 dB")
    for t in ("today", "k0t2", "k0t1", "k2t2"):
        print("  %-6s %.2f dB" % (t, z.psnr(z.decode(t), cpx)), flush=True)
    for t, _ in variants:
        z.shutil.rmtree(z.OUT / ("wd_" + t), ignore_errors=True) if t not in ("today", "k0t2", "k0t1", "k2t2") else None


if __name__ == "__main__":
    main()
