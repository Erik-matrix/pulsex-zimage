# 2026-10-12 ("uppdatera Flux och ZImage också"): the fixed-point flash-softmax exp2 (GGML_HEXAGON_FA_TRUNC_EXP2=4,
# wan22/htp_patches/patch_fa_exp2_fixp_1012.py) on Z-Image 1024 against the CPU reference of zimage_fa_ref_1009.py on
# the SAME work folder (keep), as zimage_trunc_1010.py. Z-Image runs today SCALE_EXP2=0 + TRUNC_EXP2=2 (K0 = 0, floor -15):
# that is the control in the same run, and both run twice (spread). Pictures through the same torch VAE; PSNR vs the
# CPU picture. 10-10: latents vs CPU 6.34e-2, picture 35.09 dB (k0t2).
#   python zimage_fxp_1012.py
import ctypes

import numpy as np

import zimage_fa_ref_1009 as z


def main():
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFC)
    kd = z.OUT / "keep"
    cpu = np.fromfile(z.OUT / "wd_cpu" / "lat_out.f32", np.float32)
    t2 = {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "2"}
    t4 = {"GGML_HEXAGON_FA_SCALE_EXP2": "0", "GGML_HEXAGON_FA_TRUNC_EXP2": "4"}
    variants = [("fx_t2", t2), ("fx_t4", t4), ("fx_t2b", t2), ("fx_t4b", t4)]
    lats = {t: z.dit(kd, t, e) for t, e in variants}
    print("spread: t2 max|d| %.3e | t4 max|d| %.3e | t4 vs t2 rel %.3e" % (
        float(np.abs(lats["fx_t2b"] - lats["fx_t2"]).max()), float(np.abs(lats["fx_t4b"] - lats["fx_t4"]).max()),
        z.rel(lats["fx_t4"], lats["fx_t2"])), flush=True)
    print("--- latents vs the CPU reference (rel L2); 10-10 k0t2 6.34e-02")
    for t in ("fx_t2", "fx_t4"):
        print("  %-6s %.4e  finite %s" % (t, z.rel(lats[t], cpu), bool(np.isfinite(lats[t]).all())), flush=True)
    cpx = np.asarray(z.Image.open(z.OUT / "dec_cpu.png").convert("RGB"), np.float32)
    print("--- pictures (same torch VAE) vs the CPU picture: PSNR; 10-10 k0t2 35.09 dB")
    for t in ("fx_t2", "fx_t4"):
        print("  %-6s %.2f dB" % (t, z.psnr(z.decode(t), cpx)), flush=True)
    for t in ("fx_t2b", "fx_t4b"):
        z.shutil.rmtree(z.OUT / ("wd_" + t), ignore_errors=True)


if __name__ == "__main__":
    main()
