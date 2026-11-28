# 2026-10-09 ("make K0=3 the FLUX default, then measure Z-Image"; his reference picture: a tabby cat on a mountain
# road at sunset, 1024). Same method as flux_dit\tools\fa_cpu_ref_1009.py: one zimage.py run at NATIVE 1024 (no
# upscaler) with --keep gives the work folder (text features, noise, ids); every DiT variant runs zimage-dit-stream.exe on
# a copy of it, and every latent goes through the SAME decoder (decode_latent.py, torch full VAE), so only the DiT differs.
#   today  = as Z-Image runs now: ZI_FA_FAST_EXP2=1 (degree-2 exp2, anvandaren's 09-27 precision trade), ggml's -15 floor
#            -> control: must equal zimage.py's own latent bit for bit
#   exact  = ZI_FA_FAST_EXP2=0 (degree-3 exp2), floor -15
#   s2, s3 = GGML_HEXAGON_FA_SCALE_EXP2=2 / 3 (degree-3 exp2 with P * 2^K0, floor -(15 + K0); the DSP picks the scaled
#            softmax over the fast one when both bits are set)
#   cpu    = the reference: the same graph on ggml's CPU backend (GGML_DEFAULT_N_THREADS = 4 of 8 cores, BELOW_NORMAL)
#   python zimage_fa_ref_1009.py
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent.parent
OUT = Path(r"D:\prov\2026-10-09_zimage_fa_scale")
BIN = Path(r"C:\PulseCore\PulseX\ggml-hexagon\build-wos\bin")
DIT = Path(r"C:\PulseCore\models\zImage\z-image-turbo-ultrareal06-q4_0.gguf")
PROMPT = ("a tabby cat sitting on a stone wall by a winding mountain road at sunset, golden hour light, "
          "hazy mountains in the background, close-up")
SEED = 1234
BELOW_NORMAL = 0x00004000
FA_VARS = ("ZI_FA_FAST_EXP2", "GGML_HEXAGON_FA_SCALE_EXP2", "GGML_HEXAGON_FA_INT_EXP2")


def clean_env():
    env = dict(os.environ)
    for k in FA_VARS:
        env.pop(k, None)
    return env


def dit_env(extra, device):
    env = clean_env()
    env.update({"ADSP_LIBRARY_PATH": str(BIN), "ZI_FLASH": "1", "ZI_DUMP": "0", "ZI_STEPS": "4", "GGML_HEXAGON_PD_DUMP": "1",
                "ZI_SHIFT": "1"})   # zimage.py sets ZI_SHIFT=1 (zimage.json shift) process-wide; without it the engine runs 3.0
    if device == "HTP0":
        env.update({"ZI_PACKCACHE": str(DIT.with_suffix(".hexpack")), "ZI_WEIGHT_BUDGET_MB": "0"})
    env.update(extra)
    return env


def keep_dir():
    kd = OUT / "keep"
    if kd.exists():
        shutil.rmtree(kd)
    r = subprocess.run([sys.executable, str(HERE / "zimage.py"), PROMPT, "--size", "1024", "--no-upscale", "--seed", str(SEED),
                        "--keep", str(kd), "-o", str(OUT / "zimage_py_today.jpg")], cwd=str(HERE), env=clean_env(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not (kd / "lat_out.f32").exists():
        raise SystemExit("zimage.py failed:\n" + r.stdout[-2000:] + r.stderr[-2000:])
    return kd


def dit(src, tag, extra, device="HTP0", prio=0):
    wd = OUT / ("wd_" + tag)
    if wd.exists():
        shutil.rmtree(wd)
    shutil.copytree(src, wd)
    (wd / "lat_out.f32").unlink()
    t0 = time.time()
    with open(wd / "dit.log", "w", encoding="utf-8") as lf:
        r = subprocess.run([str(BIN / "zimage-dit-stream.exe"), str(DIT), str(wd), device], cwd=str(BIN), stdout=lf, stderr=lf,
                           env=dit_env(extra, device), creationflags=prio)
    dt = time.time() - t0
    if r.returncode != 0 or not (wd / "lat_out.f32").exists():
        raise SystemExit("%s: zimage-dit-stream failed (rc %d), see %s" % (tag, r.returncode, wd / "dit.log"))
    lat = np.fromfile(wd / "lat_out.f32", np.float32)
    pipe = sorted({l.split("pipe ")[1].split()[0] for l in (wd / "dit.log").read_text(errors="replace").splitlines() if "fa-tiling" in l})
    print("%-6s DiT %.1f s  finite=%s  FA pipe %s" % (tag, dt, bool(np.isfinite(lat).all()), ",".join(pipe) or "?"), flush=True)
    return lat


def decode(tag):
    png = OUT / ("dec_%s.png" % tag)
    subprocess.run([sys.executable, str(HERE / "decode_latent.py"), str(OUT / ("wd_%s" % tag) / "lat_out.f32"), str(png)],
                   cwd=str(HERE), check=True, capture_output=True, creationflags=BELOW_NORMAL)
    return np.asarray(Image.open(png).convert("RGB"), np.float32)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def psnr(a, b):
    m = float(((a - b) ** 2).mean())
    return float("inf") if m == 0 else 10 * np.log10(255.0 ** 2 / m)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    kd = keep_dir()
    own = np.fromfile(kd / "lat_out.f32", np.float32)
    variants = [("today", {}), ("exact", {"ZI_FA_FAST_EXP2": "0"}), ("s2", {"GGML_HEXAGON_FA_SCALE_EXP2": "2"}),
                ("s3", {"GGML_HEXAGON_FA_SCALE_EXP2": "3"})]
    lats = {t: dit(kd, t, e) for t, e in variants}
    print("control: today vs zimage.py's own latent: max|d| %.3e" % float(np.abs(lats["today"] - own).max()), flush=True)
    lats["cpu"] = dit(kd, "cpu", {}, "CPU", BELOW_NORMAL)
    print("--- latents vs the CPU reference (rel L2)")
    for t, _ in variants:
        print("  %-6s %.4e" % (t, rel(lats[t], lats["cpu"])))
    px = {t: decode(t) for t in ("today", "exact", "s2", "s3", "cpu")}
    print("--- pictures (same torch VAE) vs the CPU reference: PSNR")
    for t, _ in variants:
        print("  %-6s %.2f dB" % (t, psnr(px[t], px["cpu"])))
    sbs = Image.new("RGB", (3 * 1024, 1024))
    for k, t in enumerate(("today", "s3", "cpu")):
        sbs.paste(Image.open(OUT / ("dec_%s.png" % t)), (k * 1024, 0))
    sbs.resize((1536, 512)).save(OUT / "today_s3_cpu.jpg", quality=90)
    print("wrote", OUT / "today_s3_cpu.jpg")


if __name__ == "__main__":
    main()
