# 2026-10-10: zimage-dit-stream now defaults to the 14-op exp2 (GGML_HEXAGON_FA_SCALE_EXP2=0 + TRUNC_EXP2=2, set in
# zimage_stream.cpp main; ZI_FA_TRUNC=0 = the old degree-2 path). Witness that the default is what runs:
#   def    = no FA variables at all          -> latent bit-identical to zimage_trunc_1010.py's k0t2, pipe 199425 (0x30b01)
#   old    = ZI_FA_TRUNC=0                   -> latent bit-identical to the 10-09 'today' latent, pipe 769 (0x301)
#   zimage.py end to end (same prompt/seed/size as the reference keep folder) -> its latent bit-identical to k0t2
#   python zimage_trunc_default_check_1010.py
import ctypes
import shutil
import subprocess
import sys

import numpy as np

import zimage_fa_ref_1009 as z


def main():
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFC)
    kd = z.OUT / "keep"
    k0t2 = np.fromfile(z.OUT / "wd_k0t2" / "lat_out.f32", np.float32)
    today = np.fromfile(z.OUT / "today_1009_lat_out.f32", np.float32)
    lat = z.dit(kd, "def", {})
    print("def vs k0t2:  max|d| %.3e" % float(np.abs(lat - k0t2).max()), flush=True)
    lat = z.dit(kd, "old", {"ZI_FA_TRUNC": "0"})
    print("old vs 10-09 today: max|d| %.3e" % float(np.abs(lat - today).max()), flush=True)
    e2e = z.OUT / "keep_e2e_1010"
    shutil.rmtree(e2e, ignore_errors=True)
    r = subprocess.run([sys.executable, str(z.HERE / "zimage.py"), z.PROMPT, "--size", "1024", "--no-upscale", "--seed", str(z.SEED),
                        "--keep", str(e2e), "-o", str(z.OUT / "zimage_py_1010.jpg")], cwd=str(z.HERE), env=z.clean_env(),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    lat = np.fromfile(e2e / "lat_out.f32", np.float32)
    print("zimage.py rc %d: latent vs k0t2 max|d| %.3e | %s" % (r.returncode, float(np.abs(lat - k0t2).max()),
          " ".join(l.strip() for l in r.stdout.splitlines()[-2:])), flush=True)
    for t in ("def", "old"):
        shutil.rmtree(z.OUT / ("wd_" + t), ignore_errors=True)
    shutil.rmtree(e2e, ignore_errors=True)


if __name__ == "__main__":
    main()
