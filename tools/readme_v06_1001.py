# 2026-10-01: README + requirements for v0.6 (QuickSRNet default upscaler; numbers measured 10-01). Anchors hit once.
import sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]
R = D / "README.md"
s = R.read_text(encoding="utf-8")
if "QuickSRNet" in s:
    sys.exit("already")


def rep(a, b):
    global s
    if s.count(a) != 1:
        sys.exit("anchor %d hits: %r" % (s.count(a), a[:70]))
    s = s.replace(a, b)


rep("| Upscaler (512 → 1024) | Real-ESRGAN x4, QNN context via ONNX Runtime | NPU |",
    "| Upscaler (512 → 1024) | QuickSRNet-Large x4 w8a8 (default) or Real-ESRGAN x4, via ONNX Runtime's QNN EP | NPU |")
rep("Typical times on an X Plus: 512 + upscale ~19 s cold and 10–12 s in the REPL; wide 480p",
    "Typical times on an X Plus: 512 + upscale ~11.5 s (`zimage make`, everything cold; a plain 512 ~11 s); wide 480p")
rep("the Real-ESRGAN QNN context is compiled for X1 and has to be recompiled for X2.",
    "the optional Real-ESRGAN QNN context is compiled for X1 and has to be recompiled for X2 (QuickSRNet, the default\n"
    "upscaler, is compiled on your machine the first time it runs).")
rep("| Real-ESRGAN x4 QNN context (`esrgan_x4.bin` + `.wrap.onnx`) | Qualcomm AI Hub, Real-ESRGAN-x4plus, compiled for the device |",
    "| `quicksrnetlarge.onnx` + `quicksrnetlarge.data` | Qualcomm AI Hub, QuickSRNetLarge, w8a8, ONNX — the default upscaler. The first image makes a 512 × 512 copy next to it (needs `pip install onnx`) and saves the compiled NPU graph (`_ctx.onnx`); after that it loads in a moment |\n"
    "| Real-ESRGAN x4 QNN context (`esrgan_x4.bin` + `.wrap.onnx`) | optional (`-Upscaler esrgan`): Qualcomm AI Hub, Real-ESRGAN-x4plus, compiled for the device |")
rep("| `defaults.upscale` | `true` | 512 images go through Real-ESRGAN x4 to `upscale_to` |",
    "| `defaults.upscale` | `true` | 512 images go through the x4 upscaler to `upscale_to` |\n"
    "| `defaults.upscale_engine` | `quicksrnet` | `quicksrnet` (0.06 s on the NPU) or `esrgan` (Real-ESRGAN, 1.1 s); `-Upscaler` / `--upscaler` for one run or, in the REPL, until changed. Without `paths.quicksrnet_x4` it is Real-ESRGAN |\n"
    "| `defaults.upscale_detail_quicksrnet` | `0.6` | 0..1: share of the QuickSRNet result, the rest a plain Lanczos enlargement. 0.6 has the detail of Real-ESRGAN at 0.5 with truer colour and less painted skin; 1.0 overshoots at fine bright lines |")
rep("| `defaults.upscale_detail` | `0.5` | 0..1: share of the Real-ESRGAN result;",
    "| `defaults.upscale_detail` | `0.5` | the same for Real-ESRGAN: 0..1 share of its result;")
rep("| Real-ESRGAN session | 0.9 GB — released after every upscale, reopened behind the next DiT run |",
    "| Upscaler session | QuickSRNet 0.1 GB (default), Real-ESRGAN 0.9 GB — released after every upscale, reopened behind the next DiT run |")
rep("the Flux VAE (Black Forest Labs) and Real-ESRGAN (Xintao Wang et al.).",
    "the Flux VAE (Black Forest Labs), QuickSRNet (Qualcomm, BSD-3-Clause, AIMET model zoo) and Real-ESRGAN\n(Xintao Wang et al.).")
R.write_text(s, encoding="utf-8")

Q = D / "requirements.txt"
q = Q.read_text(encoding="utf-8")
if "onnx " not in q and "\nonnx\n" not in q:
    Q.write_text(q.rstrip("\n") + "\n# Only once, to make the 512 x 512 copy of QuickSRNet (see README):\n# onnx\n", encoding="utf-8")
print("ok")
