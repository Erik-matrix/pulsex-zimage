# 2026-10-10: zimage-make with the full VAE on the NPU (paths.vae_qnn), end to end, three sizes, each against the full VAE
# in torch fp32 decoding the SAME latent (export_ae_onnx_1010.Decoder): 512 (+ the 2x enlargement), 768x512 (not square:
# would show a transposed graph), 1024 (no own context: 512 tiles). The witness line says which decoder ran.
#   python vae_qnn_e2e_1010.py
import ctypes
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import export_ae_onnx_1010 as X

BIN = r"C:\PulseCore\PulseX\ggml-hexagon\build-wos\bin"
OUT = Path(r"D:\prov\2026-10-10_qsr_grid\e2e")
PROMPT = Path(r"D:\prov\2026-10-10_qsr_grid\prompt.txt")


def main():
    k32 = ctypes.windll.kernel32
    k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)
    k32.SetProcessAffinityMask(k32.GetCurrentProcess(), 0xFC)
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    dec = X.Decoder(X.load_weights()).eval()
    for size, up in (("512", None), ("768x512", None), ("1024", None)):
        w, h = (int(v) for v in (size.split("x") if "x" in size else (size, size)))
        png = OUT / ("npu_%s.png" % size)
        a = [BIN + r"\zimage-make.exe", "--prompt-file", str(PROMPT), "--size", size, "--seed", "814552", "--enrich", "nouns", "--out", str(png), "--keep"]
        r = subprocess.run(a, cwd=BIN, capture_output=True, text=True, errors="replace")
        wd = Path(next(l.split(":", 1)[1].strip() for l in r.stdout.splitlines() if l.startswith("work folder kept:")))
        timing = [l for l in r.stdout.splitlines() if "decoder" in l]
        lat = np.fromfile(wd / "lat_out.f32", np.float32).reshape(1, 16, h // 8, w // 8)
        t = time.time()
        with torch.no_grad():
            ref = dec(torch.from_numpy(lat))[0].numpy()
        tref = time.time() - t
        rp = (np.clip(ref / 2 + 0.5, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)
        Image.fromarray(rp).save(OUT / ("torch_%s.png" % size))
        npu = np.asarray(Image.open(png).convert("RGB"), np.float64)
        psnr = 10 * np.log10(255.0 ** 2 / ((npu - rp) ** 2).mean())
        # seams (tiled): the error along the tile borders vs elsewhere
        err = np.abs(npu - rp).mean(2)
        print("%-8s rc %d | %s | vs torch full VAE: PSNR %.2f dB, mean |d| %.2f LSB, max %d | torch %.1f s" % (
            size, r.returncode, timing[0] if timing else r.stdout[-200:], psnr, err.mean(), int(err.max()), tref), flush=True)
        if size == "1024":
            cols = [384, 640]                                     # where tiles overlap most: starts 0/256/512 -> overlap middles
            print("         error in the overlap columns %.2f LSB vs the rest %.2f" % (err[:, 380:388].mean(), err[:, 100:300].mean()))
        shutil.rmtree(wd, ignore_errors=True)
    r = subprocess.run([BIN + r"\zimage-make.exe", "--prompt-file", str(PROMPT), "--size", "512", "--seed", "814552", "--enrich", "nouns",
                        "--up", "1024", "--out", str(OUT / "npu_512_up1024.png")], cwd=BIN, capture_output=True, text=True, errors="replace")
    print("512 + up 1024:", [l for l in r.stdout.splitlines() if "decoder" in l])


if __name__ == "__main__":
    main()
