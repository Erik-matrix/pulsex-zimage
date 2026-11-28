# 2026-10-10 ("can the enlargement be fixed so the grid pattern goes away?"): the grid comes from TAEF1, the tiny
# decoder the window uses (its strokes are axis-aligned; tools\degrid_1010.py showed a filter cannot take that off).
# The real cure is the full VAE (FLUX.1's AutoencoderKL, vae\ae.safetensors) - on the CPU in torch it is ~30 s at 512,
# so it goes the way FLUX.2's decoder went (flux_dit\export_vae_onnx.py, 0.39 s at 512^2): an ONNX per picture size,
# compiled for the HTP ON THIS PC by ONNX Runtime's QNN EP (fp16), the compiled context saved beside it. Nothing uploaded.
# The graph is decode_latent.py's verified torch decoder as an nn.Module, with the latent scaling inside:
#   in  z [1, 16, H/8, W/8] = the raw diffusion latent (lat_out.f32)      out  image [1, 3, H, W], about -1..1
#   python export_ae_onnx_1010.py --size 512 | WxH [--compile] [--check lat_out.f32 ref.png]
import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

VF = Path(r"C:\PulseCore\models\zImage\vae\ae.safetensors")
ONNX_DIR = Path(r"D:\models\zImage\vae-onnx")             # only read when the NPU compiles it
CTX_DIR = Path(r"C:\PulseCore\models\zimage-vae-qnn")     # what a picture needs (C:, read every picture)
QNN_RT = Path(r"C:\PulseCore\tools\qnn\2.46-runtime")
SCALE, SHIFT, G, EPS = 0.3611, 0.1159, 32, 1e-6


def load_weights():
    W = {}
    with open(VF, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
        base = 8 + n
        for k, m in hdr.items():
            if k == "__metadata__" or not k.startswith("decoder."):
                continue
            o0, o1 = m["data_offsets"]
            fh.seek(base + o0)
            dt = {"F32": np.float32, "F16": np.float16, "BF16": None}[m["dtype"]]
            W[k] = torch.from_numpy(np.frombuffer(fh.read(o1 - o0), dtype=dt).reshape(m["shape"]).astype(np.float32).copy())
    return W


class Decoder(torch.nn.Module):
    def __init__(self, W):
        super().__init__()
        self.names = sorted(W)
        for i, k in enumerate(self.names):
            self.register_buffer("w%d" % i, W[k])
        self.ix = {k: i for i, k in enumerate(self.names)}

    def w(self, k):
        return getattr(self, "w%d" % self.ix[k])

    def has(self, k):
        return k in self.ix

    def conv(self, x, p, k=3):
        return F.conv2d(x, self.w(p + ".weight"), self.w(p + ".bias"), padding=k // 2)

    def gn(self, x, p):
        return F.group_norm(x, G, self.w(p + ".weight"), self.w(p + ".bias"), EPS)

    def resnet(self, x, p):
        h = self.conv(F.silu(self.gn(x, p + ".norm1")), p + ".conv1")
        h = self.conv(F.silu(self.gn(h, p + ".norm2")), p + ".conv2")
        s = self.conv(x, p + ".nin_shortcut", 1) if self.has(p + ".nin_shortcut.weight") else x
        return s + h

    def attn(self, x, p):
        B, C, H, Wd = x.shape
        h = self.gn(x, p + ".norm")
        q = self.conv(h, p + ".q", 1).reshape(B, C, H * Wd).permute(0, 2, 1)
        k = self.conv(h, p + ".k", 1).reshape(B, C, H * Wd)
        v = self.conv(h, p + ".v", 1).reshape(B, C, H * Wd).permute(0, 2, 1)
        # 1024^2 (16384 tokens): the whole score matrix is 512 MB in fp16 and the HTP graph does not finalize ("Failed to
        # finalize QNN graph", 10-10) - the queries go in chunks of 4096 then; the same arithmetic, a quarter of the matrix.
        n, ch = H * Wd, 4096
        if n <= ch:
            o = torch.softmax((q @ k) * (C ** -0.5), -1) @ v
        else:
            o = torch.cat([torch.softmax((q[:, i:i + ch] @ k) * (C ** -0.5), -1) @ v for i in range(0, n, ch)], 1)
        o = o.permute(0, 2, 1).reshape(B, C, H, Wd)
        return x + self.conv(o, p + ".proj_out", 1)

    def up(self, x, p):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"), p + ".upsample.conv")

    def forward(self, z):
        h = self.conv(z / SCALE + SHIFT, "decoder.conv_in")
        h = self.resnet(h, "decoder.mid.block_1")
        h = self.attn(h, "decoder.mid.attn_1")
        h = self.resnet(h, "decoder.mid.block_2")
        for lvl in (3, 2, 1, 0):
            for b in range(3):
                h = self.resnet(h, "decoder.up.%d.block.%d" % (lvl, b))
            if lvl != 0:
                h = self.up(h, "decoder.up.%d" % lvl)
        return self.conv(F.silu(self.gn(h, "decoder.norm_out")), "decoder.conv_out")


def names(w, h):
    n = "zimage-vae-decoder-%dx%d" % (w, h)
    return ONNX_DIR / (n + ".onnx"), CTX_DIR / (n + "_ctx.onnx"), CTX_DIR / (n + "_ctx_qnn.bin")


def export(w, h):
    model, _, _ = names(w, h)
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    dec = Decoder(load_weights()).eval()
    t = time.time()
    with torch.no_grad():
        torch.onnx.export(dec, (torch.randn(1, 16, h // 8, w // 8),), str(model), input_names=["z"], output_names=["image"],
                          opset_version=17, dynamo=False)
    print("wrote %s  %.1f MB  %.0f s" % (model, model.stat().st_size / 1e6, time.time() - t), flush=True)
    return dec


def session(w, h):
    import onnxruntime as ort
    for d in (QNN_RT, Path(ort.__file__).parent / "capi"):
        if d.is_dir():
            os.add_dll_directory(str(d))
    model, ctx, _ = names(w, h)
    CTX_DIR.mkdir(parents=True, exist_ok=True)
    so = ort.SessionOptions()
    so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")      # all of it on the NPU, or an error
    if not ctx.exists():
        so.add_session_config_entry("ep.context_enable", "1")
        so.add_session_config_entry("ep.context_file_path", str(ctx))
        so.add_session_config_entry("ep.context_embed_mode", "0")
    popt = {"backend_path": str(QNN_RT / "QnnHtp.dll"), "htp_performance_mode": "burst", "enable_htp_fp16_precision": "1",
            "htp_graph_finalization_optimization_mode": "3"}
    t = time.time()
    s = ort.InferenceSession(str(ctx if ctx.exists() else model), so, providers=["QNNExecutionProvider"], provider_options=[popt])
    print("session %s in %.1f s" % ("loaded" if ctx.exists() else "compiled", time.time() - t), flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="512")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--check", nargs=2, metavar=("LAT", "REF_PNG"))
    a = ap.parse_args()
    w, h = (int(v) for v in (a.size.lower().split("x") if "x" in a.size.lower() else (a.size, a.size)))
    model, ctx, binf = names(w, h)
    if not model.exists() and not ctx.exists():
        export(w, h)
    if a.compile or a.check:
        s = session(w, h)
        if a.check:
            from PIL import Image
            lat = np.fromfile(a.check[0], np.float32).reshape(1, 16, h // 8, w // 8)
            for r in range(3):
                t = time.time()
                img = s.run(None, {"z": lat})[0]
                print("run %d: %.3f s" % (r, time.time() - t), flush=True)
            dec = Decoder(load_weights()).eval()
            torch.set_num_threads(6)
            with torch.no_grad():
                ref = dec(torch.from_numpy(lat)).numpy()
            cos = float((img * ref).sum() / np.sqrt((img * img).sum() * (ref * ref).sum()))
            print("NPU fp16 vs torch fp32: cos %.6f  rel L2 %.3e  max|d| %.3f" % (cos, float(np.linalg.norm(img - ref) / np.linalg.norm(ref)), float(np.abs(img - ref).max())))
            px = (np.clip(img[0] / 2 + 0.5, 0, 1).transpose(1, 2, 0) * 255).round().astype(np.uint8)
            rp = np.asarray(Image.open(a.check[1]).convert("RGB"), np.float64)
            print("picture vs %s: PSNR %.2f dB" % (Path(a.check[1]).name, 10 * np.log10(255.0 ** 2 / ((px - rp) ** 2).mean())))
            Image.fromarray(px).save(Path(a.check[0]).with_name("npu_fullvae_%dx%d.png" % (w, h)))
    print("context:", binf if binf.exists() else "(not compiled)")


if __name__ == "__main__":
    main()
