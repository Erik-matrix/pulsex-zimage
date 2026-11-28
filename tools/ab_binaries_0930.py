# ab_binaries_0930.py — 2026-09-30 ("Gör A/B-provet av de nya binärerna nu"): Z-Image with the v0.4 release
# binaries (pack tag hexagon-tiled-v1) against the current ggml-hexagon build (hexagon-tiled-v2: Q4_0 nibbles
# lane-major since 09-29). Same model, same prompts, same seed; PNG out, no upscaler (only the NPU engine differs).
#   * the two sets must not share a .hexpack (different tags -> each switch would rebuild 3.5 GB): v1 gets its own
#     model folder with HARD LINKS to the same GGUFs (same size + mtime -> its own valid cache)
#   * the v0.4 binaries are copied to C: (D: is an SD card: loading from it would bias the timing)
#   * interleaved v1, v2, v1, v2 ... (thermal drift), 3 runs per case; one warm-up run per set, not counted
#   * known-healthy control in the same run: v1 vs v1 and v2 vs v2 (the NPU is not bit-deterministic) - v1 vs v2
#     only counts as "the same image" if it sits inside that spread
import json, re, subprocess, sys, time, hashlib, itertools, os
from pathlib import Path
import numpy as np
from PIL import Image

ZD = Path(r"C:\PulseCore\PulseX\zimage_dit")
OUT = Path(r"D:\prov\2026-09-30_zimage_ab_bin")
OUT.mkdir(parents=True, exist_ok=True)
base = json.loads((ZD / "zimage.json").read_text(encoding="utf-8"))
M = "C:/PulseCore/models/zImage"


def cfg(label, models, bindir):
    c = json.loads(json.dumps(base))
    p = c["paths"]
    p["models"] = models
    p["dit"] = "{models}/z-image-turbo-ultrareal06-q4_0.gguf"
    p["encoder"] = "{models}/qwen3-4b-zimage-q4_0.gguf"
    p["tokenizer"] = M + "/tokenizer"
    p["vae_full"] = M + "/vae/ae.safetensors"
    p["bin"] = bindir
    f = OUT / ("cfg_%s.json" % label)
    f.write_text(json.dumps(c, indent=2), encoding="utf-8")
    return f


CFG = {"v1": cfg("v1", "C:/PulseCore/models/zImage_ab_v1", "C:/PulseCore/build/ab_bin_v04"),
       "v2": cfg("v2", M, "C:/PulseCore/PulseX/ggml-hexagon/build-wos/bin")}
CASES = [("cat", "a close up picture of a cat in jungle", "512"),
         ("sailor", "a old sailor man sitting on a bench with his stick looking into camera with sad eyes", "512"),
         ("cat", "a close up picture of a cat in jungle", "480p"),
         ("cat", "a close up picture of a cat in jungle", "1024")]
RUNS = 3
RX = {"enc": r"\[1/4\][^\n]*?([\d.]+) s", "dit": r"\[2/4\][^\n]*?([\d.]+) s", "total": r"saved [^\n]* in ([\d.]+) s"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run(label, prompt, size, png):
    env = {**os.environ, "ZIMAGE_CONFIG": str(CFG[label]), "PYTHONIOENCODING": "utf-8"}
    env["PULSE_TAEF1_WEIGHTS"] = M + "/taef1/diffusion_pytorch_model.safetensors"   # the v1 folder has only the two GGUFs
    t0 = time.time()
    p = subprocess.run([sys.executable, str(ZD / "zimage.py"), prompt, "--size", size, "--no-upscale", "--seed", "1234",
                        "-o", str(png)], cwd=str(ZD), env=env, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=600)
    txt = ANSI.sub("", p.stdout + p.stderr)
    r = {"label": label, "size": size, "png": str(png), "rc": p.returncode, "wall": round(time.time() - t0, 2)}
    for k, rx in RX.items():
        m = re.search(rx, txt)
        r[k] = float(m.group(1)) if m else None
    (png.with_suffix(".log")).write_text(txt, encoding="utf-8")
    if p.returncode != 0 or not png.exists():
        print("FAILED", label, size, p.returncode, txt[-600:], flush=True)
        sys.exit(2)
    print("  %-3s %-5s dit %5s s  total %5s s  wall %5.1f s" % (label, size, r["dit"], r["total"], r["wall"]), flush=True)
    return r


def img(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def cmp(a, b):
    x, y = img(a), img(b)
    d = np.abs(x - y)
    mse = float((d ** 2).mean())
    return {"mean": round(float(d.mean()), 3), "max": int(d.max()), "psnr": round(99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse), 2),
            "same_md5": hashlib.md5(open(a, "rb").read()).digest() == hashlib.md5(open(b, "rb").read()).digest()}


res = {"runs": [], "cmp": []}
print("warm-up (builds the v1 caches once; not counted)", flush=True)
for lab in ("v1", "v2"):
    res["warmup_" + lab] = run(lab, CASES[0][1], "512", OUT / ("warmup_%s.png" % lab))
for name, prompt, size in CASES:
    print("case %s %s" % (name, size), flush=True)
    files = {"v1": [], "v2": []}
    for i in range(RUNS):
        for lab in ("v1", "v2"):
            png = OUT / ("%s_%s_%s_%d.png" % (name, size, lab, i))
            r = run(lab, prompt, size, png)
            r["case"] = name
            res["runs"].append(r)
            files[lab].append(png)
    for kind, pairs in [("v1-v1", list(itertools.combinations(files["v1"], 2))),
                        ("v2-v2", list(itertools.combinations(files["v2"], 2))),
                        ("v1-v2", [(a, b) for a in files["v1"] for b in files["v2"]])]:
        cs = [cmp(a, b) for a, b in pairs]
        res["cmp"].append({"case": name, "size": size, "kind": kind, "n": len(cs),
                           "mean_max": max(c["mean"] for c in cs), "mean_avg": round(sum(c["mean"] for c in cs) / len(cs), 3),
                           "psnr_min": min(c["psnr"] for c in cs), "identical": sum(c["same_md5"] for c in cs)})
        print("   %s  mean |d| avg %.3f max %.3f  psnr min %.2f  identical %d/%d" % (
            kind, res["cmp"][-1]["mean_avg"], res["cmp"][-1]["mean_max"], res["cmp"][-1]["psnr_min"],
            res["cmp"][-1]["identical"], len(cs)), flush=True)
(OUT / "ab_result.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print("timing (mean of %d, dit / total):" % RUNS)
for name, _, size in CASES:
    for lab in ("v1", "v2"):
        rs = [r for r in res["runs"] if r["case"] == name and r["size"] == size and r["label"] == lab]
        print("  %-6s %-5s %s  dit %.2f s  total %.2f s" % (name, size, lab, sum(r["dit"] for r in rs) / len(rs),
                                                          sum(r["total"] for r in rs) / len(rs)))
print("DONE")
