# 2026-10-02: before a release with new binaries - the PUBLISHED bin/ (the clone's HEAD) against the bin/ the sync just
# put in the clone's working tree, on the same engine input. The sync also carries relinked ggml DLLs; a build is not
# bit-deterministic, so parity is shown on the OUTPUT: lat_out.f32 from zimage-dit-stream.exe, and the text features
# from zimage-encode.exe, must be the same bytes from both sets.
#   1. zimage-make --keep (the new set) leaves a work folder with every input and its own lat_out.f32
#   2. the old set is taken out of git (git archive HEAD bin) into the temp folder and run on a copy of that folder
#   3. the new engine is run once more the same way = the control (how much do two runs of ONE set differ?)
# Local paths, not synced. NPU jobs: only when no PulseX program is in use.      python ab_published_bin_1002.py
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
CLONE = Path(r"D:\PulseCore\github\pulsex-zimage")
NEW = CLONE / "bin"
bad = []


def check(ok, what):
    print("   %s  %s" % ("ok  " if ok else "FAIL", what), flush=True)
    if not ok:
        bad.append(what)


busy = subprocess.run(["tasklist"], capture_output=True, text=True).stdout.lower()
for name in ("pulsex", "pulse_", "llama-server", "zimage", "ltx-", "flux-", "test-backend-ops"):
    if name in busy:
        sys.exit("a PulseX program is running (%s...) - not starting NPU jobs" % name)

cfg = json.loads((HERE / "zimage.json").read_text(encoding="utf-8"))
models = cfg["paths"]["models"]
dit = Path(cfg["paths"]["dit"].replace("{models}", models))
enc = Path(cfg["paths"]["encoder"].replace("{models}", models))
tmp = Path(tempfile.mkdtemp(prefix="pulsex_zimage_ab_"))
try:
    old = tmp / "old"
    tar = subprocess.run(["git", "-C", str(CLONE), "archive", "HEAD", "bin"], capture_output=True, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(old)
    old = old / "bin"
    head = subprocess.run(["git", "-C", str(CLONE), "log", "--oneline", "-1"], capture_output=True, text=True).stdout.strip()
    differ = [f.name for f in sorted(old.iterdir()) if (NEW / f.name).exists() and f.read_bytes() != (NEW / f.name).read_bytes()]
    print("published: %s\nfiles that differ between the published bin and the new one: %s" % (head, ", ".join(differ)))

    # 1. the new set makes a picture and keeps its work folder
    r = subprocess.run([str(NEW / "zimage-make.exe"), "a red fox sitting in fresh snow at the edge of a spruce forest, soft morning light", "--config", str(HERE / "zimage.json"),
                        "--seed", "7", "--out", str(tmp / "new.png"), "--keep"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=str(NEW))
    kept = [ln.split(": ", 1)[1].strip() for ln in r.stdout.split("\n") if ln.startswith("work folder kept")]
    check(r.returncode == 0 and kept, "zimage-make (new set, engines from the config's bin) made a picture")
    wd0 = Path(kept[0])


    def engine(bindir, tag):
        wd = tmp / tag
        shutil.copytree(wd0, wd)
        (wd / "lat_out.f32").unlink()
        env = dict(os.environ, ADSP_LIBRARY_PATH=str(bindir), ZI_FLASH="1", ZI_DUMP="0", ZI_STEPS=str(cfg["defaults"]["steps"]), ZI_SHIFT="%g" % cfg["defaults"]["shift"],
                   ZI_WEIGHT_BUDGET_MB="0", ZI_PACKCACHE=str(dit.with_suffix(".hexpack")), GGML_HEXAGON_PD_DUMP="1")
        r = subprocess.run([str(bindir / "zimage-dit-stream.exe"), str(dit), str(wd), "HTP0"], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           cwd=str(bindir), env=env)
        if r.returncode != 0:
            print(r.stdout[-400:], r.stderr[-400:])
        return np.fromfile(wd / "lat_out.f32", dtype=np.float32) if (wd / "lat_out.f32").exists() else None


    def encoder(bindir, tag):
        out = tmp / (tag + "_cap.bin")
        p = subprocess.Popen([str(bindir / "zimage-encode.exe"), str(enc), "HTP0", "35"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                             encoding="utf-8", cwd=str(bindir), env=dict(os.environ, ADSP_LIBRARY_PATH=str(bindir)))
        ready = p.stdout.readline().strip()
        p.stdin.write("%s\t%s\n" % (wd0 / "encode_in.txt", out))
        p.stdin.flush()
        ans = p.stdout.readline().strip()
        p.stdin.close()
        p.wait()
        return out.read_bytes() if ready == "READY" and ans.startswith("DONE") and out.exists() else None


    lat_make = np.fromfile(wd0 / "lat_out.f32", dtype=np.float32)
    lat_old, lat_new = engine(old, "old_run"), engine(NEW, "new_run")
    check(lat_old is not None and lat_new is not None, "both engines ran")
    if lat_old is not None and lat_new is not None:
        d_ctl = float(np.abs(lat_new - lat_make).max())
        d_ab = float(np.abs(lat_old - lat_make).max())
        print("   latent: new against new (control) max diff %.3g; published against new max diff %.3g (largest value %.3g)" % (d_ctl, d_ab, float(np.abs(lat_make).max())))
        check(d_ab <= d_ctl, "the published engine and the new one give the same latent (no further apart than two runs of the new one)")
    cap_old, cap_new = encoder(old, "old"), encoder(NEW, "new")
    check(cap_old is not None and cap_new is not None, "both text encoders ran")
    if cap_old and cap_new:
        check(cap_old == cap_new == (wd0 / "cap_raw.bin").read_bytes(), "the text features are the same bytes from the published encoder, the new one and zimage-make (sha256 %s)"
              % hashlib.sha256(cap_new).hexdigest()[:8])
    shutil.rmtree(wd0, ignore_errors=True)
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print("RESULT:", "the new binaries give the published ones' output" if not bad else "FAILED: " + "; ".join(bad))
sys.exit(1 if bad else 0)
