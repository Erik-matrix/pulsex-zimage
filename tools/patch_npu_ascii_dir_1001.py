# 2026-10-01 (anvandaren chose "Kopiera automatiskt"): the NPU driver will not load its runtime from a folder with letters
# outside A-Z (reproduced: bin/ in a folder with å/ä/ö -> "text encoder: the encoder process ended"; in the CCTV
# app qnn_open 0x80000406 "Unable to load lib", isolated to where the DSP-facing DLLs live). When paths.bin or
# paths.qnn_runtime is not plain ASCII, zimage.py copies it once to %ProgramData%\PulseX\npu\<kind>-<hash> and runs
# from there; zimage.ps1 asks zimage.py for that folder (--ascii-bin) for the encoder server. ASCII: nothing changes.
import sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]

P = D / "zimage.py"
s = P.read_text(encoding="utf-8")
if "npu_ascii_dir" in s:
    sys.exit("already patched")


def rep(a, b, t=None):
    global s
    if s.count(a) != 1:
        sys.exit("anchor %d hits: %r" % (s.count(a), a[:80]))
    s = s.replace(a, b)


rep('''QNN_RT = PATHS["qnn_runtime"]
''', '''QNN_RT = PATHS["qnn_runtime"]


def npu_ascii_dir(src, kind, patterns=None):
    """10-01: the NPU driver loads its runtime (ggml-hexagon / QnnHtp + stub + skel) only from a folder whose path is
    plain ASCII - bin/ under C:\\\\Users\\\\Björn\\\\... failed ("the encoder process ended"). Such a folder is copied once to
    %ProgramData%\\\\PulseX\\\\npu\\\\<kind>-<hash of names, sizes, times> and used from there; an ASCII folder is returned as it is."""
    src = Path(src)
    if str(src).isascii() or not src.is_dir():
        return src
    import hashlib, shutil
    files = sorted(f for f in src.iterdir() if f.is_file() and (patterns is None or any(f.match(p) for p in patterns)))
    if not files:
        return src
    h = hashlib.sha1()
    for f in files:
        st = f.stat()
        h.update(("%s|%d|%d;" % (f.name, st.st_size, int(st.st_mtime))).encode("utf-8"))
    dst = Path(os.environ.get("ProgramData") or r"C:\\ProgramData") / "PulseX" / "npu" / ("%s-%s" % (kind, h.hexdigest()[:16]))
    if not str(dst).isascii():
        sys.exit("PulseX: the NPU cannot load its files from %s (letters outside A-Z) and ProgramData is not plain ASCII "
                 "either - move PulseX to a folder such as C:\\\\PulseX" % src)
    try:
        dst.mkdir(parents=True, exist_ok=True)
        for f in files:
            d = dst / f.name
            if not d.exists() or d.stat().st_size != f.stat().st_size:
                shutil.copy2(f, d)
    except OSError as e:
        sys.exit("PulseX: the NPU cannot load its files from %s (letters outside A-Z), and copying them to %s failed (%s) - "
                 "move PulseX to a folder such as C:\\\\PulseX" % (src, dst, e))
    print("  (the NPU needs its files in a folder with plain letters: using a copy in %s)" % dst, file=sys.stderr, flush=True)
    return dst


BIN = npu_ascii_dir(BIN, "zimage-bin")
QNN_RT = npu_ascii_dir(QNN_RT, "qnn-rt", ("Qnn*.dll", "libQnn*.so", "libqnn*.cat"))
if sys.argv[1:2] == ["--ascii-bin"]:              # zimage.ps1: the folder to start the encoder server from
    print(BIN)
    sys.exit(0)
''')
P.write_text(s, encoding="utf-8")

Q = D / "zimage.ps1"
raw = Q.read_bytes(); crlf = b"\\r\\n" in raw
t = raw.decode("utf-8").replace("\\r\\n", "\\n")
a = """$Bin     = Resolve-CfgPath $Cfg.paths.bin $Models
"""
b = """$Bin     = Resolve-CfgPath $Cfg.paths.bin $Models
# 10-01: the NPU driver only loads from a plain-ASCII folder; zimage.py copies such a bin/ once to ProgramData
if ($Bin -match '[^\\x00-\\x7F]') { $ab = & python (Join-Path $Root 'zimage.py') --ascii-bin 2>$null; if ($LASTEXITCODE -eq 0 -and $ab) { $Bin = "$ab".Trim() } }
"""
if t.count(a) != 1:
    sys.exit("ps1 anchor %d" % t.count(a))
t = t.replace(a, b)
Q.write_bytes((t.replace("\\n", "\\r\\n") if crlf else t).encode("utf-8"))
print("patched")
