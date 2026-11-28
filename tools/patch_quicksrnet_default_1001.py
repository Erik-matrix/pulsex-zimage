# 2026-10-01 ("Ja, gör QuickSRNet 0,6 till förval"): the 512 -> 1024 upscaler has two engines.
#   quicksrnet (default): QuickSRNet-Large w8a8 x4, 0.06 s on the NPU (ESRGAN 1.10 s); mixed 0.6 with a Lanczos of the
#     512 it matches ESRGAN 0.5's detail with truer colour and less "painted" skin (tools/sr_compare_1001.py)
#   esrgan: Real-ESRGAN x4 as before (upscale_detail 0.5)
# paths.quicksrnet_x4 is OPTIONAL (a zimage.json without it keeps working, with ESRGAN and a one-line notice);
# --upscaler quicksrnet|esrgan on the command line and in the REPL (sticky there), defaults.upscale_engine and
# defaults.upscale_detail_quicksrnet in zimage.json.
import sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "zimage.py"
s = P.read_text(encoding="utf-8")
if "UPSCALE_ENGINE" in s:
    sys.exit("already patched")


def rep(a, b, n=1):
    global s
    if s.count(a) != n:
        sys.exit("anchor %d hits (want %d): %r" % (s.count(a), n, a[:90]))
    s = s.replace(a, b)


rep('''             "upscale_detail": 0.5, "pack_cache": True, "npu_weight_budget_mb": 0}''',
    '''             "upscale_detail": 0.5, "pack_cache": True, "npu_weight_budget_mb": 0,
             "upscale_engine": "quicksrnet", "upscale_detail_quicksrnet": 0.6}''')
rep('''ESRGAN = PATHS["esrgan_x4"]''',
    '''ESRGAN = PATHS["esrgan_x4"]
QSR    = PATHS.get("quicksrnet_x4")          # 10-01: optional - without it the upscaler is ESRGAN''')

# the engine switch, the QuickSRNet session, and upscale_x4 for both
rep('''def upscale_x4(im, target):
    """512 x 512 RGB (uint8) -> Real-ESRGAN x4 -> 2048 -> Lanczos -> target. Measured 09-27:''',
    '''# 10-01: two x4 upscalers. quicksrnet (default) = QuickSRNet-Large w8a8, one pass, 0.06 s on the NPU; esrgan = the
# Real-ESRGAN above (1.1 s). Same 512 images side by side (tools/sr_compare_1001.py): QuickSRNet mixed 0.6 with the
# Lanczos has ESRGAN 0.5's detail (Laplace 547 vs 571, 231 vs 230), colour within 0.5 % (ESRGAN -1.5 % green/blue),
# skin and beards less painted, a little more grain; pure QuickSRNet (1.0) overshoots at bright whiskers.
UPSCALERS = {"quicksrnet": "QuickSRNet", "esrgan": "Real-ESRGAN"}
UPSCALE_ENGINE = "esrgan"
_QSR = None
_QSR_NOTE = [False]


def set_upscaler(name):
    """Choose the engine; quicksrnet falls back to esrgan (with one notice) when paths.quicksrnet_x4 is missing."""
    global UPSCALE_ENGINE
    name = str(name).lower()
    if name not in UPSCALERS:
        raise ValueError("upscaler: quicksrnet or esrgan, not %r" % name)
    if name == "quicksrnet" and not (QSR and QSR.exists()):
        if not _QSR_NOTE[0]:
            print("  " + C_DIM + "(QuickSRNet not found (paths.quicksrnet_x4) - upscaling with Real-ESRGAN)" + C_OFF, flush=True)
            _QSR_NOTE[0] = True
        name = "esrgan"
    UPSCALE_ENGINE = name
    return name


def _qsr_model_512(p):
    """The QuickSRNet ONNX with a 512 x 512 input. The net is conv-only, so another size is the same graph with other
    I/O dims: made once next to it (needs the onnx package); a model that already is 512 x 512 is used as it is."""
    try:
        import onnx
    except ImportError:
        return p
    m = onnx.load(str(p), load_external_data=False)
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    if dims[2:] == [512, 512]:
        return p
    q = p.with_name("quicksrnetlarge_512x512.onnx")
    if not q.exists():
        m = onnx.load(str(p))
        for io, (h, w) in ((m.graph.input[0], (512, 512)), (m.graph.output[0], (2048, 2048))):
            d = io.type.tensor_type.shape.dim; d[2].dim_value = h; d[3].dim_value = w
        del m.graph.value_info[:]                                # shapes re-inferred for the new size
        onnx.save(onnx.shape_inference.infer_shapes(m), str(q))
    return q


def qsr_session():
    """QuickSRNet-Large w8a8 via ONNX Runtime's QNN EP (uint8 in, uint8 out). The CPU EP may take the few
    DequantizeLinear of CONSTANTS in these AI Hub graphs; all compute is one QNN node (as in ltx_video)."""
    global _QSR
    with _ESR_LOCK:
        if _QSR is None:
            import onnxruntime as ort
            try:
                ort.disable_telemetry_events()
            except Exception:
                pass
            for d in (QNN_RT, Path(ort.__file__).parent / "capi"):
                if d.is_dir():
                    os.add_dll_directory(str(d))
            _QSR = ort.InferenceSession(str(_qsr_model_512(QSR)), ort.SessionOptions(),
                                        providers=["QNNExecutionProvider", "CPUExecutionProvider"],
                                        provider_options=[{"backend_path": str(QNN_RT / "QnnHtp.dll"),
                                                           "htp_performance_mode": "burst"}, {}])
        return _QSR


def upscaler_ready():
    return (_QSR if UPSCALE_ENGINE == "quicksrnet" else _ESR) is not None


def upscaler_prewarm():
    """Open the chosen upscaler's session in the background while the DiT runs."""
    import threading
    th = threading.Thread(target=qsr_session if UPSCALE_ENGINE == "quicksrnet" else esrgan_session, daemon=True)
    th.start()
    return th


def upscaler_release():
    """REPL: let go of both sessions after use (ESRGAN holds ~0.9 GB committed); reopened behind the next DiT."""
    global _QSR
    with _ESR_LOCK:
        _QSR = None
    esrgan_release()


def upscale_x4(im, target):
    """512 x 512 RGB (uint8) -> x4 (QuickSRNet or Real-ESRGAN, see UPSCALE_ENGINE) -> 2048 -> Lanczos -> target,
    mixed with a plain Lanczos of the 512 (upscale_detail_quicksrnet / upscale_detail)."""
    from PIL import Image
    if im.shape[0] != 512 or im.shape[1] != 512:
        raise ValueError("the x4 upscaler takes a 512 x 512 image, got %dx%d" % (im.shape[1], im.shape[0]))
    if UPSCALE_ENGINE != "quicksrnet":
        return upscale_x4_esrgan(im, target)
    sess = qsr_session()
    y = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(im.transpose(2, 0, 1)[None])})[0]
    img = Image.fromarray(np.ascontiguousarray(y[0].transpose(1, 2, 0)), "RGB")
    if target != img.size[0]:
        img = img.resize((target, target), Image.LANCZOS)
    d = float(DEFAULTS.get("upscale_detail_quicksrnet", 0.6))
    if d >= 1.0:
        return np.asarray(img)
    soft = np.asarray(Image.fromarray(im, "RGB").resize((target, target), Image.LANCZOS), dtype=np.float32)
    return np.clip(np.rint(d * np.asarray(img, dtype=np.float32) + (1.0 - d) * soft), 0, 255).astype(np.uint8)


def upscale_x4_esrgan(im, target):
    """512 x 512 RGB (uint8) -> Real-ESRGAN x4 -> 2048 -> Lanczos -> target. Measured 09-27:''')

# REPL help + options
rep('''    print("    " + Y + "--up" + O + " / " + Y + "--noup" + O + "     512 + Real-ESRGAN x4 -> " + str(a.upscale_to)
          + " on/off (now " + ("on" if a.upscale else "off") + ")")''',
    '''    print("    " + Y + "--up" + O + " / " + Y + "--noup" + O + "     512 + x4 upscaler -> " + str(a.upscale_to)
          + " on/off (now " + ("on" if a.upscale else "off") + ")")
    print("    " + Y + "--upscaler quicksrnet|esrgan" + O + "  which x4 upscaler (now " + UPSCALERS[UPSCALE_ENGINE] + ")")''')
rep('''                if w in ("--noup", "--no-upscale"):
                    up = False; k += 1; continue''',
    '''                if w in ("--noup", "--no-upscale"):
                    up = False; k += 1; continue
                if w == "--upscaler":                                     # 10-01: stays until changed
                    try:
                        was = UPSCALE_ENGINE
                        now = set_upscaler(words[k + 1] if k + 1 < len(words) else "")
                        if now != was:
                            upscaler_release()
                        print("  " + D + "upscaler: " + UPSCALERS[now] + O)
                    except ValueError:
                        print("  " + Y + "--upscaler" + O + " takes quicksrnet or esrgan - keeping " + UPSCALERS[UPSCALE_ENGINE] + ".")
                    k += 2; continue''')
rep('''                if do_up and _ESR is None:
                    esrgan_prewarm()                          # sessionsstarten doljs bakom DiT:n''',
    '''                if do_up and not upscaler_ready():
                    upscaler_prewarm()                        # sessionsstarten doljs bakom DiT:n''')
rep('''                    st.done("upscale x4         (Real-ESRGAN, NPU)", t, "512 -> 2048 -> %d" % a.upscale_to)
                    esrgan_release()                          # ~0,9 GB tillbaka; ateroppnas bakom nasta DiT''',
    '''                    st.done("upscale x4         (%s, NPU)" % UPSCALERS[UPSCALE_ENGINE], t, "512 -> 2048 -> %d" % a.upscale_to)
                    upscaler_release()                        # ESRGAN ~0,9 GB tillbaka; ateroppnas bakom nasta DiT''')
# one-shot path
rep('''        if do_up:
            esrgan_prewarm()          # ~1 s sessionsstart doljs bakom DiT:n''',
    '''        if do_up:
            upscaler_prewarm()        # ~1 s sessionsstart doljs bakom DiT:n''')
rep('''            st.done("upscale x4         (Real-ESRGAN, NPU)", t, "512 -> 2048 -> %d" % a.upscale_to)
        # Utan -Out''',
    '''            st.done("upscale x4         (%s, NPU)" % UPSCALERS[UPSCALE_ENGINE], t, "512 -> 2048 -> %d" % a.upscale_to)
        # Utan -Out''')
# argparse + the engine is set once the options are known
rep('''    ap.add_argument("--no-upscale", dest="upscale", action="store_false", help="keep the 512 image as it is")''',
    '''    ap.add_argument("--no-upscale", dest="upscale", action="store_false", help="keep the 512 image as it is")
    ap.add_argument("--upscaler", default=str(DEFAULTS.get("upscale_engine", "quicksrnet")), choices=tuple(UPSCALERS),
                    help="the x4 upscaler: quicksrnet (default, 0.06 s) or esrgan (Real-ESRGAN, 1.1 s)")''')
rep('''    if a.upscale:
        need += [ESRGAN, QNN_RT]''',
    '''    set_upscaler(a.upscaler)
    if a.upscale:
        need += [QSR if UPSCALE_ENGINE == "quicksrnet" else ESRGAN, QNN_RT]''')
# the cache drop also drops the QuickSRNet file
rep('''    files = [str(DIT)] + [f for f in [str(ESRGAN).replace(".wrap.onnx", "")] if Path(f).exists()]''',
    '''    files = [str(DIT)] + [f for f in [str(ESRGAN).replace(".wrap.onnx", ""), str(QSR) if QSR else ""] if f and Path(f).exists()]''')
P.write_text(s, encoding="utf-8")
print("patched")
