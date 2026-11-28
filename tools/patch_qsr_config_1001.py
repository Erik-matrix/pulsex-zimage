# 2026-10-01: QuickSRNet as the default upscaler in zimage.json (local) and zimage.example.json (public template).
# Text insertions after anchor lines, so the files keep their layout; each result must still be valid JSON.
import json, sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]
QSR = "C:/PulseCore/models/sr-qnn/qsrl_w8a8/quicksrnetlarge_512x512.onnx"


def ins_after(s, anchor, text):
    if s.count(anchor) != 1:
        sys.exit("anchor %d hits: %r" % (s.count(anchor), anchor[:60]))
    i = s.index(anchor); j = s.index("\n", i) + 1
    return s[:j] + text + s[j:]


for name, helps in (("zimage.json", False), ("zimage.example.json", True)):
    p = D / name
    s = p.read_text(encoding="utf-8")
    if "quicksrnet_x4" in s:
        print(name, "already"); continue
    s = ins_after(s, '    "esrgan_x4": ', '    "quicksrnet_x4": "%s",\n' % QSR)
    s = ins_after(s, '    "upscale_detail": 0.5,', '    "upscale_engine": "quicksrnet",\n    "upscale_detail_quicksrnet": 0.6,\n')
    if helps:
        s = ins_after(s, '    "paths.esrgan_x4": ',
                      '    "paths.quicksrnet_x4": "QuickSRNet-Large w8a8 x4 ONNX (Qualcomm AI Hub) - the default upscaler; another input size is'
                      ' turned into a 512x512 copy next to it on first use (needs pip install onnx). Optional: without it, Real-ESRGAN",\n')
        s = ins_after(s, '    "defaults.upscale_detail": ',
                      '    "defaults.upscale_engine": "the x4 upscaler: quicksrnet (default, 0.06 s on the NPU) or esrgan (Real-ESRGAN, 1.1 s)",\n'
                      '    "defaults.upscale_detail_quicksrnet": "the same mix for QuickSRNet; 0.6 matches ESRGAN 0.5\'s detail, 1.0 overshoots at fine bright lines",\n')
    json.loads(s)
    p.write_text(s, encoding="utf-8")
    print(name, "ok")
