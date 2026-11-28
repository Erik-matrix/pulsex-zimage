# 2026-10-01: README note for v0.9 - folder names and the NPU driver's plain-ASCII limit.
import sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "README.md"
s = P.read_text(encoding="utf-8")
if "**Folder names.**" in s:
    sys.exit("already")
a = ("**Configure.** Copy `zimage.example.json` to `zimage.json` and set the paths (`zimage.json` is\n"
     "local and not checked in). `zimage config` lists every path with `[ok]` or `[MISSING]`.")
b = a + r"""

**Folder names.** Paths may contain any letters (å, ä, ö, Ł …): the models, the work files and your user name.
One exception comes from the NPU driver: it only loads its runtime from a folder whose path is plain A–Z. When
`bin/` or the QNN runtime sits in such a folder (for example under `C:\Users\<a name with å/ä/ö>\Downloads`), PulseX
copies it once to `C:\ProgramData\PulseX\npu\` and runs it from there, and says so in one line. To avoid the copy,
keep PulseX in a folder such as `C:\PulseX`."""
if s.count(a) != 1:
    sys.exit("anchor %d" % s.count(a))
P.write_text(s.replace(a, b), encoding="utf-8")
print("ok")
