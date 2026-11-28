# 2026-10-01: zimage.ps1 knows the two upscalers: -Upscaler quicksrnet|esrgan, help/config/version texts.
import sys
from pathlib import Path
P = Path(__file__).resolve().parents[1] / "zimage.ps1"
raw = P.read_bytes()
crlf = b"\r\n" in raw
s = raw.decode("utf-8").replace("\r\n", "\n")
if "$Upscaler" in s:
    sys.exit("already patched")


def rep(a, b):
    global s
    if s.count(a) != 1:
        sys.exit("anchor %d hits: %r" % (s.count(a), a[:80]))
    s = s.replace(a, b)


rep("""    [Alias('NoUp')] [switch] $NoUpscale,
""", """    [Alias('NoUp')] [switch] $NoUpscale,
    [ValidateSet('', 'quicksrnet', 'esrgan')] [string] $Upscaler = '',
""")
rep("""$Esrgan  = Resolve-CfgPath $Cfg.paths.esrgan_x4 $Models
""", """$Esrgan  = Resolve-CfgPath $Cfg.paths.esrgan_x4 $Models
$Qsr     = if ($Cfg.paths.quicksrnet_x4) { Resolve-CfgPath $Cfg.paths.quicksrnet_x4 $Models } else { '' }   # 10-01: optional
$UpEngine = if ($Upscaler) { $Upscaler } elseif ($Cfg.defaults.upscale_engine) { [string] $Cfg.defaults.upscale_engine } else { 'quicksrnet' }
if ($UpEngine -eq 'quicksrnet' -and -not ($Qsr -and (Test-Path $Qsr))) { $UpEngine = 'esrgan' }
$UpName  = if ($UpEngine -eq 'quicksrnet') { 'QuickSRNet' } else { 'Real-ESRGAN' }
""")
rep("""        @('(default)',       '512, then Real-ESRGAN x4 -> 1024',               '~19 s'),""",
    """        @('(default)',       "512, then $UpName x4 -> 1024",                   '~19 s'),""")
rep("""        @('-NoUp',              'keep the plain 512 image (no x4 upscaler)',         $(if ($Upscale) { 'upscaler now on' } else { 'upscaler now off' })),""",
    """        @('-NoUp',              'keep the plain 512 image (no x4 upscaler)',         $(if ($Upscale) { 'upscaler now on' } else { 'upscaler now off' })),
        @('-Upscaler <name>',   'quicksrnet (fast, default) or esrgan (Real-ESRGAN)', "now $UpEngine"),""")
rep("""if ($Upscale) { $common += '--upscale' } else { $common += '--no-upscale' }
""", """if ($Upscale) { $common += '--upscale' } else { $common += '--no-upscale' }
if ($Upscaler) { $common += @('--upscaler', $Upscaler) }
""")
rep("""                          @('decoder full', $VaeFull), @('upscaler x4', $Esrgan), @('QNN runtime', $QnnRt),""",
    """                          @('decoder full', $VaeFull), @('upscaler QSR', $(if ($Qsr) { $Qsr } else { '(not set)' })),
                          @('upscaler ESR', $Esrgan), @('QNN runtime', $QnnRt),""")
rep("""        W ("  size {0} | upscale {1} -> {2} | steps {3} | seed {4} | quality {5} | decoder {6} | encoder {7} | port {8}" -f `
            $D.size, $(if ($D.upscale) { 'on' } else { 'off' }), $D.upscale_to, $D.steps, $D.seed, $D.quality, $D.vae, $EncoderOn, $Port)""",
    """        W ("  size {0} | upscale {1} -> {2} ({9}) | steps {3} | seed {4} | quality {5} | decoder {6} | encoder {7} | port {8}" -f `
            $D.size, $(if ($D.upscale) { 'on' } else { 'off' }), $D.upscale_to, $D.steps, $D.seed, $D.quality, $D.vae, $EncoderOn, $Port, $UpName)""")
rep("""'  (Z-Image-Turbo Q4_0 + Qwen3-4B Q4_0 + Real-ESRGAN x4, ggml-hexagon / HTP0)'""",
    """"  (Z-Image-Turbo Q4_0 + Qwen3-4B Q4_0 + $UpName x4, ggml-hexagon / HTP0)\"""")
out = s.replace("\n", "\r\n") if crlf else s
P.write_bytes(out.encode("utf-8"))
print("patched (crlf=%s)" % crlf)
