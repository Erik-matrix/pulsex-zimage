# 09-28 ("rensa SDXL ... och gamla ZImage ... plus andra gamla testfiler som ar foraldrade").
# D: ar ett FLYTTBART kort utan papperskorg: dar flyttas allt till D:\_att_radera (samma volym = ren
# omdopning) och anvandaren raderar mappen sjalv. C: har papperskorg: SDXL-appens modeller dit.
# Karantanfortecknngen (ursprung -> ny plats) ligger i D:\_att_radera\FLYTTAT.txt.
$ErrorActionPreference = 'Stop'
$Q = 'D:\_att_radera'
New-Item -ItemType Directory -Force $Q | Out-Null
$log = Join-Path $Q 'FLYTTAT.txt'
$d = @(
    'D:\models\sdxl-qnn',
    'D:\PulseCore\models\zImage_bf16',
    'D:\models\_archive_zimage_bf16',
    'D:\models\_archive_zimage_w8cache',
    'D:\models\z-image-turbo-int8-from-bf16.safetensors',
    'D:\models\zImage_encoder_sd',
    'D:\PulseCore\scratch\_zimage_bf16',
    'D:\PulseCore\scratch\_offload_512',
    'D:\PulseCore\scratch\_offload_1024',
    'D:\prov\2026-09-26_flash',
    'D:\prov\2026-09-24_fresh-golden',
    'D:\prov\2026-09-27_dsp',
    'D:\prov\2026-09-25_fa-bc-sweep',
    'D:\prov\2026-09-27_w2',
    'D:\prov\2026-09-22_zimage-gguf\z-image-turbo-q4_0.gguf'
)
$total = 0
foreach ($p in $d) {
    $i = Get-Item $p -Force -ErrorAction SilentlyContinue
    if (-not $i) { "saknas: $p"; continue }
    if ($i.LinkType) { "HOPPAR OVER lank: $p -> $($i.Target)"; continue }   # aldrig genom en junction
    $sz = if ($i.PSIsContainer) { (Get-ChildItem $p -Recurse -File -Force | Measure-Object Length -Sum).Sum } else { $i.Length }
    $dst = Join-Path $Q ($p.Substring(3) -replace '\\', '__')
    Move-Item -LiteralPath $p -Destination $dst
    Add-Content $log ('{0,8:N2} GB  {1}  ->  {2}' -f ($sz / 1GB), $p, $dst)
    $total += $sz
    '{0,8:N2} GB  flyttad  {1}' -f ($sz / 1GB), $p
}
'D: totalt i karantan: {0:N1} GB' -f ($total / 1GB)

# C:\PulseCore\models\sdxl-qnn: allt utom ESRGAN (som PulseX anvander) till papperskorgen
Add-Type -AssemblyName Microsoft.VisualBasic
$keep = 'esrgan_x4.bin', 'esrgan_x4.bin.wrap.onnx', 'esrgan_x4.bin.iomap.json'
$ctot = 0
Get-ChildItem 'C:\PulseCore\models\sdxl-qnn' -File | Where-Object { $keep -notcontains $_.Name } | ForEach-Object {
    $ctot += $_.Length
    [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($_.FullName, 'OnlyErrorDialogs', 'SendToRecycleBin')
}
'C: till papperskorgen: {0:N1} GB (ESRGAN kvar: {1})' -f ($ctot / 1GB), ((Get-ChildItem 'C:\PulseCore\models\sdxl-qnn' -File).Name -join ', ')
