# 2026-09-30: English headers for the two LoRA scripts before they go to the public repo (they began with a quoted
# request in Swedish and pointed at an internal note). Code below the header is untouched.
import sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]

NEW = {
    "build_lora_from_fp32.py": (
        "# build_lora_from_fp32.py - bake a Z-Image-Turbo LoRA into the NPU model the RIGHT way: add it to the ORIGINAL\n"
        "# fp32 weights (Tongyi-MAI/Z-Image-Turbo, transformer/ folder) and quantize to Q4_0 ONCE.\n"
        "# Why not simply add the LoRA to the Q4_0 model (merge_lora_q4.py): those weights already sit on the Q4_0 grid,\n"
        "# and deltas far below half a step round straight back - attention and FFN kept about 3 % of the LoRA. From fp32\n"
        "# the rounding is dithered, so the LoRA survives on average.\n",
        "# ONLY in the LoRA. Guard:"),
    "merge_lora_q4.py": (
        "# merge_lora_q4.py - KEPT FOR REFERENCE, DO NOT USE: use build_lora_from_fp32.py. Adding a LoRA to weights that\n"
        "# are already Q4_0 keeps only a few percent of it (small deltas round back to the same Q4_0 value).\n"
        "# What it does: bake a Z-Image-Turbo LoRA straight into the Q4_0 DiT GGUF (the NPU engine has no runtime LoRA path):\n",
        "#   W' = dequant_Q4_0(W)"),
}
for name, (head, keep_from) in NEW.items():
    p = D / name
    s = p.read_text(encoding="utf-8")
    if s.startswith(head):
        print(name, "already"); continue
    i = s.find(keep_from)
    if i < 0:
        sys.exit("%s: anchor %r not found" % (name, keep_from))
    j = s.rfind("\n", 0, i) + 1              # start of the line that holds the anchor
    if name == "build_lora_from_fp32.py":
        # keep from "# Only the tensors the LoRA touches" (the line after the old why-paragraph)
        j = s.find("# Only the tensors the LoRA touches")
        if j < 0:
            sys.exit("build: 'Only the tensors' line not found")
    p.write_text(head + s[j:], encoding="utf-8")
    print(name, "rewritten")
