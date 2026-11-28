# 2026-09-30: README + requirements for the UltraReal LoRA (v0.5). Each anchor must hit exactly once.
import sys
from pathlib import Path
D = Path(__file__).resolve().parents[1]
R = D / "README.md"
s = R.read_text(encoding="utf-8")
if "## A LoRA: UltraReal" in s:
    sys.exit("already")


def rep(a, b):
    global s
    if s.count(a) != 1:
        sys.exit("anchor %d hits: %r" % (s.count(a), a[:70]))
    s = s.replace(a, b)


rep("""**Wide 480p** — 848 × 480, the frame size many of the newer video models work in:""",
    """**With the UltraReal LoRA** (see *A LoRA*) — the default size, 512 + upscale, about 14 s each. Typed as is;
the LoRA's trigger word is added by itself:

| | |
|---|---|
| ![A tabby cat in the jungle, with the UltraReal LoRA](docs/examples/ultrareal-cat.jpg) | ![An old sailor on a bench, with the UltraReal LoRA](docs/examples/ultrareal-sailor.jpg) |
| `zimage make "a close up picture of a cat in jungle"` | `zimage make "a old sailor man sitting on a bench with his stick looking into camera with sad eyes"` |

**Wide 480p** — 848 × 480, the frame size many of the newer video models work in:""")

rep("""## Configuration (`zimage.json`)""",
    """## A LoRA: UltraReal (optional)

[Lenovo UltraReal](https://huggingface.co/Danrisi/Lenovo_UltraReal_Z_Image) (Apache-2.0) gives Z-Image-Turbo the
look of a real camera: fur, skin, hands and lens blur like a photograph instead of a smooth rendering. The NPU
engine has no LoRA at run time, so the LoRA is baked into the model once:

1. Download the original transformer of [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo)
   (the `transformer/` folder, about 24.6 GB) and the LoRA (`lenovo_z.safetensors`).
2. Build the model (needs `pip install gguf safetensors torch`; it reads one tensor at a time, so it fits in a
   normal amount of memory):

   ```
   python build_lora_from_fp32.py <transformer folder> <models>\\z-image-turbo-q4_0.gguf <models>\\z-image-turbo-ultrareal06-q4_0.gguf lenovo_z.safetensors 0.6
   ```

3. In `zimage.json` point `paths.dit` at the new file and set `defaults.prompt_prefix` to `"l3n0v0, "` — the
   LoRA's trigger word, then put in front of every prompt automatically. The first image writes a new `.hexpack`.

0.6 is the strength used for the examples; 1.0 is stronger. The LoRA is added to the **original** weights and
quantized to Q4_0 once: adding it to the Q4_0 model directly (`merge_lora_q4.py`, kept for reference) keeps only a
few percent of it, because small changes round back to the same Q4_0 value.

## Configuration (`zimage.json`)""")

rep("""| `enrich.py`, `cues.json` | prompt enrichment |""",
    """| `enrich.py`, `cues.json` | prompt enrichment |
| `build_lora_from_fp32.py` | bakes a LoRA into the Q4_0 model from the original weights (see *A LoRA*); `merge_lora_q4.py` = the route that does not work, kept for reference |""")
R.write_text(s, encoding="utf-8")

Q = D / "requirements.txt"
q = Q.read_text(encoding="utf-8")
if "build_lora_from_fp32" not in q:
    Q.write_text(q.rstrip("\n") + "\n# Only for build_lora_from_fp32.py (baking a LoRA in, see README):\n# gguf\n# safetensors\n", encoding="utf-8")
print("ok")
