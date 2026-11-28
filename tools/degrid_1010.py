# 2026-10-10 ("can the QuickSRNet enlargement be fixed so the grid pattern goes away?"): the grid is NOT from
# QuickSRNet - it is in the 512 picture already, from TAEF1 (the tiny decoder; its three x2 upsamplings leave a lattice of
# period 8 px: spectral peaks at k/8 cycles/px up to 16x the full VAE's, the rest of the spectrum 0.9-1.06x). Prototype:
# estimate the period-8 component of the high-passed picture LOCALLY (overlapping windows, per-phase mean) and take it off.
# Judged against the full VAE decoding the SAME latent (decode_latent.py): PSNR before/after, grid peaks before/after,
# and a smooth-area control (the filter must not touch what has no grid).
#   python degrid_1010.py <taef1.png> <fullvae.png> <out_prefix> [window]
import sys

import numpy as np
from PIL import Image


def blur(a, s):
    r = int(3 * s + 0.5)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    p = np.pad(a, ((r, r), (r, r), (0, 0)), mode="reflect")
    t = np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, p)
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 1, t)


def degrid(img, win=32, period=8, sigma=2.0):
    a = img.astype(np.float64)
    hp = a - blur(a, sigma)                      # the grid lives in the high frequencies
    H, W, C = a.shape
    est = np.zeros_like(a)
    wsum = np.zeros((H, W, 1))
    step = win // 2
    hann = np.outer(np.hanning(win + 2)[1:-1], np.hanning(win + 2)[1:-1])[:, :, None]
    for y0 in range(-step, H, step):
        for x0 in range(-step, W, step):
            ys, xs = max(y0, 0), max(x0, 0)
            ye, xe = min(y0 + win, H), min(x0 + win, W)
            if ye - ys < period or xe - xs < period:
                continue
            blk = hp[ys:ye, xs:xe]
            pat = np.zeros((period, period, C))
            for py in range(period):
                for px in range(period):
                    # phases are absolute (the decoder's lattice is anchored at the picture's origin)
                    sub = blk[(py - ys) % period::period, (px - xs) % period::period]
                    pat[py, px] = sub.reshape(-1, C).mean(0)
            pat -= pat.reshape(-1, C).mean(0)          # only the periodic part, not the window's mean
            yy = (np.arange(ys, ye) % period)[:, None]
            xx = (np.arange(xs, xe) % period)[None, :]
            wgt = hann[(ys - y0):(ye - y0), (xs - x0):(xe - x0)]
            est[ys:ye, xs:xe] += pat[yy, xx] * wgt
            wsum[ys:ye, xs:xe] += wgt
    est /= np.maximum(wsum, 1e-9)
    return np.clip(np.round(a - est), 0, 255).astype(np.uint8)


def grid_peaks(img):
    g = img.astype(np.float64).mean(2)
    g -= g.mean()
    H, W = g.shape
    w = np.hanning(H)[:, None] * np.hanning(W)[None, :]
    s = np.abs(np.fft.fft2(g * w))
    tot = 0.0
    for ky in range(8):
        for kx in range(8):
            if ky or kx:
                tot += s[ky * H // 8, kx * W // 8] ** 2
    return float(np.sqrt(tot))


def psnr(a, b):
    m = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 10 * np.log10(255.0 ** 2 / m)


def main():
    t = np.asarray(Image.open(sys.argv[1]).convert("RGB"))
    f = np.asarray(Image.open(sys.argv[2]).convert("RGB"))
    win = int(sys.argv[4]) if len(sys.argv) > 4 else 32
    d = degrid(t, win)
    print("vs full VAE: TAEF1 %.2f dB -> degridded %.2f dB" % (psnr(t, f), psnr(d, f)))
    print("lattice peaks (k/8): full VAE %.0f | TAEF1 %.0f | degridded %.0f" % (grid_peaks(f), grid_peaks(t), grid_peaks(d)))
    gy = np.abs(np.diff(f.astype(np.float64).mean(2), axis=0))[:, :-1] + np.abs(np.diff(f.astype(np.float64).mean(2), axis=1))[:-1]
    smooth = gy < np.percentile(gy, 20)
    ch = np.abs(d.astype(np.float64) - t.astype(np.float64)).mean(2)[:-1, :-1]
    print("change made by the filter: mean %.2f LSB overall, %.2f LSB on the smoothest 20 %% (control)" % (ch.mean(), ch[smooth].mean()))
    Image.fromarray(d).save(sys.argv[3] + "_degrid.png")
    box = (20, 380, 148, 508)
    s = Image.new("RGB", (1556, 512), (40, 40, 40))
    for k, im in enumerate((t, d, f)):
        s.paste(Image.fromarray(im).crop(box).resize((512, 512), Image.NEAREST), (k * 522, 0))
    s.save(sys.argv[3] + "_crop_taef1_degrid_full.png")


if __name__ == "__main__":
    main()
