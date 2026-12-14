"""Membuat 4 sinyal SINTETIS (bukan data nyata Llaima) untuk demo.
Karakter mengikuti ringkasan EDA: VT impulsif pita lebar, LP meluruh frekuensi rendah,
TR kontinu pita sempit, TC frekuensi rendah dengan energi menyebar dan durasi panjang.
Jalankan: python tools/make_samples.py"""
import os
import numpy as np
from scipy.signal import butter, sosfiltfilt

FS, N = 100, 6000
rng = np.random.default_rng(7)
t = np.arange(N) / FS


def bp(x, lo, hi):
    return sosfiltfilt(butter(2, [lo, hi], btype="band", fs=FS, output="sos"), x)


def finish(x, active_s=None):
    x = bp(x, 1, 10)
    if active_s is not None:
        x[int(active_s * FS):] = 0.0
    return x / np.max(np.abs(x))


def vt():
    t0 = 3.0
    env = np.where(t >= t0, np.exp(-(t - t0) / 1.2), 0.0)
    x = bp(rng.standard_normal(N), 2.5, 9.5) * env
    x += 0.6 * np.sin(2 * np.pi * 5.1 * t) * env
    return finish(x, active_s=14)


def lp():
    t0 = 4.0
    env = np.where(t >= t0, np.exp(-(t - t0) / 4.5), 0.0)
    x = (np.sin(2 * np.pi * 2.3 * t) + 0.4 * np.sin(2 * np.pi * 4.6 * t + 1.0)) * env
    x += 0.5 * bp(rng.standard_normal(N), 1, 4) * env
    return finish(x, active_s=28)


def tr():
    mod = 0.7 + 0.3 * np.sin(2 * np.pi * t / 17.0)
    x = bp(rng.standard_normal(N), 1.0, 3.0) * mod
    x += 0.5 * np.sin(2 * np.pi * 1.6 * t + 0.4 * np.sin(2 * np.pi * t / 9.0))
    return finish(x)


def tc():
    p = np.where(t >= 6, np.minimum(1.0, (t - 6) / 1.5), 0.0) * np.exp(-np.maximum(0, t - 6) / 25.0)
    s = np.where(t >= 16, np.minimum(1.0, (t - 16) / 3.0), 0.0) * np.exp(-np.maximum(0, t - 16) / 20.0)
    x = bp(rng.standard_normal(N), 1, 8.6) * (0.5 * p + 0.5 * s)
    x += 0.9 * np.sin(2 * np.pi * 1.6 * t) * s
    return finish(x, active_s=52)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "..", "samples")
    os.makedirs(out, exist_ok=True)
    for name, fn in [("VT", vt), ("LP", lp), ("TR", tr), ("TC", tc)]:
        np.savetxt(os.path.join(out, f"sample_{name}.csv"), fn(), fmt="%.6f", header="amplitude", comments="")
    print("ok")
