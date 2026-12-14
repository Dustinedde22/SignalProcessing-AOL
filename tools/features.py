"""Mirror persis dari js/dsp.js. Dipakai untuk melatih model supaya fitur
di training == fitur di browser. Jika kamu ubah satu, ubah yang lain."""
import numpy as np
from scipy.signal import lfilter, welch

FS = 100
N = 6000
FEATURE_NAMES = [
    "rms", "kurtosis", "zcr", "duration_eff", "t_peak", "decay_ratio",
    "f_dom", "f_centroid", "f_bandwidth", "spec_entropy", "f95",
    "band_1_2", "band_2_5", "band_5_10", "band_ratio",
]


def fit_length(x, n=N):
    out = np.zeros(n)
    m = min(n, len(x))
    out[:m] = x[:m]
    return out


def detrend(x):
    i = np.arange(len(x))
    b, a = np.polyfit(i, x, 1)
    return x - (a + b * i)


def biquad(kind, fc, fs):
    w0 = 2 * np.pi * fc / fs
    cs = np.cos(w0)
    alpha = np.sin(w0) / (2 * np.sqrt(0.5))
    if kind == "hp":
        b = [(1 + cs) / 2, -(1 + cs), (1 + cs) / 2]
    else:
        b = [(1 - cs) / 2, 1 - cs, (1 - cs) / 2]
    a = [1 + alpha, -2 * cs, 1 - alpha]
    return np.array(b) / a[0], np.array(a) / a[0]


def filtfilt(c, x, padlen=300):
    b, a = c
    n = len(x)
    p = min(padlen, n - 1)
    ext = np.concatenate([2 * x[0] - x[p:0:-1], x, 2 * x[-1] - x[-2:-p - 2:-1]])
    y = lfilter(b, a, ext)
    y = lfilter(b, a, y[::-1])[::-1]
    return y[p:p + n]


def bandpass(x, fs=FS, lo=1.0, hi=10.0):
    y = filtfilt(biquad("hp", lo, fs), x)
    return filtfilt(biquad("lp", hi, fs), y)


def normalize_taper(x, alpha=0.1):
    n = len(x)
    mx = np.max(np.abs(x))
    y = x / mx if mx > 0 else x.copy()
    edge = int(np.floor(alpha * n / 2))
    w = np.ones(n)
    if edge > 0:
        i = np.arange(edge)
        w[:edge] = 0.5 * (1 - np.cos(np.pi * i / edge))
        j = np.arange(n - edge, n)
        w[n - edge:] = 0.5 * (1 - np.cos(np.pi * (n - 1 - j) / edge))
    return y * w


def preprocess(raw, fs=FS):
    x = fit_length(np.asarray(raw, dtype=float))
    x = detrend(x)
    x = bandpass(x, fs)
    return normalize_taper(x)


def envelope(x, fs):
    n = len(x)
    w = int(round(fs))
    half = w // 2
    c = np.concatenate([[0.0], np.cumsum(np.abs(x))])
    i = np.arange(n)
    hi = np.minimum(n, i + half)
    lo = np.maximum(0, i - half)
    return (c[hi] - c[lo]) / w


def extract_features(x, fs=FS):
    n = len(x)
    rms = np.sqrt(np.mean(x ** 2))
    d = x - x.mean()
    m2 = np.mean(d ** 2)
    m4 = np.mean(d ** 4)
    kurt = m4 / (m2 ** 2) if m2 > 0 else 0.0
    zcr = np.sum(x[:-1] * x[1:] < -1e-9) / (n - 1)

    env = envelope(x, fs)
    emax = env.max()
    ip = int(np.argmax(env))
    above = np.where(env > 0.1 * emax)[0]
    dur = (above[-1] - above[0] + 1) / fs if emax > 0 and len(above) else 0.0
    t_peak = ip / fs
    tail = env[int(np.floor(2 * n / 3)):]
    decay = tail.mean() / emax if emax > 0 else 0.0

    f, p = welch(x, fs=fs, window="hann", nperseg=256, noverlap=128,
                 detrend="constant", scaling="density")
    m = (f > 0) & (f <= 20)
    f, p = f[m], p[m]
    tot = p.sum()
    fdom = f[np.argmax(p)]
    cen = (f * p).sum() / tot if tot > 0 else 0.0
    bw = np.sqrt(((f - cen) ** 2 * p).sum() / tot) if tot > 0 else 0.0
    q = p / tot if tot > 0 else p
    nz = q > 0
    ent = -(q[nz] * np.log(q[nz])).sum() / np.log(len(f)) if len(f) > 1 else 0.0
    cum = np.cumsum(p)
    f95 = f[np.argmax(cum >= 0.95 * tot)] if tot > 0 else 0.0
    b12 = p[(f >= 1) & (f < 2)].sum() / tot
    b25 = p[(f >= 2) & (f < 5)].sum() / tot
    b510 = p[(f >= 5) & (f < 10)].sum() / tot
    ratio = b510 / (b12 + b25 + 1e-9)
    vals = dict(rms=rms, kurtosis=kurt, zcr=zcr, duration_eff=dur, t_peak=t_peak,
                decay_ratio=decay, f_dom=fdom, f_centroid=cen, f_bandwidth=bw,
                spec_entropy=ent, f95=f95, band_1_2=b12, band_2_5=b25,
                band_5_10=b510, band_ratio=ratio)
    return np.array([vals[k] for k in FEATURE_NAMES], dtype=float)


def signal_to_features(raw, fs=FS):
    return extract_features(preprocess(raw, fs), fs)
