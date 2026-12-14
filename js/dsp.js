(function (root) {
  'use strict';

  const FS = 100;
  const N = 6000;
  const FEATURE_NAMES = [
    'rms', 'kurtosis', 'zcr', 'duration_eff', 't_peak', 'decay_ratio',
    'f_dom', 'f_centroid', 'f_bandwidth', 'spec_entropy', 'f95',
    'band_1_2', 'band_2_5', 'band_5_10', 'band_ratio'
  ];

  function parseSignal(text) {
    const vals = [];
    const lines = text.split(/\r?\n/);
    for (const line of lines) {
      const toks = line.split(/[,;\t ]+/).filter(function (s) { return s.length; });
      if (!toks.length) continue;
      const v = Number(toks[toks.length - 1]);
      if (Number.isFinite(v)) vals.push(v);
    }
    return Float64Array.from(vals);
  }

  function fitLength(x, n) {
    const out = new Float64Array(n);
    const m = Math.min(n, x.length);
    for (let i = 0; i < m; i++) out[i] = x[i];
    return { x: out, cropped: x.length > n, padded: x.length < n, originalLength: x.length };
  }

  function trailingFlat(x, fs) {
    let k = 0;
    for (let i = x.length - 1; i >= 0; i--) {
      if (Math.abs(x[i]) <= 1e-12) k++; else break;
    }
    return { samples: k, seconds: k / fs };
  }

  function qualityCheck(x) {
    let mx = 0, mean = 0;
    for (let i = 0; i < x.length; i++) { mx = Math.max(mx, Math.abs(x[i])); mean += x[i]; }
    mean /= x.length;
    let v = 0;
    for (let i = 0; i < x.length; i++) v += (x[i] - mean) * (x[i] - mean);
    v /= x.length;
    if (x.length < 256) return { ok: false, reason: 'Sinyal terlalu pendek (min 256 sampel).' };
    if (mx === 0 || v === 0) return { ok: false, reason: 'Sinyal datar / semua nol.' };
    return { ok: true, reason: '' };
  }

  function detrend(x) {
    const n = x.length;
    let sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < n; i++) { sx += i; sy += x[i]; sxx += i * i; sxy += i * x[i]; }
    const b = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    const a = (sy - b * sx) / n;
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) out[i] = x[i] - (a + b * i);
    return out;
  }

  function biquad(type, fc, fs) {
    const w0 = 2 * Math.PI * fc / fs;
    const cs = Math.cos(w0);
    const alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
    let b0, b1, b2;
    if (type === 'hp') {
      b0 = (1 + cs) / 2; b1 = -(1 + cs); b2 = (1 + cs) / 2;
    } else {
      b0 = (1 - cs) / 2; b1 = 1 - cs; b2 = (1 - cs) / 2;
    }
    const a0 = 1 + alpha, a1 = -2 * cs, a2 = 1 - alpha;
    return { b: [b0 / a0, b1 / a0, b2 / a0], a: [1, a1 / a0, a2 / a0] };
  }

  function lfilter(c, x) {
    const n = x.length;
    const y = new Float64Array(n);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (let i = 0; i < n; i++) {
      const v = c.b[0] * x[i] + c.b[1] * x1 + c.b[2] * x2 - c.a[1] * y1 - c.a[2] * y2;
      x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
    }
    return y;
  }

  function reverse(x) {
    const n = x.length, y = new Float64Array(n);
    for (let i = 0; i < n; i++) y[i] = x[n - 1 - i];
    return y;
  }

  function filtfilt(c, x, padlen) {
    const n = x.length;
    const p = Math.min(padlen, n - 1);
    const ext = new Float64Array(n + 2 * p);
    for (let i = 0; i < p; i++) ext[i] = 2 * x[0] - x[p - i];
    for (let i = 0; i < n; i++) ext[p + i] = x[i];
    for (let i = 0; i < p; i++) ext[p + n + i] = 2 * x[n - 1] - x[n - 2 - i];
    let y = lfilter(c, ext);
    y = reverse(lfilter(c, reverse(y)));
    return y.slice(p, p + n);
  }

  function bandpass(x, fs, lo, hi) {
    const hp = biquad('hp', lo, fs);
    const lp = biquad('lp', hi, fs);
    let y = filtfilt(hp, x, 300);
    y = filtfilt(lp, y, 300);
    return y;
  }

  function normalizeTaper(x, alpha) {
    const n = x.length;
    let mx = 0;
    for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(x[i]));
    const y = new Float64Array(n);
    const edge = Math.floor(alpha * n / 2);
    for (let i = 0; i < n; i++) {
      let w = 1;
      if (edge > 0) {
        if (i < edge) w = 0.5 * (1 - Math.cos(Math.PI * i / edge));
        else if (i >= n - edge) w = 0.5 * (1 - Math.cos(Math.PI * (n - 1 - i) / edge));
      }
      y[i] = (mx > 0 ? x[i] / mx : x[i]) * w;
    }
    return y;
  }

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = -2 * Math.PI / len;
      const wr = Math.cos(ang), wi = Math.sin(ang);
      const half = len >> 1;
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < half; k++) {
          const a = i + k, b = a + half;
          const vr = re[b] * cr - im[b] * ci;
          const vi = re[b] * ci + im[b] * cr;
          re[b] = re[a] - vr; im[b] = im[a] - vi;
          re[a] += vr; im[a] += vi;
          const ncr = cr * wr - ci * wi;
          ci = cr * wi + ci * wr;
          cr = ncr;
        }
      }
    }
  }

  function hannPeriodic(n) {
    const w = new Float64Array(n);
    for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n);
    return w;
  }

  function welch(x, fs, nperseg, noverlap) {
    const n = x.length, step = nperseg - noverlap;
    const win = hannPeriodic(nperseg);
    let sumw2 = 0;
    for (let i = 0; i < nperseg; i++) sumw2 += win[i] * win[i];
    const nf = nperseg / 2 + 1;
    const psd = new Float64Array(nf);
    const re = new Float64Array(nperseg), im = new Float64Array(nperseg);
    let nseg = 0;
    for (let s = 0; s + nperseg <= n; s += step) {
      let mean = 0;
      for (let i = 0; i < nperseg; i++) mean += x[s + i];
      mean /= nperseg;
      for (let i = 0; i < nperseg; i++) { re[i] = (x[s + i] - mean) * win[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k < nf; k++) {
        let p = (re[k] * re[k] + im[k] * im[k]) / (fs * sumw2);
        if (k > 0 && k < nf - 1) p *= 2;
        psd[k] += p;
      }
      nseg++;
    }
    const freqs = new Float64Array(nf);
    for (let k = 0; k < nf; k++) { psd[k] /= nseg; freqs[k] = k * fs / nperseg; }
    return { freqs: freqs, psd: psd };
  }

  function stft(x, fs, nperseg, hop, maxHz) {
    const win = hannPeriodic(nperseg);
    const nf = nperseg / 2 + 1;
    const maxBin = Math.min(nf - 1, Math.floor(maxHz * nperseg / fs));
    const frames = Math.floor((x.length - nperseg) / hop) + 1;
    const data = new Float32Array(frames * (maxBin + 1));
    const re = new Float64Array(nperseg), im = new Float64Array(nperseg);
    let peak = 0;
    for (let f = 0; f < frames; f++) {
      const s = f * hop;
      for (let i = 0; i < nperseg; i++) { re[i] = x[s + i] * win[i]; im[i] = 0; }
      fft(re, im);
      for (let k = 0; k <= maxBin; k++) {
        const p = re[k] * re[k] + im[k] * im[k];
        data[f * (maxBin + 1) + k] = p;
        if (p > peak) peak = p;
      }
    }
    const db = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) db[i] = 10 * Math.log10((data[i] + 1e-12 * (peak || 1)) / (peak || 1));
    return { db: db, frames: frames, bins: maxBin + 1, hz: maxBin * fs / nperseg, duration: x.length / fs };
  }

  function envelope(x, fs) {
    const n = x.length;
    const w = Math.round(fs);
    const half = Math.floor(w / 2);
    const c = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) c[i + 1] = c[i] + Math.abs(x[i]);
    const env = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const hi = Math.min(n, i + half), lo = Math.max(0, i - half);
      env[i] = (c[hi] - c[lo]) / w;
    }
    return env;
  }

  function extractFeatures(x, fs) {
    const n = x.length;
    let ss = 0;
    for (let i = 0; i < n; i++) ss += x[i] * x[i];
    const rms = Math.sqrt(ss / n);

    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let m2 = 0, m4 = 0;
    for (let i = 0; i < n; i++) { const d = x[i] - mean; m2 += d * d; m4 += d * d * d * d; }
    m2 /= n; m4 /= n;
    const kurtosis = m2 > 0 ? m4 / (m2 * m2) : 0;

    let zc = 0;
    for (let i = 1; i < n; i++) if (x[i - 1] * x[i] < -1e-9) zc++;
    const zcr = zc / (n - 1);

    const env = envelope(x, fs);
    let emax = 0, ip = 0;
    for (let i = 0; i < n; i++) if (env[i] > emax) { emax = env[i]; ip = i; }
    let first = -1, last = -1;
    for (let i = 0; i < n; i++) if (env[i] > 0.1 * emax) { if (first < 0) first = i; last = i; }
    const durationEff = emax > 0 && first >= 0 ? (last - first + 1) / fs : 0;
    const tPeak = ip / fs;
    let tail = 0, cnt = 0;
    for (let i = Math.floor(2 * n / 3); i < n; i++) { tail += env[i]; cnt++; }
    const decayRatio = emax > 0 ? (tail / cnt) / emax : 0;

    const wp = welch(x, fs, 256, 128);
    let tot = 0;
    const idx = [];
    for (let k = 0; k < wp.freqs.length; k++) {
      if (wp.freqs[k] > 0 && wp.freqs[k] <= 20) { idx.push(k); tot += wp.psd[k]; }
    }
    let fdom = 0, pmax = -1;
    let cen = 0;
    for (const k of idx) { cen += wp.freqs[k] * wp.psd[k]; if (wp.psd[k] > pmax) { pmax = wp.psd[k]; fdom = wp.freqs[k]; } }
    cen = tot > 0 ? cen / tot : 0;
    let bw = 0, ent = 0, b12 = 0, b25 = 0, b510 = 0;
    for (const k of idx) {
      const f = wp.freqs[k], p = wp.psd[k];
      bw += (f - cen) * (f - cen) * p;
      if (tot > 0 && p > 0) { const q = p / tot; ent -= q * Math.log(q); }
      if (f >= 1 && f < 2) b12 += p;
      else if (f >= 2 && f < 5) b25 += p;
      else if (f >= 5 && f < 10) b510 += p;
    }
    bw = tot > 0 ? Math.sqrt(bw / tot) : 0;
    ent = idx.length > 1 ? ent / Math.log(idx.length) : 0;
    let f95 = 0, cum = 0;
    for (const k of idx) { cum += wp.psd[k]; if (cum >= 0.95 * tot) { f95 = wp.freqs[k]; break; } }
    if (tot > 0) { b12 /= tot; b25 /= tot; b510 /= tot; }
    const bandRatio = b510 / (b12 + b25 + 1e-9);

    const vals = {
      rms: rms, kurtosis: kurtosis, zcr: zcr, duration_eff: durationEff, t_peak: tPeak,
      decay_ratio: decayRatio, f_dom: fdom, f_centroid: cen, f_bandwidth: bw,
      spec_entropy: ent, f95: f95, band_1_2: b12, band_2_5: b25, band_5_10: b510, band_ratio: bandRatio
    };
    return { names: FEATURE_NAMES, values: FEATURE_NAMES.map(function (k) { return vals[k]; }), map: vals, psd: wp };
  }

  function process(rawIn, fs) {
    const fit = fitLength(rawIn, N);
    const raw = fit.x;
    const q = qualityCheck(raw);
    const flat = trailingFlat(raw, fs);
    if (!q.ok) return { ok: false, reason: q.reason, fit: fit, flat: flat };
    const dt = detrend(raw);
    const bp = bandpass(dt, fs, 1, 10);
    const proc = normalizeTaper(bp, 0.1);
    const feats = extractFeatures(proc, fs);
    const spec = stft(proc, fs, 128, 16, 15);
    return { ok: true, fit: fit, flat: flat, raw: raw, filtered: proc, features: feats, spec: spec, fs: fs };
  }

  const API = {
    FS: FS, N: N, FEATURE_NAMES: FEATURE_NAMES, parseSignal: parseSignal, fitLength: fitLength,
    qualityCheck: qualityCheck, detrend: detrend, bandpass: bandpass, normalizeTaper: normalizeTaper,
    welch: welch, stft: stft, envelope: envelope, extractFeatures: extractFeatures, process: process,
    biquad: biquad
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  else root.DSP = API;
})(typeof window !== 'undefined' ? window : globalThis);
