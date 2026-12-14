# Klasifikasi Event Seismik Gunung Api (VT / LP / TR / TC)

Web app statis: semua pemrosesan sinyal berjalan di browser, tanpa backend.

Alur: unggah sinyal → quality check → detrend → band-pass 1–10 Hz (Butterworth zero-phase) → normalisasi + taper →
Welch PSD + STFT + 15 fitur → model → waveform, spektrogram, probabilitas kelas, fitur berpengaruh.

## Deploy ke Vercel

```bash
npm i -g vercel
cd seismic-vercel
vercel          # preview
vercel --prod   # production
```

Tidak perlu build command. Vercel menyajikan folder ini sebagai situs statis.
Atau: push ke GitHub, lalu Import Project di vercel.com (Framework Preset: Other).

## Dua mode model

| Mode | Kapan | Keterangan |
|---|---|---|
| Demo heuristik | `model.json` tidak ada | Prototipe dari EDA (f_dom, f95 dari slide; durasi dan kurtosis hanya asumsi kualitatif). BUKAN model terlatih. |
| Random Forest | `model.json` ada | Hasil `tools/train_export.py`. Badge di pojok kanan atas berubah otomatis. |

## Melatih model dari dataset asli

```bash
pip install numpy scipy scikit-learn
# X.npy: (n, 6000) sinyal mentah; y.npy: label 'VT'|'LP'|'TR'|'TC'
python tools/train_export.py --X X.npy --y y.npy --out model.json
```

Letakkan `model.json` di root (sejajar `index.html`), lalu deploy ulang.
Skrip mencetak macro-F1, recall per kelas, dan confusion matrix (stratified split, class_weight balanced).
Angka-angka itu yang dipakai untuk bagian Evaluation di laporan.

## Struktur

```
index.html          UI
js/dsp.js           filter, Welch, STFT, 15 fitur
js/model.js         Random Forest (dari model.json) atau heuristik demo
js/app.js           upload, grafik canvas, fitur berpengaruh
tools/features.py   mirror persis dsp.js (dipakai saat training)
tools/train_export.py
tools/make_samples.py   contoh sinyal SINTETIS di samples/
```

Jika mengubah definisi fitur, ubah `dsp.js` dan `features.py` bersamaan.

## Batasan

Dataset Llaima (Chile), satu stasiun; tidak divalidasi untuk gunung Indonesia.
Contoh di `samples/` adalah simulasi, bukan rekaman nyata.
