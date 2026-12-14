(function () {
  'use strict';
  const $ = function (id) { return document.getElementById(id); };
  let last = null;

  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function pct(v) { return (v * 100).toFixed(1) + '%'; }
  function fmt(v) {
    if (!Number.isFinite(v)) return '–';
    const a = Math.abs(v);
    if (a >= 100) return v.toFixed(0);
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  function setupCanvas(c) {
    const dpr = window.devicePixelRatio || 1;
    const w = c.clientWidth, h = parseInt(c.getAttribute('height'), 10);
    c.width = Math.round(w * dpr); c.height = Math.round(h * dpr);
    const ctx = c.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx: ctx, w: w, h: h };
  }

  const M = { l: 38, r: 8, t: 8, b: 32 };

  function axes(ctx, w, h, xmax, xticks, xlabel, ylabel) {
    ctx.strokeStyle = css('--line'); ctx.fillStyle = css('--muted'); ctx.lineWidth = 1;
    ctx.font = '11px system-ui, sans-serif';
    ctx.beginPath(); ctx.moveTo(M.l, M.t); ctx.lineTo(M.l, h - M.b); ctx.lineTo(w - M.r, h - M.b); ctx.stroke();
    ctx.textAlign = 'center';
    xticks.forEach(function (t) {
      const x = M.l + (t / xmax) * (w - M.l - M.r);
      ctx.beginPath(); ctx.moveTo(x, h - M.b); ctx.lineTo(x, h - M.b + 3); ctx.stroke();
      ctx.fillText(String(t), x, h - M.b + 14);
    });
    ctx.textAlign = 'right';
    if (xlabel) { ctx.textAlign = 'right'; ctx.fillText(xlabel, w - M.r, h - 4); }
  }

  function drawWave(canvas, data, fs, color) {
    const o = setupCanvas(canvas), ctx = o.ctx, w = o.w, h = o.h;
    const n = data.length, dur = n / fs;
    let mx = 0;
    for (let i = 0; i < n; i++) mx = Math.max(mx, Math.abs(data[i]));
    mx = mx || 1;
    const ticks = [];
    const step = dur > 40 ? 10 : 5;
    for (let t = 0; t <= dur; t += step) ticks.push(t);
    axes(ctx, w, h, dur, ticks, 'detik');
    const pw = w - M.l - M.r, ph = h - M.t - M.b, mid = M.t + ph / 2;
    ctx.strokeStyle = css('--line'); ctx.beginPath(); ctx.moveTo(M.l, mid); ctx.lineTo(w - M.r, mid); ctx.stroke();
    ctx.fillStyle = css('--muted'); ctx.textAlign = 'right';
    ctx.fillText('+' + fmt(mx), M.l - 4, M.t + 10);
    ctx.fillText('-' + fmt(mx), M.l - 4, h - M.b - 2);
    ctx.strokeStyle = color; ctx.lineWidth = 1; ctx.beginPath();
    const cols = Math.floor(pw);
    for (let px = 0; px < cols; px++) {
      const a = Math.floor(px / cols * n), b = Math.max(a + 1, Math.floor((px + 1) / cols * n));
      let lo = Infinity, hi = -Infinity;
      for (let i = a; i < b && i < n; i++) { if (data[i] < lo) lo = data[i]; if (data[i] > hi) hi = data[i]; }
      const x = M.l + px + 0.5;
      ctx.moveTo(x, mid - (hi / mx) * (ph / 2));
      ctx.lineTo(x, mid - (lo / mx) * (ph / 2) + 0.5);
    }
    ctx.stroke();
  }

  const STOPS = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]];
  function viridis(t) {
    t = Math.max(0, Math.min(1, t));
    const p = t * (STOPS.length - 1), i = Math.min(STOPS.length - 2, Math.floor(p)), f = p - i;
    const a = STOPS[i], b = STOPS[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  function drawSpec(canvas, spec) {
    const o = setupCanvas(canvas), ctx = o.ctx, w = o.w, h = o.h;
    const pw = Math.floor(w - M.l - M.r), ph = Math.floor(h - M.t - M.b);
    const img = ctx.createImageData(pw, ph);
    const floor = -60;
    for (let y = 0; y < ph; y++) {
      const bin = Math.min(spec.bins - 1, Math.floor((1 - y / ph) * spec.bins));
      for (let x = 0; x < pw; x++) {
        const fr = Math.min(spec.frames - 1, Math.floor(x / pw * spec.frames));
        const v = (Math.max(floor, spec.db[fr * spec.bins + bin]) - floor) / -floor;
        const c = viridis(v), k = (y * pw + x) * 4;
        img.data[k] = c[0]; img.data[k + 1] = c[1]; img.data[k + 2] = c[2]; img.data[k + 3] = 255;
      }
    }
    const tmp = document.createElement('canvas'); tmp.width = pw; tmp.height = ph;
    tmp.getContext('2d').putImageData(img, 0, 0);
    ctx.drawImage(tmp, M.l, M.t, pw, ph);
    const ticks = []; const step = spec.duration > 40 ? 10 : 5;
    for (let t = 0; t <= spec.duration; t += step) ticks.push(t);
    axes(ctx, w, h, spec.duration, ticks, 'detik');
    ctx.fillStyle = css('--muted'); ctx.textAlign = 'right';
    [0, 5, 10, 15].forEach(function (f) {
      if (f > spec.hz) return;
      const y = M.t + ph - (f / spec.hz) * ph;
      ctx.fillText(f + ' Hz', M.l - 4, y + (f === 0 ? 0 : 4));
    });
  }

  function drawPsd(canvas, psd, fdom) {
    const o = setupCanvas(canvas), ctx = o.ctx, w = o.w, h = o.h;
    const fmax = 20;
    const idx = [];
    for (let k = 0; k < psd.freqs.length; k++) if (psd.freqs[k] <= fmax) idx.push(k);
    let mx = 0;
    idx.forEach(function (k) { mx = Math.max(mx, psd.psd[k]); });
    mx = mx || 1;
    axes(ctx, w, h, fmax, [0, 5, 10, 15, 20], 'Hz');
    const pw = w - M.l - M.r, ph = h - M.t - M.b;
    ctx.fillStyle = css('--muted'); ctx.textAlign = 'right'; ctx.fillText('maks', M.l - 4, M.t + 10);
    ctx.fillStyle = css('--accent');
    ctx.globalAlpha = 0.18; ctx.beginPath(); ctx.moveTo(M.l, h - M.b);
    idx.forEach(function (k) { ctx.lineTo(M.l + psd.freqs[k] / fmax * pw, h - M.b - psd.psd[k] / mx * ph); });
    ctx.lineTo(M.l + psd.freqs[idx[idx.length - 1]] / fmax * pw, h - M.b); ctx.closePath(); ctx.fill();
    ctx.globalAlpha = 1; ctx.strokeStyle = css('--accent'); ctx.lineWidth = 1.5; ctx.beginPath();
    idx.forEach(function (k, i) {
      const x = M.l + psd.freqs[k] / fmax * pw, y = h - M.b - psd.psd[k] / mx * ph;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    const xd = M.l + fdom / fmax * pw;
    ctx.setLineDash([4, 3]); ctx.strokeStyle = css('--VT'); ctx.beginPath(); ctx.moveTo(xd, M.t); ctx.lineTo(xd, h - M.b); ctx.stroke(); ctx.setLineDash([]);
  }

  function showError(msg) {
    const e = $('err');
    e.textContent = msg; e.style.display = msg ? 'block' : 'none';
  }

  function renderBars(res) {
    const el = $('bars'); el.innerHTML = '';
    Model.CLASSES.forEach(function (c, i) {
      const row = document.createElement('div'); row.className = 'bar';
      row.innerHTML = '<span><b>' + c + '</b></span><div class="track"><div class="fill" style="width:0;background:var(--' + c + ')"></div></div><span>' + pct(res.probs[i]) + '</span>';
      el.appendChild(row);
      row.querySelector('.fill').style.width = (res.probs[i] * 100) + '%';
    });
  }

  function renderFeats(res, mode) {
    const el = $('feats'); el.innerHTML = '';
    const top = res.contrib.slice().sort(function (a, b) { return Math.abs(b.score) - Math.abs(a.score); }).slice(0, 6);
    const mx = Math.max.apply(null, top.map(function (t) { return Math.abs(t.score); })) || 1;
    top.forEach(function (t) {
      const pos = t.score >= 0, wd = Math.abs(t.score) / mx * 50;
      const row = document.createElement('div'); row.className = 'feat';
      row.innerHTML = '<code>' + t.name + '</code><div class="ftrack"><div class="ffill" style="' +
        (pos ? 'left:50%;' : 'right:50%;') + 'width:' + wd + '%;background:' + (pos ? 'var(--accent)' : 'var(--VT)') +
        '"></div></div><span>' + fmt(t.value) + '</span>';
      el.appendChild(row);
    });
    $('featCap').textContent = mode === 'rf'
      ? 'Skor = pentingnya fitur pada Random Forest × kedekatan nilai sinyal ini dengan rata-rata kelas terprediksi (perkiraan, bukan SHAP). Batang kanan mendukung kelas terprediksi.'
      : 'Mode demo: skor = seberapa kuat nilai fitur ini mendukung kelas terprediksi dibanding kelas lain. Batang kanan mendukung, kiri menentang.';
  }

  function render(r, res) {
    $('results').style.display = 'block';
    const bc = res.best, conf = res.probs[Model.CLASSES.indexOf(bc)];
    const big = $('bigClass');
    big.firstChild.nodeValue = bc; big.style.color = 'var(--' + bc + ')';
    $('bigConf').textContent = 'keyakinan ' + pct(conf) + ' · ' + Model.CLASS_INFO[bc].name;
    $('classNote').textContent = Model.CLASS_INFO[bc].note;
    renderBars(res);

    const steps = ['Quality check', 'Detrend + demean', 'Band-pass 1–10 Hz', 'Normalisasi + taper', 'Welch PSD', 'STFT', '15 fitur', res.mode === 'rf' ? 'Random Forest' : 'Heuristik demo'];
    $('steps').innerHTML = steps.map(function (s) { return '<span class="step">' + s + '</span>'; }).join('');

    let cap = r.fit.originalLength + ' sampel';
    if (r.fit.padded) cap += ' (dipadding nol sampai 6.000)';
    if (r.fit.cropped) cap += ' (dipotong ke 6.000 pertama)';
    if (r.flat.seconds >= 1) cap += ' · ekor datar ' + r.flat.seconds.toFixed(1) + ' s';
    $('rawCap').textContent = cap;

    drawWave($('cRaw'), r.raw, r.fs, css('--raw'));
    drawWave($('cFilt'), r.filtered, r.fs, css('--wave'));
    drawSpec($('cSpec'), r.spec);
    drawPsd($('cPsd'), r.features.psd, r.features.map.f_dom);
    $('psdCap').textContent = 'Garis putus-putus = frekuensi dominan ' + r.features.map.f_dom.toFixed(2) + ' Hz.';
    renderFeats(res, res.mode);

    $('allFeat').innerHTML = '<tr><th>fitur</th><th>nilai</th></tr>' + r.features.names.map(function (n, i) {
      return '<tr><td><code>' + n + '</code></td><td>' + fmt(r.features.values[i]) + '</td></tr>';
    }).join('');
    last = { r: r, res: res };
  }

  function analyse(text) {
    showError('');
    const fs = parseFloat($('fs').value) || 100;
    const sig = DSP.parseSignal(text);
    if (sig.length < 256) { showError('File tidak berisi cukup angka. Butuh minimal 256 sampel numerik.'); return; }
    if (fs !== 100) showError('Catatan: model dilatih pada 100 Hz. Sinyal dengan sampling rate lain sebaiknya di-resample dulu.');
    const r = DSP.process(sig, fs);
    if (!r.ok) { showError(r.reason); return; }
    render(r, Model.predict(r.features));
  }

  function readFile(f) {
    const rd = new FileReader();
    rd.onload = function () { analyse(String(rd.result)); };
    rd.readAsText(f);
  }

  function init() {
    const drop = $('drop'), file = $('file');
    drop.addEventListener('click', function () { file.click(); });
    file.addEventListener('change', function () { if (file.files[0]) readFile(file.files[0]); });
    ['dragover', 'dragenter'].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.add('over'); }); });
    ['dragleave', 'drop'].forEach(function (ev) { drop.addEventListener(ev, function (e) { e.preventDefault(); drop.classList.remove('over'); }); });
    drop.addEventListener('drop', function (e) { if (e.dataTransfer.files[0]) readFile(e.dataTransfer.files[0]); });
    document.querySelectorAll('[data-sample]').forEach(function (b) {
      b.addEventListener('click', function () {
        fetch('samples/sample_' + b.dataset.sample + '.csv').then(function (r) { return r.text(); }).then(function (t) { $('fs').value = 100; analyse(t); })
          .catch(function () { showError('Gagal memuat contoh sinyal.'); });
      });
    });
    window.addEventListener('resize', function () { if (last) render(last.r, last.res); });
    Model.loadModel().then(function (m) {
      const b = $('modeBadge');
      if (m) { b.textContent = 'Random Forest terlatih (' + m.trees.length + ' pohon)'; b.className = 'badge rf'; }
      else { b.textContent = 'Mode demo: heuristik, belum ada model terlatih'; b.className = 'badge demo'; }
    });
  }
  init();
})();
