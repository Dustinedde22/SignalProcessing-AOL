(function (root) {
  'use strict';

  const CLASSES = ['VT', 'LP', 'TR', 'TC'];
  const CLASS_INFO = {
    VT: { name: 'Volcano-Tectonic', note: 'Retakan batuan di tubuh gunung. Impulsif, pita lebar, puncak PSD sekitar 5 Hz.' },
    LP: { name: 'Long-Period', note: 'Resonansi fluida magma atau gas. Frekuensi rendah (~0,5-5 Hz), meluruh perlahan.' },
    TR: { name: 'Tremor', note: 'Getaran kontinu beramplitudo tinggi, pita sempit (~0,5-3 Hz), bertahan lama.' },
    TC: { name: 'Tectonic', note: 'Gempa tektonik jauh yang ikut terekam. Puncak rendah, energi menyebar sampai ~8-9 Hz.' }
  };

  // Prototipe untuk MODE DEMO (tanpa model terlatih).
  // f_dom dan f95 berasal dari hasil EDA di slide (puncak PSD dan frekuensi 95% energi).
  // duration_eff dan kurtosis adalah ASUMSI kualitatif (impulsif vs kontinu), bukan hasil pengukuran.
  const PROTO = {
    f_dom:        { VT: [5.1, 1.5], LP: [2.3, 0.8], TR: [1.6, 0.4], TC: [1.6, 0.6], w: 1.0 },
    f95:          { VT: [9.8, 1.0], LP: [7.8, 1.5], TR: [3.5, 1.0], TC: [8.6, 1.5], w: 1.0 },
    duration_eff: { VT: [8, 8],     LP: [15, 10],   TR: [55, 8],    TC: [40, 15],   w: 0.8 },
    kurtosis:     { VT: [30, 25],   LP: [12, 10],   TR: [2.5, 1.5], TC: [6, 4],      w: 0.6 }
  };

  function softmax(z, temp) {
    const m = Math.max.apply(null, z);
    const e = z.map(function (v) { return Math.exp((v - m) / temp); });
    const s = e.reduce(function (a, b) { return a + b; }, 0);
    return e.map(function (v) { return v / s; });
  }

  function heuristicPredict(feat) {
    const names = Object.keys(PROTO);
    const ll = {};
    CLASSES.forEach(function (c) { ll[c] = {}; });
    CLASSES.forEach(function (c) {
      names.forEach(function (n) {
        const p = PROTO[n][c];
        const z = (feat.map[n] - p[0]) / p[1];
        ll[c][n] = -0.5 * z * z * PROTO[n].w;
      });
    });
    const scores = CLASSES.map(function (c) {
      return names.reduce(function (a, n) { return a + ll[c][n]; }, 0);
    });
    const probs = softmax(scores, 1.5);
    const best = probs.indexOf(Math.max.apply(null, probs));
    const bc = CLASSES[best];
    const contrib = names.map(function (n) {
      let other = 0;
      CLASSES.forEach(function (c) { if (c !== bc) other += ll[c][n]; });
      other /= (CLASSES.length - 1);
      return { name: n, value: feat.map[n], score: ll[bc][n] - other };
    });
    return { probs: probs, best: bc, contrib: contrib, mode: 'demo' };
  }

  function treePredict(tree, x) {
    let node = 0;
    while (tree.left[node] !== -1) {
      node = x[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    const v = tree.value[node];
    const s = v.reduce(function (a, b) { return a + b; }, 0) || 1;
    return v.map(function (q) { return q / s; });
  }

  function rfPredict(model, feat) {
    const x = feat.values;
    const k = model.classes.length;
    const acc = new Array(k).fill(0);
    model.trees.forEach(function (t) {
      const p = treePredict(t, x);
      for (let i = 0; i < k; i++) acc[i] += p[i];
    });
    const probsRaw = acc.map(function (v) { return v / model.trees.length; });
    const probs = CLASSES.map(function (c) { return probsRaw[model.classes.indexOf(c)] || 0; });
    const best = CLASSES[probs.indexOf(Math.max.apply(null, probs))];
    const ci = model.classes.indexOf(best);
    const contrib = model.feature_names.map(function (n, i) {
      const mu = model.class_means[ci][i], sd = model.class_stds[ci][i] || 1e-9;
      const close = 1 - Math.min(1, Math.abs(x[i] - mu) / (3 * sd));
      return { name: n, value: x[i], score: model.feature_importances[i] * close };
    });
    return { probs: probs, best: best, contrib: contrib, mode: 'rf' };
  }

  let loaded = null;
  function loadModel() {
    return fetch('model.json', { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error('no model');
      return r.json();
    }).then(function (m) { loaded = m; return m; }).catch(function () { loaded = null; return null; });
  }

  function predict(feat) {
    if (loaded) return rfPredict(loaded, feat);
    return heuristicPredict(feat);
  }

  const API = { CLASSES: CLASSES, CLASS_INFO: CLASS_INFO, loadModel: loadModel, predict: predict, rfPredict: rfPredict, heuristicPredict: heuristicPredict, _setModel: function (m) { loaded = m; } };
  if (typeof module !== 'undefined' && module.exports) module.exports = API;
  else root.Model = API;
})(typeof window !== 'undefined' ? window : globalThis);
