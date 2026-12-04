// Build-time trainer for the Undervisited Radar breakout ranker.
// Usage: node train.mjs ../kit
// Reads the kit's practice snapshots and reference outcomes, fits a small
// gradient-boosted regression tree ensemble, and writes model.json.

import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const KIT = process.argv[2] ?? '../kit';
const SEED = 0x5f3759df;

const FEATURES = [
  'proj30', 'proj15', 'logL3', 'sl', 'fav', 'lses', 'mono', 'spike',
  'logdsr', 'new', 'logvis', 'slstd', 'r2', 'acc', 'sl7', 'wk',
  'L_d', 'sl_d', 'proj_new', 'L_new', 'fav_ses', 'sl_L',
];

function mulberry32(a) {
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function median(values) {
  if (values.length === 0) return 1;
  const a = [...values].sort((x, y) => x - y);
  const n = a.length;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}

function quantile(sorted, q) {
  const n = sorted.length;
  if (n === 0) return 0;
  if (n === 1) return sorted[0];
  const pos = q * (n - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function olsSlope(y) {
  const n = y.length;
  if (n < 2) return 0;
  let sx = 0, sy = 0, sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += i;
    sy += y[i];
    sxx += i * i;
    sxy += i * y[i];
  }
  const den = n * sxx - sx * sx;
  if (den === 0) return 0;
  return (n * sxy - sx * sy) / den;
}

function fitStats(y) {
  const n = y.length;
  if (n < 2) return { slope: 0, r2: 0 };
  const slope = olsSlope(y);
  let sy = 0;
  for (const v of y) sy += v;
  const mean = sy / n;
  const intercept = mean - slope * ((n - 1) / 2);
  let rss = 0, tss = 0;
  for (let i = 0; i < n; i++) {
    const pred = intercept + slope * i;
    rss += (y[i] - pred) * (y[i] - pred);
    tss += (y[i] - mean) * (y[i] - mean);
  }
  const r2 = n < 4 || tss < 1e-12 ? 0 : 1 - rss / tss;
  return { slope, r2 };
}

function activeHistory(game) {
  const d = game.daily_visits;
  if (d.length < 14) return d;
  if (game.days_since_release < 14) return d.slice(-game.days_since_release);
  return d;
}

function proj(L3, r, H) {
  const rr = Math.max(-0.22, Math.min(0.22, r));
  if (Math.abs(rr) < 1e-6) return Math.log(1 + L3 * H);
  const val = L3 * (Math.exp(rr * H) - 1) / (Math.exp(rr) - 1);
  return Math.log(1 + val);
}

function snapshotWk(snapshot) {
  const ratios = [];
  for (const g of snapshot.games) {
    const d = g.daily_visits;
    if (d.length < 12) continue;
    const half = Math.floor(d.length / 2);
    let a = 0, b = 0;
    for (let i = 0; i < half; i++) a += d[i];
    for (let i = half; i < d.length; i++) b += d[i];
    ratios.push({ r: (b + 1) / (a + 1), dsr: g.days_since_release });
  }
  let sel = ratios.filter((x) => x.dsr >= 28);
  if (sel.length < 20) sel = ratios.filter((x) => x.dsr >= 14);
  if (sel.length < 1) sel = ratios;
  if (sel.length === 0) return 1;
  return median(sel.map((x) => x.r));
}

function featuresOf(game, wk) {
  const act = activeHistory(game);
  const n = act.length;
  const y = act.map((v) => Math.log(1 + v));

  const last3 = act.slice(-Math.min(3, n));
  const L3 = last3.reduce((s, v) => s + v, 0) / Math.max(1, last3.length);
  const logL3 = Math.log(1 + L3);

  const sl = n < 3 ? 0 : olsSlope(y);

  let slstd = 0.5;
  if (n >= 3) {
    const slopes = [];
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) slopes.push((y[j] - y[i]) / (j - i));
    }
    if (slopes.length > 0) {
      let mean = 0;
      for (const s of slopes) mean += s;
      mean /= slopes.length;
      let varSum = 0;
      for (const s of slopes) varSum += (s - mean) * (s - mean);
      slstd = Math.sqrt(varSum / slopes.length);
    }
  }

  const proj30 = proj(L3, sl, 30);
  const proj15 = proj(L3, sl, 15);

  let mono = 0;
  const last7 = act.slice(-7);
  if (last7.length >= 2) {
    let up = 0;
    for (let i = 1; i < last7.length; i++) if (last7[i] >= last7[i - 1]) up++;
    mono = up / (last7.length - 1);
  }

  const last5 = act.slice(-5);
  const max5 = last5.length ? Math.max(...last5) : 0;
  const med = median(act);
  const spike = max5 / Math.max(1, med);

  const dsr = game.days_since_release;
  const logdsr = Math.log(1 + dsr);
  const isNew = dsr <= 4 ? 1 : 0;
  const logvis = Math.log(1 + game.visits);
  const fav = Math.min(game.favorites / Math.max(1, game.visits), 0.2);
  const lses = Math.log(1 + game.avg_session_min);

  const fit = fitStats(y);
  const r2 = fit.r2;

  let acc = 0;
  if (n >= 12) {
    const tail = olsSlope(y.slice(-7));
    const head = olsSlope(y.slice(0, 7));
    acc = tail - head;
  }

  const sl7 = n >= 3 ? olsSlope(y.slice(-Math.min(7, n))) : 0;

  return [
    proj30, proj15, logL3, sl, fav, lses, mono, spike,
    logdsr, isNew, logvis, slstd, r2, acc, sl7, wk,
    logL3 * wk, sl * wk, proj30 * isNew, logL3 * isNew, fav * lses, sl * logL3,
  ];
}

function buildTrainingSet(kit) {
  const rows = [];
  for (let i = 1; i <= 12; i++) {
    const id = `p${String(i).padStart(2, '0')}`;
    const snap = JSON.parse(readFileSync(join(kit, 'examples', 'input', `${id}.in`), 'utf8'));
    const ref = JSON.parse(readFileSync(join(kit, 'examples', 'reference', `${id}.out`), 'utf8'));
    const wk = snapshotWk(snap);
    for (const g of snap.games) {
      if (!(g.visits < 25000)) continue;
      const total = ref.outcomes[g.id];
      if (typeof total !== 'number') continue;
      rows.push({ x: featuresOf(g, wk), t: Math.log(1 + total) });
    }
  }
  return rows;
}

function sse(rows, idx) {
  let sum = 0, sumSq = 0;
  for (const i of idx) {
    const r = rows[i].r;
    sum += r;
    sumSq += r * r;
  }
  return sumSq - (sum * sum) / idx.length;
}

function buildTree(rows, idx, depth, rng) {
  if (depth >= 3 || idx.length < 60) {
    let s = 0;
    for (const i of idx) s += rows[i].r;
    return ['leaf', s / idx.length];
  }

  const F = FEATURES.length;
  const nFeat = Math.max(3, Math.round(F * 0.6));
  const chosen = [];
  const pool = Array.from({ length: F }, (_, i) => i);
  for (let k = 0; k < nFeat && pool.length > 0; k++) {
    const j = Math.floor(rng() * pool.length);
    chosen.push(pool[j]);
    pool.splice(j, 1);
  }

  const parentSse = sse(rows, idx);
  let best = null;

  for (const f of chosen) {
    const vals = idx.map((i) => rows[i].x[f]).sort((a, b) => a - b);
    for (const q of [0.15, 0.2375, 0.325, 0.4125, 0.5, 0.5875, 0.675, 0.7625, 0.85]) {
      const thr = quantile(vals, q);
      const left = [];
      const right = [];
      for (const i of idx) {
        if (rows[i].x[f] <= thr) left.push(i);
        else right.push(i);
      }
      if (left.length < 30 || right.length < 30) continue;
      const gain = parentSse - sse(rows, left) - sse(rows, right);
      if (best === null || gain > best.gain) best = { f, thr, gain, left, right };
    }
  }

  if (best === null || best.gain <= 0) {
    let s = 0;
    for (const i of idx) s += rows[i].r;
    return ['leaf', s / idx.length];
  }

  const l = buildTree(rows, best.left, depth + 1, rng);
  const r = buildTree(rows, best.right, depth + 1, rng);
  return ['node', best.f, best.thr, l, r];
}

function treePredict(tree, x) {
  let node = tree;
  while (node[0] === 'node') {
    node = x[node[1]] <= node[2] ? node[3] : node[4];
  }
  return node[1];
}

function train(rows) {
  const rng = mulberry32(SEED);
  const N = rows.length;
  let base = 0;
  for (const row of rows) base += row.t;
  base /= N;

  const pred = new Array(N).fill(base);
  const trees = [];
  const ROUNDS = 100;
  const LR = 0.08;
  const subN = Math.max(1, Math.floor(N * 0.8));

  for (let round = 0; round < ROUNDS; round++) {
    for (let i = 0; i < N; i++) rows[i].r = rows[i].t - pred[i];

    const order = Array.from({ length: N }, (_, i) => i);
    for (let i = 0; i < subN; i++) {
      const j = i + Math.floor(rng() * (N - i));
      const tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }
    const sample = order.slice(0, subN);

    const tree = buildTree(rows, sample, 0, rng);
    trees.push(tree);

    for (let i = 0; i < N; i++) pred[i] += LR * treePredict(tree, rows[i].x);
  }

  let rss = 0;
  for (let i = 0; i < N; i++) {
    const e = rows[i].t - pred[i];
    rss += e * e;
  }
  const sd = Math.sqrt(rss / N);
  return { base, trees, sd, n: N };
}

const rows = buildTrainingSet(KIT);
const { base, trees, sd, n } = train(rows);

const model = { features: FEATURES, base, lr: 0.08, trees };
writeFileSync(join(process.cwd(), 'model.json'), JSON.stringify(model));

console.log(`rows: ${n}`);
console.log(`trees: ${trees.length}`);
console.log(`training residual sd: ${sd.toFixed(6)}`);
