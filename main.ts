// Undervisited Radar: rank the next Roblox breakout.
// Reads each <id>.in snapshot from the input directory and writes <id>.out
// holding {"ranked":[...]} — at most 10 eligible game ids, likeliest first.

import { readFileSync, readdirSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

type Tree = ['leaf', number] | ['node', number, number, Tree, Tree];
type Model = { features: string[]; base: number; lr: number; trees: Tree[] };
type Game = {
  id: string;
  name: string;
  creator: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

const HERE = dirname(fileURLToPath(import.meta.url));
const model: Model = JSON.parse(readFileSync(join(HERE, 'model.json'), 'utf8'));

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function median(values: number[]): number {
  if (values.length === 0) return 1;
  const a = [...values].sort((x, y) => x - y);
  const n = a.length;
  return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
}

function olsSlope(y: number[]): number {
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

function fitStats(y: number[]): { slope: number; r2: number } {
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

function activeHistory(game: Game): number[] {
  const d = game.daily_visits;
  if (d.length < 14) return d;
  if (game.days_since_release < 14) return d.slice(-game.days_since_release);
  return d;
}

function proj(L3: number, r: number, H: number): number {
  const rr = Math.max(-0.22, Math.min(0.22, r));
  if (Math.abs(rr) < 1e-6) return Math.log(1 + L3 * H);
  const val = (L3 * (Math.exp(rr * H) - 1)) / (Math.exp(rr) - 1);
  return Math.log(1 + val);
}

function snapshotWk(games: Game[]): number {
  const ratios: { r: number; dsr: number }[] = [];
  for (const g of games) {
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

function featuresOf(game: Game, wk: number): number[] {
  const act = activeHistory(game);
  const n = act.length;
  const y = act.map((v) => Math.log(1 + v));

  const last3 = act.slice(-Math.min(3, n));
  const L3 = last3.reduce((s, v) => s + v, 0) / Math.max(1, last3.length);
  const logL3 = Math.log(1 + L3);

  const sl = n < 3 ? 0 : olsSlope(y);

  let slstd = 0.5;
  if (n >= 3) {
    const slopes: number[] = [];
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
    acc = olsSlope(y.slice(-7)) - olsSlope(y.slice(0, 7));
  }

  const sl7 = n >= 3 ? olsSlope(y.slice(-Math.min(7, n))) : 0;

  return [
    proj30, proj15, logL3, sl, fav, lses, mono, spike,
    logdsr, isNew, logvis, slstd, r2, acc, sl7, wk,
    logL3 * wk, sl * wk, proj30 * isNew, logL3 * isNew, fav * lses, sl * logL3,
  ];
}

function treePredict(tree: Tree, x: number[]): number {
  let node: Tree = tree;
  while (node[0] === 'node') {
    node = x[node[1]] <= node[2] ? node[3] : node[4];
  }
  return node[1];
}

function scoreOf(x: number[]): number {
  let s = model.base;
  for (const t of model.trees) s += model.lr * treePredict(t, x);
  return s;
}

function picksFor(wk: number): number {
  if (wk < 0.915) return 0;
  if (wk < 1.0) return 2;
  if (wk < 1.1) return 4;
  return 10;
}

function solve(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games;
  const wk = snapshotWk(games);
  const eligible = games.filter((g) => g.visits < 25000);

  const scored = eligible.map((g) => ({ id: g.id, score: scoreOf(featuresOf(g, wk)) }));
  scored.sort((a, b) => (b.score - a.score) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  const want = Math.min(picksFor(wk), scored.length);
  const out: string[] = [];
  for (let i = 0; i < want; i++) out.push(scored[i].id);
  return out;
}

function main(): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  const files = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
  for (const file of files) {
    const id = file.slice(0, -3);
    const snapshot = JSON.parse(readFileSync(join(INPUT_DIR, file), 'utf8'));
    const ranked = solve(snapshot);
    writeFileSync(join(OUTPUT_DIR, `${id}.out`), JSON.stringify({ ranked }));
  }
}

main();
