// Structural projection: each game gets a spike-resistant level and a log-linear growth rate,
// projected 30 days with staying-power decay; weeks with near-zero platform drift answer empty.
// The returned list length is chosen to be expected-score-maximizing under the contest's discounted-gain formula.
// Undervisited Radar forecaster: ranks the games under 25,000 visits most likely to pass 100,000 visits
// within 30 days of a snapshot. Reads each /input/<id>.in snapshot and writes {"ranked":[...]} to
// /output/<id>.out (at most 10 ids, likeliest first; an empty list when the week looks like one where
// nothing breaks out).
//
// Method: a structural projection per game. From the 14 daily counts it takes a spike-resistant level
// (the median of the last 5 days, blended with the last-3 mean) and a growth rate (the log-linear slope
// of the last 10 days, or since release for young games), zeroed for one-day spikes and for games
// already fading from their peak. Growth is projected 30 days with an exponential decay whose time
// constant grows with the game's staying power, measured by where its favorites share and session
// length rank among the snapshot's eligible games. The platform drift (the median slope of established
// games plus the whole snapshot's recent-versus-earlier volume) shifts every growth rate and gates
// the empty answer: in a week whose drift is near zero or negative, nothing is expected to break out.
// A game's breakout probability is a logistic of its projected 30-day visits over the visits it still
// needs, plus a small late-riser term for high-staying-power games in a rising week. The list length
// maximises the expected score under the contest's discounted-gain formula, using the summed
// probabilities as the expected number of breakouts. Parameters were fitted on the kit's 12 practice
// snapshots (leave-one-out mean score 0.54, in-sample 0.74) and sit on a plateau: 20% moves in any
// single parameter keep the practice score within a few points. Deterministic: no randomness, no clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';

const KD = 0.463; // platform drift added to each game's growth rate
const TAU0 = 9.467; // growth decay time constant, days, at zero staying power
const TAU1 = 11.912; // extra days of persistence at full staying power
const WMED = 0.62; // weight of the median level against the last-3 mean
const C = 0.512; // logistic centre on log projected-over-needed
const SIGMA = 0.366; // logistic width
const BASE = 0.025; // late-riser probability scale
const GATE_D = 0.028; // drift under this: answer with an empty list
const WFAV = 0.647; // staying-power weight of favorites share against session length
const KDEC = 0.045; // weight of recent deceleration in the growth rate
const FADE_THR = 0.492; // last day under this share of the peak day: treat growth as spent

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

function slopeOf(ys: number[]): number {
  const n = ys.length;
  if (n < 2) return 0;
  const mx = (n - 1) / 2;
  let my = 0;
  for (const y of ys) my += y;
  my /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - mx) * (ys[i] - my);
    den += (i - mx) * (i - mx);
  }
  return den === 0 ? 0 : num / den;
}

function median(sorted: number[]): number {
  return sorted.length === 0 ? 0 : sorted[Math.floor(sorted.length / 2)];
}

function rankZ(value: number, sorted: number[]): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return (lo / Math.max(sorted.length - 1, 1)) * 2 - 1;
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

function forecast(games: Game[]): string[] {
  const eligible = games.filter((g) => g.visits < 25000);
  if (eligible.length === 0) return [];

  // Platform drift: median log-slope of established games, plus half the log ratio of recent to
  // earlier total daily volume across the whole snapshot.
  const estSlopes: number[] = [];
  let volEarly = 0;
  let volRecent = 0;
  for (const g of games) {
    const dv = g.daily_visits;
    volEarly += dv.slice(0, 7).reduce((a, b) => a + b, 0) / 7;
    volRecent += dv.slice(-3).reduce((a, b) => a + b, 0) / 3;
    if (g.visits >= 25000) estSlopes.push(slopeOf(dv.map((d) => Math.log(d + 1))));
  }
  estSlopes.sort((a, b) => a - b);
  const drift = median(estSlopes) + 0.5 * Math.log((volRecent + 1) / (volEarly + 1));
  if (drift < GATE_D) return [];

  const favs = eligible.map((g) => g.favorites / Math.max(g.visits, 1)).sort((a, b) => a - b);
  const sesss = eligible.map((g) => Math.log(Math.max(g.avg_session_min, 0.5))).sort((a, b) => a - b);

  const scored: { id: string; p: number }[] = [];
  for (const g of eligible) {
    const dv = g.daily_visits;
    const logs = dv.map((d) => Math.log(d + 1));
    const age = g.days_since_release;
    const seg = age >= 10 ? logs.slice(-10) : age >= 2 ? logs.slice(14 - age) : logs.slice(-3);
    const decel = age >= 10 ? slopeOf(logs.slice(-5)) - slopeOf(logs.slice(-10, -5)) : 0;
    let growth = slopeOf(seg) + KDEC * decel;
    const last7 = dv.slice(-7);
    const med7 = [...last7].sort((a, b) => a - b)[3] ?? 0;
    const med5 = [...dv.slice(-5)].sort((a, b) => a - b)[2] ?? 0;
    const r3 = dv.slice(-3).reduce((a, b) => a + b, 0) / 3;
    if (Math.max(...last7) > 2.5 * Math.max(med7, 1)) growth = Math.min(growth, 0);
    const fade = dv[dv.length - 1] / Math.max(Math.max(...dv), 1);
    if (fade < FADE_THR) growth = Math.min(growth, 0);
    growth = Math.max(-0.1, Math.min(0.35, growth)) + KD * drift;

    const sp = WFAV * rankZ(g.favorites / Math.max(g.visits, 1), favs) +
      (1 - WFAV) * rankZ(Math.log(Math.max(g.avg_session_min, 0.5)), sesss);
    const sps = sigmoid(2 * sp);
    const tau = TAU0 + TAU1 * sps;
    const level = Math.max(med5, 1) * WMED + r3 * (1 - WMED);
    let proj = 0;
    for (let t = 1; t <= 30; t++) proj += level * Math.exp(growth * tau * (1 - Math.exp(-t / tau)));
    const ratio = proj / Math.max(100000 - g.visits, 1);
    let p = sigmoid((Math.log(Math.max(ratio, 1e-9)) - C) / SIGMA);
    p += BASE * sps * Math.max(0, drift) * 3;
    scored.push({ id: g.id, p: Math.min(p, 0.99) });
  }
  scored.sort((a, b) => b.p - a.p);

  // List length: maximise expected score; the denominator counts ranks up to the larger of the list
  // length and the expected number of breakouts (capped at 10), as the contest's formula does.
  const weights = Array.from({ length: 10 }, (_, i) => 1 / Math.log2(i + 2));
  const expectedT = scored.reduce((a, s) => a + s.p, 0);
  const tc = Math.min(10, Math.round(expectedT));
  let bestL = 0;
  let bestE = -1;
  for (let L = 0; L <= Math.min(10, scored.length); L++) {
    let num = 0;
    for (let i = 0; i < L; i++) num += scored[i].p * weights[i];
    let den = 0;
    for (let i = 0; i < Math.max(L, tc); i++) den += weights[i];
    const e = den === 0 ? 0 : num / den;
    if (e > bestE) {
      bestE = e;
      bestL = L;
    }
  }
  return scored.slice(0, bestL).map((s) => s.id);
}

function validGame(g: unknown): g is Game {
  if (g === null || typeof g !== 'object') return false;
  const o = g as Record<string, unknown>;
  return (
    typeof o.id === 'string' &&
    typeof o.visits === 'number' &&
    typeof o.favorites === 'number' &&
    typeof o.avg_session_min === 'number' &&
    typeof o.days_since_release === 'number' &&
    Array.isArray(o.daily_visits) &&
    o.daily_visits.length > 0 &&
    o.daily_visits.every((d) => typeof d === 'number')
  );
}

const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
mkdirSync(outputDir, { recursive: true });
let files: string[] = [];
try {
  files = readdirSync(inputDir).filter((f) => f.endsWith('.in')).sort();
} catch {
  files = [];
}
for (const file of files) {
  const id = file.slice(0, -3);
  let ranked: string[] = [];
  try {
    const snap = JSON.parse(readFileSync(`${inputDir}/${file}`, 'utf8')) as { games?: unknown };
    const games = Array.isArray(snap.games) ? snap.games.filter(validGame) : [];
    ranked = forecast(games);
  } catch {
    ranked = [];
  }
  writeFileSync(`${outputDir}/${id}.out`, JSON.stringify({ ranked }), 'utf8');
}
