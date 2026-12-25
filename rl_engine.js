/**
 * Closed-Loop Sequential 4-Phase (North -> South -> East -> West) Traffic Environment
 * + Neural RL Phase-Duration Controllers (DQN, D3QN, PPO, Discrete SAC) & Webster Baseline.
 *
 * When each approach turns Green, the RL agent selects its Green Duration G_p in seconds
 * from GREEN_OPTIONS = [5, 10, 16, 23, 30]. Green then counts strictly down to 0s -> Yellow -> Next Phase.
 * This guarantees monotonic countdowns to 0s (never bouncing up/down) and zero lane starvation.
 */

export const PHASES = ["North", "South", "East", "West"];
export const GREEN_OPTIONS = [5, 10, 16, 23, 30];

export function createSeededRng(seed = 42) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

export function poissonSample(lambda, rng = Math.random) {
  if (lambda <= 0) return 0;
  const L = Math.exp(-lambda);
  let k = 0;
  let p = 1.0;
  do {
    k++;
    p *= rng();
  } while (p > L && k < 8);
  return k - 1;
}

export function computeWebsterSplits(flowsVph, satVph = [3300, 3300, 3300, 3300], yellowSec = 2) {
  const y = flowsVph.map((q, i) => Math.max(0.04, Math.min(0.42, q / Math.max(satVph[i] || 3300, 400))));
  let ySum = y.reduce((a, b) => a + b, 0);
  const yScaled = [...y];
  let status = "UNDERSATURATED";

  if (ySum >= 0.9) {
    const scale = 0.86 / ySum;
    for (let i = 0; i < 4; i++) yScaled[i] *= scale;
    ySum = 0.86;
    status = "OVERSATURATED (SCALED)";
  }

  const lostTime = 4 * yellowSec;
  const rawCycle = (1.5 * lostTime + 5.0) / Math.max(0.1, 1.0 - ySum);
  const cycle = Math.max(36, Math.min(140, rawCycle));
  const gEff = Math.max(24, cycle - lostTime);

  const greens = yScaled.map((yi) => Math.max(5, Math.round((yi / ySum) * gEff)));
  const exactCycle = greens.reduce((a, b) => a + b + yellowSec, 0);
  const reds = greens.map((g) => exactCycle - g - yellowSec);

  return {
    cycle: exactCycle,
    status,
    greens,
    yellows: [yellowSec, yellowSec, yellowSec, yellowSec],
    reds,
  };
}

export function generateArrivalTrace(ratesVph, totalSeconds = 200, seed = 12345) {
  const rng = createSeededRng(seed);
  const trace = [];
  const phaseOffsets = [0.0, 1.6, 3.1, 4.7];
  for (let t = 0; t < totalSeconds; t++) {
    const row = [0, 0, 0, 0];
    for (let i = 0; i < 4; i++) {
      const wave = 1.0 + 0.65 * Math.sin((2 * Math.PI * t) / 70 + phaseOffsets[i]);
      const lambda = Math.max(0.01, (ratesVph[i] / 3600) * wave);
      row[i] = poissonSample(lambda, rng);
    }
    trace.push(row);
  }
  return trace;
}

export class FourPhaseSimEnv {
  constructor(ratesVph = [750, 420, 1150, 480], totalSeconds = 200, yellowSec = 2) {
    this.ratesVph = [...ratesVph];
    this.totalSeconds = totalSeconds;
    this.yellowSec = yellowSec;
    this.satPerSec = 0.95;
    this.trace = null;
    this.reset();
  }

  setRates(ratesVph) { this.ratesVph = [...ratesVph]; }
  setTrace(trace) { this.trace = trace; }

  reset(seed = null) {
    this.rng = seed !== null ? createSeededRng(seed) : Math.random;
    this.queues = [0, 0, 0, 0];
    this.activePhase = 0;
    this.t = 0;
    this.totalWait = 0;
    this.throughput = 0;
    this.switches = 0;
    this.spawnedTotal = 0;
    this.cumulativeReward = 0;
    return this.getPhaseState();
  }

  getPhaseState() {
    const q = this.queues;
    const activeQ = q[this.activePhase];
    const maxOtherQ = Math.max(
      1,
      q[(this.activePhase + 1) % 4],
      q[(this.activePhase + 2) % 4],
      q[(this.activePhase + 3) % 4]
    );
    const totalQ = Math.max(1, q[0] + q[1] + q[2] + q[3]);
    return [
      Math.min(1, activeQ / 20),
      activeQ / totalQ,
      Math.min(1, maxOtherQ / 20),
      Math.min(1, this.ratesVph[this.activePhase] / 1400),
      this.activePhase === 0 ? 1 : 0,
      this.activePhase === 1 ? 1 : 0,
      this.activePhase === 2 ? 1 : 0,
      this.activePhase === 3 ? 1 : 0,
    ];
  }

  tickOneSecond(servingPhase) {
    let arrivals;
    if (this.trace && this.t < this.trace.length) {
      arrivals = this.trace[this.t];
    } else {
      arrivals = [0, 0, 0, 0];
      const offsets = [0.0, 1.6, 3.1, 4.7];
      for (let i = 0; i < 4; i++) {
        const wave = 1.0 + 0.65 * Math.sin((2 * Math.PI * this.t) / 70 + offsets[i]);
        const lambda = Math.max(0.01, (this.ratesVph[i] / 3600) * wave);
        arrivals[i] = poissonSample(lambda, this.rng);
      }
    }

    for (let i = 0; i < 4; i++) {
      this.queues[i] += arrivals[i];
      this.spawnedTotal += arrivals[i];
    }

    let served = 0;
    if (servingPhase >= 0) {
      served = Math.min(this.queues[servingPhase], this.satPerSec);
      this.queues[servingPhase] -= served;
      this.throughput += served;
    }

    const qSum = this.queues[0] + this.queues[1] + this.queues[2] + this.queues[3];
    this.totalWait += qSum;
    this.t += 1;
    return { qSum, served };
  }

  // Execute one full phase (G_p seconds Green + yellowSec Yellow -> advance sequentially N->S->E->W)
  stepPhase(actionIdx) {
    const greenDuration = GREEN_OPTIONS[actionIdx];
    const prevWait = this.totalWait;
    let servedInPhase = 0;
    let wastedEmptySeconds = 0;

    for (let g = 0; g < greenDuration && this.t < this.totalSeconds; g++) {
      if (this.queues[this.activePhase] < 0.25) wastedEmptySeconds += 1;
      const res = this.tickOneSecond(this.activePhase);
      servedInPhase += res.served;
    }

    if (this.t < this.totalSeconds) {
      this.switches += 1;
      for (let y = 0; y < this.yellowSec && this.t < this.totalSeconds; y++) {
        this.tickOneSecond(-1);
      }
    }

    const deltaWait = this.totalWait - prevWait;
    const evalReward = -(deltaWait + 3.0);
    this.cumulativeReward += evalReward;

    // Average queue during phase minus wasted empty green -> fast, clean gradient per duration choice
    const phaseSteps = Math.max(1, greenDuration + this.yellowSec);
    const avgQueueInPhase = deltaWait / phaseSteps;
    const trainReward = (servedInPhase * 1.6 - avgQueueInPhase * 1.4 - wastedEmptySeconds * 1.8) / 8.0;

    this.activePhase = (this.activePhase + 1) % 4;
    const done = this.t >= this.totalSeconds;

    return {
      state: this.getPhaseState(),
      greenDuration,
      evalReward,
      trainReward,
      done,
      info: {
        totalWait: Math.round(this.totalWait),
        avgWaitPerVeh: this.spawnedTotal > 0 ? +(this.totalWait / this.spawnedTotal).toFixed(2) : 0,
        throughput: Math.round(this.throughput),
        switches: this.switches,
        reward: Math.round(this.cumulativeReward),
        meanQueue: +((this.queues[0] + this.queues[1] + this.queues[2] + this.queues[3]) / 4).toFixed(2),
      },
    };
  }
}

/* ═══════════════════════════════════════════════════════════════════
   PURE-JS 2-LAYER NEURAL NETWORK
   ═══════════════════════════════════════════════════════════════════ */
class TinyMLP {
  constructor(inDim, hidDim, outDim, rng = Math.random) {
    this.inDim = inDim;
    this.hidDim = hidDim;
    this.outDim = outDim;
    const s1 = Math.sqrt(2 / inDim);
    const s2 = Math.sqrt(1 / hidDim);
    this.W1 = Float64Array.from({ length: inDim * hidDim }, () => (rng() * 2 - 1) * s1);
    this.b1 = new Float64Array(hidDim);
    this.W2 = Float64Array.from({ length: hidDim * outDim }, () => (rng() * 2 - 1) * s2);
    this.b2 = new Float64Array(outDim);
  }

  cloneWeightsFrom(other) {
    this.W1.set(other.W1); this.b1.set(other.b1);
    this.W2.set(other.W2); this.b2.set(other.b2);
  }

  forward(x) {
    const h = new Float64Array(this.hidDim);
    for (let j = 0; j < this.hidDim; j++) {
      let sum = this.b1[j];
      for (let i = 0; i < this.inDim; i++) sum += x[i] * this.W1[i * this.hidDim + j];
      h[j] = sum > 0 ? sum : 0;
    }
    const out = new Float64Array(this.outDim);
    for (let k = 0; k < this.outDim; k++) {
      let sum = this.b2[k];
      for (let j = 0; j < this.hidDim; j++) sum += h[j] * this.W2[j * this.outDim + k];
      out[k] = sum;
    }
    return { x, h, out };
  }

  backward(cache, dOut, lr = 0.01) {
    const { x, h } = cache;
    const dH = new Float64Array(this.hidDim);
    const clip = (v) => (v > 1 ? 1 : v < -1 ? -1 : v);

    for (let k = 0; k < this.outDim; k++) {
      const gOut = clip(dOut[k]);
      this.b2[k] -= lr * gOut;
      for (let j = 0; j < this.hidDim; j++) {
        dH[j] += gOut * this.W2[j * this.outDim + k];
        this.W2[j * this.outDim + k] -= lr * clip(gOut * h[j]);
      }
    }
    for (let j = 0; j < this.hidDim; j++) {
      if (h[j] <= 0) continue;
      const gH = clip(dH[j]);
      this.b1[j] -= lr * gH;
      for (let i = 0; i < this.inDim; i++) {
        this.W1[i * this.hidDim + j] -= lr * clip(gH * x[i]);
      }
    }
  }
}

function softmax(logits, temp = 1.0) {
  let maxV = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i] / temp;
    if (v > maxV) maxV = v;
  }
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    exps[i] = Math.exp(Math.max(-20, logits[i] / temp - maxV));
    sum += exps[i];
  }
  for (let i = 0; i < logits.length; i++) exps[i] /= sum || 1;
  return exps;
}

function argmax(arr) {
  let best = 0;
  for (let i = 1; i < arr.length; i++) if (arr[i] > arr[best]) best = i;
  return best;
}

function sampleProbs(probs, rng = Math.random) {
  const r = rng();
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i];
    if (r <= acc) return i;
  }
  return probs.length - 1;
}

const N_IN = 8;
const N_ACT = GREEN_OPTIONS.length; // 5 discrete duration choices

export class DQNAgent {
  constructor(dueling = false, seed = 101) {
    this.dueling = dueling;
    this.rng = createSeededRng(seed);
    this.qNet = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.targetNet = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.targetNet.cloneWeightsFrom(this.qNet);
    this.buffer = [];
    this.maxBuf = 1200;
    this.gamma = 0.85;
    this.eps = 0.55;
    this.steps = 0;
  }

  qValues(net, state) {
    const cache = net.forward(state);
    if (!this.dueling) return { cache, q: cache.out };
    let mean = 0;
    for (let i = 0; i < N_ACT; i++) mean += cache.out[i];
    mean /= N_ACT;
    const q = new Float64Array(N_ACT);
    for (let i = 0; i < N_ACT; i++) q[i] = mean + (cache.out[i] - mean);
    return { cache, q };
  }

  act(state, evalMode = false) {
    if (!evalMode && this.rng() < this.eps) return Math.floor(this.rng() * N_ACT);
    return argmax(this.qValues(this.qNet, state).q);
  }

  learnStep(s, a, r, sNext, done) {
    if (this.buffer.length >= this.maxBuf) this.buffer.shift();
    this.buffer.push({ s, a, r, sNext, done });
    this.steps++;
    this.eps = Math.max(0.05, this.eps * 0.996);
    if (this.buffer.length < 16) return;

    for (let b = 0; b < 12; b++) {
      const tr = this.buffer[Math.floor(this.rng() * this.buffer.length)];
      const { cache, q } = this.qValues(this.qNet, tr.s);
      const { q: qNextTarg } = this.qValues(this.targetNet, tr.sNext);
      let nextV = 0;
      if (!tr.done) {
        if (this.dueling) {
          const { q: qNextOnl } = this.qValues(this.qNet, tr.sNext);
          nextV = qNextTarg[argmax(qNextOnl)];
        } else {
          nextV = Math.max(...qNextTarg);
        }
      }
      const target = tr.r + this.gamma * nextV;
      const dOut = new Float64Array(N_ACT);
      dOut[tr.a] = q[tr.a] - target;
      this.qNet.backward(cache, dOut, 0.014);
    }
    if (this.steps % 30 === 0) this.targetNet.cloneWeightsFrom(this.qNet);
  }
}

export class PPOAgent {
  constructor(seed = 202) {
    this.rng = createSeededRng(seed);
    this.actor = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.qCritic = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.targetCritic = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.targetCritic.cloneWeightsFrom(this.qCritic);
    this.criticBuf = [];
    this.traj = [];
    this.gamma = 0.85;
  }

  act(state, evalMode = false) {
    const probs = softmax(this.actor.forward(state).out, 1.0);
    if (evalMode) return argmax(probs);
    const action = sampleProbs(probs, this.rng);
    return { action, prob: probs[action] };
  }

  record(s, a, oldProb, r, sNext, done) {
    const item = { s, a, oldProb, r, sNext, done };
    this.traj.push(item);
    if (this.criticBuf.length >= 1000) this.criticBuf.shift();
    this.criticBuf.push(item);
  }

  finishEpisode() {
    const T = this.traj.length;
    if (!T) return;

    for (let step = 0; step < Math.min(250, this.criticBuf.length * 3); step++) {
      const { s, a, r, sNext, done } = this.criticBuf[Math.floor(this.rng() * this.criticBuf.length)];
      const nextProbs = softmax(this.actor.forward(sNext).out, 1.0);
      const nextQ = this.targetCritic.forward(sNext).out;
      let vNext = 0;
      if (!done) for (let k = 0; k < N_ACT; k++) vNext += nextProbs[k] * nextQ[k];
      const qTarget = r + this.gamma * vNext;
      const qCache = this.qCritic.forward(s);
      const dQ = new Float64Array(N_ACT);
      dQ[a] = qCache.out[a] - qTarget;
      this.qCritic.backward(qCache, dQ, 0.014);
    }
    this.targetCritic.cloneWeightsFrom(this.qCritic);

    for (let epoch = 0; epoch < 6; epoch++) {
      const advArr = new Float64Array(T);
      let meanA = 0;
      const cachedProbs = [];
      const cachedCaches = [];
      for (let t = 0; t < T; t++) {
        const aCache = this.actor.forward(this.traj[t].s);
        const probs = softmax(aCache.out, 1.0);
        const qVals = this.targetCritic.forward(this.traj[t].s).out;
        let vCur = 0;
        for (let k = 0; k < N_ACT; k++) vCur += probs[k] * qVals[k];
        advArr[t] = qVals[this.traj[t].a] - vCur;
        meanA += advArr[t];
        cachedProbs.push(probs);
        cachedCaches.push(aCache);
      }
      meanA /= T;
      let stdA = 0;
      for (let t = 0; t < T; t++) stdA += (advArr[t] - meanA) ** 2;
      stdA = Math.sqrt(stdA / T) + 1e-6;

      for (let t = 0; t < T; t++) {
        const { a, oldProb } = this.traj[t];
        const probs = cachedProbs[t];
        const normAdv = (advArr[t] - meanA) / stdA;
        const ratio = probs[a] / Math.max(oldProb, 1e-4);
        if ((normAdv > 0 && ratio > 1.2) || (normAdv < 0 && ratio < 0.8)) continue;

        const dLogits = new Float64Array(N_ACT);
        for (let k = 0; k < N_ACT; k++) dLogits[k] = -normAdv * ((k === a ? 1 : 0) - probs[k]);
        this.actor.backward(cachedCaches[t], dLogits, 0.015);
      }
    }
    this.traj = [];
  }
}

export class SACAgent {
  constructor(seed = 303) {
    this.rng = createSeededRng(seed);
    this.actor = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.qNet = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.targetQ = new TinyMLP(N_IN, 24, N_ACT, this.rng);
    this.targetQ.cloneWeightsFrom(this.qNet);
    this.buffer = [];
    this.maxBuf = 1200;
    this.gamma = 0.85;
    this.alpha = 0.22;
    this.steps = 0;
  }

  act(state, evalMode = false) {
    const probs = softmax(this.actor.forward(state).out, 1.0);
    return evalMode ? argmax(probs) : sampleProbs(probs, this.rng);
  }

  learnStep(s, a, r, sNext, done) {
    if (this.buffer.length >= this.maxBuf) this.buffer.shift();
    this.buffer.push({ s, a, r, sNext, done });
    this.steps++;
    if (this.buffer.length < 16) return;

    for (let b = 0; b < 12; b++) {
      const tr = this.buffer[Math.floor(this.rng() * this.buffer.length)];
      const nextProbs = softmax(this.actor.forward(tr.sNext).out, 1.0);
      const nextQ = this.targetQ.forward(tr.sNext).out;
      let vSoft = 0;
      if (!tr.done) {
        for (let k = 0; k < N_ACT; k++) vSoft += nextProbs[k] * (nextQ[k] - this.alpha * Math.log(Math.max(nextProbs[k], 1e-6)));
      }
      const qTarget = tr.r + this.gamma * vSoft;
      const qCache = this.qNet.forward(tr.s);
      const dQ = new Float64Array(N_ACT);
      dQ[tr.a] = qCache.out[tr.a] - qTarget;
      this.qNet.backward(qCache, dQ, 0.014);

      const aCache = this.actor.forward(tr.s);
      const probs = softmax(aCache.out, 1.0);
      const qVals = this.qNet.forward(tr.s).out;
      const softTargets = softmax(qVals, this.alpha);
      const dLogits = new Float64Array(N_ACT);
      for (let k = 0; k < N_ACT; k++) dLogits[k] = probs[k] - softTargets[k];
      this.actor.backward(aCache, dLogits, 0.014);
    }
    if (this.steps % 30 === 0) this.targetQ.cloneWeightsFrom(this.qNet);
  }
}

export function runWebsterOnTrace(ratesVph, trace, splits) {
  const env = new FourPhaseSimEnv(ratesVph, trace.length, 2);
  env.setTrace(trace);
  env.reset();
  let pIdx = 0;
  let greenLeft = splits.greens[0];
  let totalWait = 0;
  let throughput = 0;
  let switches = 0;
  let yellowLeft = 0;

  for (let t = 0; t < trace.length; t++) {
    let serving = -1;
    if (yellowLeft > 0) {
      yellowLeft--;
      if (yellowLeft === 0) {
        pIdx = (pIdx + 1) % 4;
        greenLeft = splits.greens[pIdx];
      }
    } else {
      serving = pIdx;
      greenLeft--;
      if (greenLeft <= 0 && t < trace.length - 1) {
        yellowLeft = splits.yellows[pIdx];
        switches++;
      }
    }
    const res = env.tickOneSecond(serving);
    totalWait += res.qSum;
    throughput += res.served;
  }

  return {
    policy: "webster",
    totalWait: Math.round(totalWait),
    avgWaitPerVeh: env.spawnedTotal > 0 ? +(totalWait / env.spawnedTotal).toFixed(2) : 0,
    throughput: Math.round(throughput),
    switches,
    reward: -Math.round(totalWait + switches * 3.0),
  };
}

export function evaluateAgentOnTrace(policyName, agent, ratesVph, trace) {
  const env = new FourPhaseSimEnv(ratesVph, trace.length, 2);
  env.setTrace(trace);
  let state = env.reset();
  let lastInfo = null;
  while (env.t < trace.length) {
    const act = agent.act(state, true);
    const res = env.stepPhase(typeof act === "object" ? act.action : act);
    state = res.state;
    lastInfo = res.info;
  }
  return { policy: policyName, ...lastInfo };
}
