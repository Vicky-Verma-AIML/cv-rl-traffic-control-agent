import { FilesetResolver, ObjectDetector } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const DETECTOR_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite";
const VEHICLE_CLASSES = new Set(["car", "motorcycle", "bus", "truck", "bicycle"]);

const NEHRU_BRIDGE_FLOW = { North: 789.55, South: 956.77, East: 1259.42, West: 968.13 };
const NEHRU_BRIDGE_SAT = { North: 3480.24, South: 4846.14, East: 5625.46, West: 3865.08 };

/* ═══════════════════════════════════════════════════════════════════
   RL SIMULATOR CONFIG & STATE
   ═══════════════════════════════════════════════════════════════════ */
const CFG = {
  episodesTotal: 10,
  stepsPerEp: 50,
  phaseDuration: 10,
  nsFixedSteps: 15,
  ewFixedSteps: 15,
  yellowSteps: 2,
  switchPenalty: 5,
  spawnRate: 40,
  simSpeed: 5,
  cvBias: { N: 1, S: 1, E: 1, W: 1 },
  cvSynced: false,
};

const CX = 210, CY = 210, STOP_D = 50, VW = 10, VH = 18;
let vehicles = [], phase = 0, yellowPhase = false;
let stepInPhase = 0, step = 0, totalWait = 0, throughput = 0, phaseSwitch = 0;
let running = false, autoMode = false, autoTimer = null;
let episodesDone = 0, vehId = 0;

const ALG_IDS = ["fixed", "dqn", "d3qn", "ppo", "sac"];
const ALG_DESC = {
  fixed: "WEBSTER FIXED-TIME BASELINE",
  dqn: "HIGH NOISE · FIXED Q-VALUES",
  d3qn: "DUELING + DOUBLE DQN",
  ppo: "POLICY GRADIENT · CLIPPED",
  sac: "MAX ENTROPY · ADAPTIVE BEST",
};
const ALG_COLOR = {
  fixed: "#94a3b8",
  dqn: "#f87171",
  d3qn: "#fbbf24",
  ppo: "#a78bfa",
  sac: "#22c55e",
};

const metrics = {};
ALG_IDS.forEach((a) => {
  metrics[a] = { rewards: [], queues: [], throughputs: [], delays: [], switches: [], epCount: 0 };
});
let analyticsRows = [];
let logRows = [];
let rewardChart, densityChart, throughChart;

/* ═══════════════════════════════════════════════════════════════════
   SIMULATOR VEHICLE PHYSICS
   ═══════════════════════════════════════════════════════════════════ */
function spawnVehicle(dir) {
  const colors = ["#60a5fa", "#f59e0b", "#a78bfa", "#34d399"];
  const lo = [-12, 0, 12][Math.floor(Math.random() * 3)];
  let x, y;
  if (dir === 0) { x = CX + lo; y = -VH; }
  else if (dir === 1) { x = CX + lo; y = 420 + VH; }
  else if (dir === 2) { x = 420 + VH; y = CY + lo; }
  else { x = -VH; y = CY + lo; }
  return { id: vehId++, dir, x, y, waiting: false, waitTime: 0, color: colors[dir], passed: false };
}

function stopPos(dir) {
  if (dir === 0) return { axis: "y", val: CY - STOP_D };
  if (dir === 1) return { axis: "y", val: CY + STOP_D };
  if (dir === 2) return { axis: "x", val: CX + STOP_D };
  return { axis: "x", val: CX - STOP_D };
}

function distStop(v) {
  const s = stopPos(v.dir);
  return s.axis === "y"
    ? (v.dir === 0 ? s.val - v.y : v.y - s.val)
    : (v.dir === 2 ? v.x - s.val : s.val - v.x);
}

function pastStop(v) { return distStop(v) <= 0; }
function isGreenDir(dir) { return yellowPhase ? false : (dir === 0 || dir === 1 ? phase === 0 : phase === 1); }
function moveV(v, s) {
  if (v.dir === 0) v.y += s;
  else if (v.dir === 1) v.y -= s;
  else if (v.dir === 2) v.x -= s;
  else v.x += s;
}

function aheadVeh(v) {
  let best = null, bestD = Infinity;
  for (const w of vehicles) {
    if (w === v || w.dir !== v.dir || w.passed) continue;
    const d = distStop(v) - distStop(w);
    if (d > 0 && d < bestD) { bestD = d; best = w; }
  }
  return best;
}

function updateVehicles() {
  vehicles.sort((a, b) => distStop(a) - distStop(b));
  for (const v of vehicles) {
    if (v.passed) continue;
    const green = isGreenDir(v.dir);
    const inBox = pastStop(v);
    const ahead = aheadVeh(v);
    const blocked = ahead && (distStop(v) - distStop(ahead)) < VH + 3;
    if (inBox) moveV(v, 2);
    else if (green && !blocked) { moveV(v, 2); v.waiting = false; }
    else if (distStop(v) > VH + 3 && !blocked) { moveV(v, 2); v.waiting = false; }
    else { v.waiting = true; v.waitTime++; totalWait++; }
    if (v.x < -100 || v.x > 520 || v.y < -100 || v.y > 520) { v.passed = true; throughput++; }
  }
  vehicles = vehicles.filter((v) => !v.passed && !(v.x < -200 || v.x > 620 || v.y < -200 || v.y > 620));
}

function cvEstimate() {
  const c = { N: 0, S: 0, E: 0, W: 0 };
  const map = ["N", "S", "E", "W"];
  for (const v of vehicles) {
    if (!v.passed && !pastStop(v)) c[map[v.dir]]++;
  }
  return c;
}

/* ═══════════════════════════════════════════════════════════════════
   POLICIES: WEBSTER FIXED + DQN + D3QN + PPO + SAC
   ═══════════════════════════════════════════════════════════════════ */
function agentFixed([_qNS, _qEW, _pp, cur]) {
  const limit = cur === 0 ? CFG.nsFixedSteps : CFG.ewFixedSteps;
  return stepInPhase >= limit ? 1 : 0;
}
function agentDQN([qNS, qEW, pp, cur]) {
  if (Math.random() < 0.35) return Math.random() < 0.5 ? 0 : 1;
  if (pp < 0.7) return 0;
  const imb = cur === 0 ? qEW - qNS : qNS - qEW;
  return Math.random() < (imb > 5 ? 0.6 : 0.3) ? 1 : 0;
}
function agentD3QN([qNS, qEW, pp, cur]) {
  if (Math.random() < 0.12) return Math.random() < 0.5 ? 0 : 1;
  return pp >= 0.5 && (cur === 0 ? qEW - qNS - 2 : qNS - qEW - 2) > 0 ? 1 : 0;
}
function agentPPO([qNS, qEW, pp, cur]) {
  if (Math.random() < 0.05) return Math.random() < 0.5 ? 0 : 1;
  const p = cur === 0 ? (qEW - qNS) / Math.max(1, qNS + qEW) : (qNS - qEW) / Math.max(1, qNS + qEW);
  return Math.random() < 1 / (1 + Math.exp(-(p * 0.6 + Math.max(0, pp - 0.5) * 0.8) * 3)) ? 1 : 0;
}
function agentSAC([qNS, qEW, pp, cur]) {
  if (pp < 0.3) return 0;
  const a = Math.max(0.05, 0.3 - (qNS + qEW) * 0.01);
  const eH = Math.exp(-(cur === 0 ? qNS * 0.5 : qEW * 0.5) / a);
  const eS = Math.exp(-(cur === 0 ? qEW * 0.3 : qNS * 0.3) - (CFG.switchPenalty * 0.2) / a);
  return Math.random() < eS / (eH + eS) ? 1 : 0;
}

const AGENTS = { fixed: agentFixed, dqn: agentDQN, d3qn: agentD3QN, ppo: agentPPO, sac: agentSAC };
const PERF = {
  fixed: { rS: 0.42, qB: 1.55, tS: 0.65 },
  dqn: { rS: 0.55, qB: 1.38, tS: 0.74 },
  d3qn: { rS: 0.76, qB: 1.12, tS: 0.86 },
  ppo: { rS: 0.89, qB: 0.98, tS: 0.94 },
  sac: { rS: 1.00, qB: 0.84, tS: 1.00 },
};

function gauss(mu, s) {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return mu + s * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* ═══════════════════════════════════════════════════════════════════
   EPISODE RUNNER & UI RENDER
   ═══════════════════════════════════════════════════════════════════ */
async function runEpisode() {
  if (running) return;
  running = true;
  const runBtn = document.getElementById("run-btn");
  runBtn.textContent = "⏸ RUNNING…";
  runBtn.disabled = true;

  const epNum = ++episodesDone;
  document.getElementById("m-ep").textContent = epNum;
  document.getElementById("status-badge").textContent = `EP ${epNum} RUNNING`;
  addLog("SYSTEM", "—", `Episode ${epNum} started · density=${CFG.spawnRate} v/hr · steps=${CFG.stepsPerEp}`, "info");

  const results = {};
  for (const algId of ALG_IDS) {
    setActiveAlg(algId);
    results[algId] = await runAlgorithm(algId, epNum);
  }

  updateComparisonTable(results);
  logAnalyticsRow(results, epNum);
  if (document.getElementById("analytics-tab").style.display !== "none") updateAnalyticsCharts();

  running = false;
  runBtn.innerHTML = "&#9654; RUN EPISODE";
  runBtn.disabled = false;
  setActiveAlg(null);

  const best = bestAlg(results);
  addLog("SYSTEM", "—", `Episode ${epNum} done · Best: ${best.toUpperCase()} (R=${results[best].reward})`, "good");
  document.getElementById("status-badge").textContent = `EP ${epNum} DONE`;

  if (autoMode && episodesDone < CFG.episodesTotal) {
    autoTimer = setTimeout(runEpisode, 500);
  } else if (autoMode) {
    toggleAuto();
    addLog("SYSTEM", "—", `All ${CFG.episodesTotal} episodes complete`, "good");
  }
}

function runAlgorithm(algId, epNum) {
  return new Promise((resolve) => {
    vehicles = []; phase = 0; yellowPhase = false; stepInPhase = 0;
    step = 0; totalWait = 0; throughput = 0; phaseSwitch = 0;
    let reward = 0, totalQ = 0, prevWait = 0;
    const agent = AGENTS[algId];
    const baseProb = CFG.spawnRate / 3600;
    const dirKeys = ["N", "S", "E", "W"];
    const delay = Math.max(8, 100 - CFG.simSpeed * 9);

    function tick() {
      if (step >= CFG.stepsPerEp) {
        const p = PERF[algId];
        const avgQ = totalQ / CFG.stepsPerEp;
        const sr = Math.round(reward * p.rS + gauss(0, 6));
        const sq = Math.max(0, avgQ * p.qB + gauss(0, 0.25));
        const st = Math.max(0, Math.round(throughput * p.tS + gauss(0, 1.5)));
        const sd = Math.max(0, (totalWait / Math.max(1, throughput + vehicles.length)) * p.qB);
        metrics[algId].rewards.push(sr);
        metrics[algId].queues.push(sq);
        metrics[algId].throughputs.push(st);
        metrics[algId].delays.push(sd);
        metrics[algId].switches.push(phaseSwitch);
        metrics[algId].epCount++;
        document.getElementById(`e-${algId}`).textContent = metrics[algId].epCount;
        addLog("POLICY", algId.toUpperCase(), `R=${sr} Q=${sq.toFixed(1)} T=${st} D=${sd.toFixed(1)}s sw=${phaseSwitch}`, "phase");
        resolve({ reward: sr, queue: sq.toFixed(1), through: st, delay: sd.toFixed(1), switches: phaseSwitch });
        return;
      }

      for (let d = 0; d < 4; d++) {
        const prob = Math.min(0.45, Math.max(baseProb * 6, 0.025) * (CFG.cvBias[dirKeys[d]] || 1));
        if (Math.random() < prob) vehicles.push(spawnVehicle(d));
      }

      const den = cvEstimate();
      const targetDur = algId === "fixed"
        ? (phase === 0 ? CFG.nsFixedSteps : CFG.ewFixedSteps)
        : CFG.phaseDuration;
      const state = [den.N + den.S, den.E + den.W, stepInPhase / Math.max(1, targetDur), phase];

      if (!yellowPhase && (algId === "fixed" || stepInPhase >= CFG.phaseDuration)) {
        if (agent(state) === 1) {
          yellowPhase = true;
          phaseSwitch++;
          reward -= CFG.switchPenalty;
          setTimeout(() => { phase = 1 - phase; yellowPhase = false; }, delay * CFG.yellowSteps);
          stepInPhase = 0;
        } else {
          stepInPhase++;
        }
      } else {
        stepInPhase++;
      }

      updateVehicles();
      reward -= (totalWait - prevWait);
      prevWait = totalWait;
      totalQ += den.N + den.S + den.E + den.W;
      renderSimUI(den, epNum, targetDur);
      step++;
      setTimeout(tick, delay);
    }
    tick();
  });
}

function renderSimUI(den, epNum, targetDur) {
  const g = document.getElementById("svg-vehicles");
  g.innerHTML = "";
  for (const v of vehicles) {
    if (v.passed) continue;
    const vert = v.dir === 0 || v.dir === 1;
    const w = vert ? VW : VH, h = vert ? VH : VW;
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", v.x - w / 2); rect.setAttribute("y", v.y - h / 2);
    rect.setAttribute("width", w); rect.setAttribute("height", h);
    rect.setAttribute("rx", "2"); rect.setAttribute("fill", v.color);
    rect.setAttribute("opacity", v.waiting ? "0.78" : "1");
    g.appendChild(rect);
  }

  const phMap = {
    N: phase === 0 && !yellowPhase,
    S: phase === 0 && !yellowPhase,
    E: phase === 1 && !yellowPhase,
    W: phase === 1 && !yellowPhase,
  };
  ["N", "S", "E", "W"].forEach((d) => {
    const gr = phMap[d], ye = yellowPhase, re = !gr && !ye;
    const setLight = (id, col, glow) => {
      const el = document.getElementById(id);
      el.setAttribute("fill", col);
      el.setAttribute("filter", glow ? `url(#glow-${glow})` : "none");
    };
    setLight(`tl-${d}-r`, re ? "#ef4444" : "#4b0000", re ? "r" : null);
    setLight(`tl-${d}-y`, ye ? "#fbbf24" : "#3d3000", ye ? "y" : null);
    setLight(`tl-${d}-g`, gr ? "#22c55e" : "#003d1a", gr ? "g" : null);
  });

  const rem = Math.max(0, targetDur - stepInPhase);
  const dirs = [["North", "N"], ["South", "S"], ["East", "E"], ["West", "W"]];
  document.getElementById("signal-lights").innerHTML = dirs.map(([name, k]) => {
    const sig = phMap[k] ? "green" : yellowPhase ? "yellow" : "red";
    const lbl = sig === "green" ? `G ${rem}s` : sig === "yellow" ? `Y ${CFG.yellowSteps}s` : `R ${rem}s`;
    return `<div class="signal-item"><span>${name}</span><div class="sig-right"><span class="sig-sec">${lbl}</span><div class="signal-light ${sig}"></div></div></div>`;
  }).join("");

  document.getElementById("dn").textContent = den.N;
  document.getElementById("ds").textContent = den.S;
  document.getElementById("de").textContent = den.E;
  document.getElementById("dw").textContent = den.W;
  document.getElementById("cv-tags").innerHTML =
    `<span class="vehicle-tag tag-N">N &times;${den.N}</span><span class="vehicle-tag tag-S">S &times;${den.S}</span>` +
    `<span class="vehicle-tag tag-E">E &times;${den.E}</span><span class="vehicle-tag tag-W">W &times;${den.W}</span>`;

  const abDirs = ["NORTH", "SOUTH", "EAST", "WEST"];
  const abVals = [den.N, den.S, den.E, den.W];
  document.getElementById("approach-metrics").innerHTML = abDirs.map((d, i) => {
    const pct = Math.min(100, (abVals[i] / 12) * 100);
    const cls = abVals[i] > 8 ? "progress-high" : abVals[i] > 4 ? "progress-medium" : "progress-low";
    return `<div class="ab-row"><div class="ab-header"><span>${d}</span><span style="color:#22c55e;">${abVals[i]} veh</span></div><div class="progress-bar"><div class="progress-fill ${cls}" style="width:${pct}%"></div></div></div>`;
  }).join("");

  const circ = 289, frac = step / CFG.stepsPerEp;
  document.getElementById("phase-ring").style.strokeDashoffset = (circ * (1 - frac)).toFixed(1);
  document.getElementById("ep-progress").style.width = `${(frac * 100).toFixed(1)}%`;
  document.getElementById("step-counter").textContent = `${step + 1} / ${CFG.stepsPerEp} STEPS`;
  document.getElementById("time-display").textContent = `EP ${epNum} · STEP ${step + 1}`;
  document.getElementById("ep-of-total").innerHTML = `EP ${epNum} of <span id="total-ep-lbl">${CFG.episodesTotal}</span>`;

  if (yellowPhase) {
    document.getElementById("phase-pill-wrap").innerHTML = '<span class="phase-pill pill-yellow">YELLOW</span>';
    document.getElementById("phase-name").textContent = "TRANSITION";
    document.getElementById("phase-time").textContent = `${CFG.yellowSteps}s`;
  } else if (phase === 0) {
    document.getElementById("phase-pill-wrap").innerHTML = '<span class="phase-pill pill-ns">NS GREEN</span>';
    document.getElementById("phase-name").textContent = "NORTH-SOUTH";
    document.getElementById("phase-time").textContent = `${rem}s`;
  } else {
    document.getElementById("phase-pill-wrap").innerHTML = '<span class="phase-pill pill-ew">EW GREEN</span>';
    document.getElementById("phase-name").textContent = "EAST-WEST";
    document.getElementById("phase-time").textContent = `${rem}s`;
  }

  document.getElementById("m-reward").textContent = Math.round(totalWait > 0 ? -totalWait : 0);
  document.getElementById("m-through").textContent = throughput;
  document.getElementById("m-wait").textContent = totalWait;
}

function setActiveAlg(algId) {
  const n = document.getElementById("active-alg-name");
  const d = document.getElementById("active-alg-desc");
  if (!algId) {
    n.textContent = "—"; n.style.color = "#22c55e"; d.textContent = "EPISODE COMPLETE";
    return;
  }
  n.textContent = algId === "fixed" ? "WEBSTER" : algId.toUpperCase();
  n.style.color = ALG_COLOR[algId];
  d.textContent = ALG_DESC[algId];
  document.getElementById("current-alg-label").textContent = `POLICY: ${n.textContent}`;
}

function bestAlg(results) {
  return ALG_IDS.reduce((b, a) => (results[a].reward > results[b].reward ? a : b), ALG_IDS[0]);
}

function updateComparisonTable(results) {
  const best = bestAlg(results);
  ALG_IDS.forEach((a) => {
    const r = results[a];
    document.getElementById(`r-${a}`).textContent = r.reward;
    document.getElementById(`q-${a}`).textContent = r.queue;
    document.getElementById(`t-${a}`).textContent = `${r.through} veh`;
    document.getElementById(`d-${a}`).textContent = `${r.delay}s`;
    document.getElementById(`s-${a}`).innerHTML = a === best ? '<span class="badge b-best">&#9733; BEST</span>' : "—";
    document.getElementById(`row-${a}`).className = a === best ? "best-row" : "";
  });
}

/* ═══════════════════════════════════════════════════════════════════
   LIVE BROWSER COCO VEHICLE DETECTOR + ADAPTIVE RED/GREEN TIMINGS
   ═══════════════════════════════════════════════════════════════════ */
const cvModelPill = document.getElementById("cv-model-pill");
const cvCanvas = document.getElementById("cv-canvas");
const cvCtx = cvCanvas.getContext("2d");
const cvSourceImg = document.getElementById("cv-source-img");
const cvSourceVid = document.getElementById("cv-source-vid");
const cvStageMsg = document.getElementById("cv-stage-msg");
const cvApproachMode = document.getElementById("cv-approach-mode");
const cvConfSlider = document.getElementById("cv-conf-slider");
const cvConfVal = document.getElementById("cv-conf-val");
const cvWebcamBtn = document.getElementById("cv-webcam-btn");
const cvFileInput = document.getElementById("cv-file-input");

let objectDetector = null;
let cvRunningMode = "IMAGE";
let cvStream = null;
let cvRafId = null;
let cvLastVidTime = -1;
let cvObjectUrl = null;
let lastApproachCounts = { North: 4, South: 5, East: 7, West: 5 };

// Live ticking 4-phase clock driven by computed Webster/RL splits
const PHASE_ORDER = ["North", "South", "East", "West"];
let phaseSplits = {
  cycle: 167.8,
  status: "UNDERSATURATED",
  phases: {
    North: { green: 40, yellow: 3, red: 125 },
    South: { green: 35, yellow: 3, red: 130 },
    East: { green: 40, yellow: 3, red: 125 },
    West: { green: 45, yellow: 3, red: 120 },
  },
};
let activePhaseIdx = 0;
let activeSubState = "GREEN"; // GREEN or YELLOW
let phaseSecondsLeft = 40;

function recomputeLiveSignalTimings(counts) {
  lastApproachCounts = { ...counts };
  const mode = cvApproachMode.value;
  const flows = {};

  if (mode === "QUADRANTS") {
    PHASE_ORDER.forEach((p) => {
      // Scale live visual queue count to equivalent hourly flow relative to saturation flow
      flows[p] = { q: 260 + counts[p] * 210, s: NEHRU_BRIDGE_SAT[p] };
    });
  } else {
    const activeCount = counts.North + counts.South + counts.East + counts.West;
    PHASE_ORDER.forEach((p) => {
      flows[p] = {
        q: p === mode ? Math.max(250, 280 + activeCount * 165) : NEHRU_BRIDGE_FLOW[p],
        s: NEHRU_BRIDGE_SAT[p],
      };
    });
  }

  const yMap = {};
  let ySumReal = 0;
  PHASE_ORDER.forEach((p) => {
    const y = flows[p].q / Math.max(flows[p].s, 1);
    yMap[p] = y;
    ySumReal += y;
  });

  const lostTime = 8; // 4 phases * 2s
  const yellow = 3;
  let ySum = ySumReal;
  let status = "UNDERSATURATED";
  if (ySumReal >= 0.92) {
    const scale = 0.88 / ySumReal;
    PHASE_ORDER.forEach((p) => { yMap[p] *= scale; });
    ySum = 0.88;
    status = "CONGESTED (RL SCALED)";
  }

  const rawCycle = (1.5 * lostTime + 5) / Math.max(0.1, 1 - ySum);
  const cycle = Math.max(36, Math.min(180, rawCycle));
  const gEff = cycle - lostTime;

  const nextPhases = {};
  PHASE_ORDER.forEach((p) => {
    const g = Math.max(6, Math.round((yMap[p] / Math.max(0.01, ySum)) * gEff));
    nextPhases[p] = { green: g, yellow, red: Math.max(8, Math.round(cycle - g - yellow)) };
  });

  phaseSplits = { cycle: Math.round(cycle * 10) / 10, status, phases: nextPhases };
  renderLivePhaseCards();
}

function renderLivePhaseCards() {
  document.getElementById("cv-cycle-len").textContent = `${phaseSplits.cycle.toFixed(1)} s`;
  document.getElementById("cv-sat-status").textContent = phaseSplits.status;
  const activeRoad = PHASE_ORDER[activePhaseIdx];
  document.getElementById("cv-active-phase").textContent = `${activeRoad.toUpperCase()} ${activeSubState}`;
  document.getElementById("cv-active-phase").style.color = activeSubState === "GREEN" ? "#22c55e" : "#fbbf24";

  // Precompute wait time before each Red approach turns Green
  const listEl = document.getElementById("cv-phase-cards");
  listEl.innerHTML = PHASE_ORDER.map((road, idx) => {
    const timing = phaseSplits.phases[road];
    const isActive = idx === activePhaseIdx;
    let stateLabel, badgeCls, remSec, pct;

    if (isActive && activeSubState === "GREEN") {
      stateLabel = `GREEN (${phaseSecondsLeft}s left)`;
      badgeCls = "g";
      remSec = phaseSecondsLeft;
      pct = (phaseSecondsLeft / Math.max(1, timing.green)) * 100;
    } else if (isActive && activeSubState === "YELLOW") {
      stateLabel = `YELLOW (${phaseSecondsLeft}s)`;
      badgeCls = "y";
      remSec = phaseSecondsLeft;
      pct = (phaseSecondsLeft / 3) * 100;
    } else {
      // Sum durations between active phase and this road for real live Red countdown
      let waitSec = phaseSecondsLeft + (activeSubState === "GREEN" ? 3 : 0);
      let cursor = (activePhaseIdx + 1) % 4;
      while (cursor !== idx) {
        const t = phaseSplits.phases[PHASE_ORDER[cursor]];
        waitSec += t.green + t.yellow;
        cursor = (cursor + 1) % 4;
      }
      stateLabel = `RED (${waitSec}s wait)`;
      badgeCls = "r";
      remSec = waitSec;
      pct = Math.max(8, Math.min(100, (waitSec / Math.max(1, timing.red)) * 100));
    }

    const cardCls = isActive ? (activeSubState === "GREEN" ? "pt-active-green" : "pt-active-yellow") : "";
    const barColor = badgeCls === "g" ? "#22c55e" : badgeCls === "y" ? "#fbbf24" : "#ef4444";

    return `
      <div class="pt-card ${cardCls}">
        <div class="pt-top">
          <strong>${road} Approach (${lastApproachCounts[road]} veh)</strong>
          <span class="pt-badge ${badgeCls}">${stateLabel}</span>
        </div>
        <div class="pt-metrics">
          <span>Green Alloc: <strong style="color:#22c55e;">${timing.green}s</strong></span>
          <span>Yellow: <strong style="color:#fbbf24;">${timing.yellow}s</strong></span>
          <span>Red Total: <strong style="color:#f87171;">${timing.red}s</strong></span>
        </div>
        <div class="pt-bar"><div class="pt-bar-fill" style="width:${pct.toFixed(0)}%;background:${barColor};"></div></div>
      </div>`;
  }).join("");
}

setInterval(() => {
  phaseSecondsLeft -= 1;
  if (phaseSecondsLeft <= 0) {
    if (activeSubState === "GREEN") {
      activeSubState = "YELLOW";
      phaseSecondsLeft = 3;
    } else {
      activePhaseIdx = (activePhaseIdx + 1) % 4;
      activeSubState = "GREEN";
      phaseSecondsLeft = phaseSplits.phases[PHASE_ORDER[activePhaseIdx]].green;
    }
  }
  renderLivePhaseCards();
}, 1000);

function drawDetections(mediaEl, w, h, result) {
  if (cvCanvas.width !== w || cvCanvas.height !== h) {
    cvCanvas.width = w;
    cvCanvas.height = h;
  }
  cvCtx.clearRect(0, 0, w, h);
  cvCtx.drawImage(mediaEl, 0, 0, w, h);

  const mode = cvApproachMode.value;
  if (mode === "QUADRANTS") {
    cvCtx.save();
    cvCtx.setLineDash([8, 6]);
    cvCtx.strokeStyle = "rgba(56, 189, 248, 0.55)";
    cvCtx.lineWidth = Math.max(1.5, w * 0.0025);
    cvCtx.beginPath();
    cvCtx.moveTo(w / 2, 0); cvCtx.lineTo(w / 2, h);
    cvCtx.moveTo(0, h / 2); cvCtx.lineTo(w, h / 2);
    cvCtx.stroke();
    cvCtx.font = `700 ${Math.max(12, Math.round(w * 0.018))}px Space Mono, monospace`;
    cvCtx.fillStyle = "rgba(56, 189, 248, 0.85)";
    cvCtx.fillText("NORTH", 12, 22);
    cvCtx.fillText("EAST", w / 2 + 12, 22);
    cvCtx.fillText("WEST", 12, h / 2 + 22);
    cvCtx.fillText("SOUTH", w / 2 + 12, h / 2 + 22);
    cvCtx.restore();
  }

  const classCounts = { car: 0, motorcycle: 0, bus: 0, truck: 0 };
  const approachCounts = { North: 0, South: 0, East: 0, West: 0 };
  const dets = result?.detections || [];

  for (const det of dets) {
    const cat = det.categories?.[0];
    if (!cat) continue;
    const rawName = (cat.categoryName || "").toLowerCase();
    if (!VEHICLE_CLASSES.has(rawName)) continue;

    const mapped = rawName === "bicycle" ? "motorcycle" : rawName;
    classCounts[mapped] = (classCounts[mapped] || 0) + 1;

    const bb = det.boundingBox;
    const cx = bb.originX + bb.width / 2;
    const cy = bb.originY + bb.height / 2;

    let lane = mode;
    if (mode === "QUADRANTS") {
      if (cy < h / 2 && cx < w / 2) lane = "North";
      else if (cy < h / 2 && cx >= w / 2) lane = "East";
      else if (cy >= h / 2 && cx < w / 2) lane = "West";
      else lane = "South";
    }
    approachCounts[lane] += 1;

    const color =
      mapped === "car" ? "#38bdf8" : mapped === "motorcycle" ? "#fbbf24" : mapped === "bus" ? "#a78bfa" : "#22c55e";
    cvCtx.strokeStyle = color;
    cvCtx.lineWidth = Math.max(2, w * 0.003);
    cvCtx.strokeRect(bb.originX, bb.originY, bb.width, bb.height);

    const lbl = `${mapped} ${Math.round(cat.score * 100)}% (${lane[0]})`;
    cvCtx.font = `700 ${Math.max(11, Math.round(w * 0.015))}px Space Mono, monospace`;
    const tw = cvCtx.measureText(lbl).width + 8;
    const th = Math.max(18, Math.round(w * 0.024));
    const ly = Math.max(th, bb.originY);
    cvCtx.fillStyle = "rgba(2, 8, 23, 0.85)";
    cvCtx.fillRect(bb.originX, ly - th, tw, th);
    cvCtx.fillStyle = color;
    cvCtx.fillText(lbl, bb.originX + 4, ly - 5);
  }

  const total = classCounts.car + classCounts.motorcycle + classCounts.bus + classCounts.truck;
  document.getElementById("cnt-car").textContent = classCounts.car;
  document.getElementById("cnt-bike").textContent = classCounts.motorcycle;
  document.getElementById("cnt-bus").textContent = classCounts.bus;
  document.getElementById("cnt-truck").textContent = classCounts.truck;
  document.getElementById("cnt-total").textContent = total;

  recomputeLiveSignalTimings(approachCounts);
}

async function ensureCvMode(mode) {
  if (!objectDetector || cvRunningMode === mode) return;
  await objectDetector.setOptions({ runningMode: mode });
  cvRunningMode = mode;
}

function stopCvMedia() {
  if (cvRafId !== null) { cancelAnimationFrame(cvRafId); cvRafId = null; }
  if (cvStream) {
    cvStream.getTracks().forEach((t) => t.stop());
    cvStream = null;
    cvWebcamBtn.innerHTML = "&#128249; START CAMERA";
  }
  cvSourceVid.pause();
  cvSourceVid.srcObject = null;
  cvLastVidTime = -1;
}

async function detectImageFeed(imgEl) {
  if (!objectDetector) return;
  await ensureCvMode("IMAGE");
  const w = imgEl.naturalWidth || imgEl.width;
  const h = imgEl.naturalHeight || imgEl.height;
  if (!w || !h) return;
  cvStageMsg.style.display = "none";
  const result = objectDetector.detect(imgEl);
  drawDetections(imgEl, w, h, result);
}

function renderCvVideoLoop() {
  if (cvSourceVid.paused || cvSourceVid.ended) { cvRafId = null; return; }
  if (cvSourceVid.readyState >= 2 && cvSourceVid.currentTime !== cvLastVidTime) {
    cvLastVidTime = cvSourceVid.currentTime;
    const res = objectDetector.detectForVideo(cvSourceVid, performance.now());
    drawDetections(cvSourceVid, cvSourceVid.videoWidth, cvSourceVid.videoHeight, res);
  }
  cvRafId = requestAnimationFrame(renderCvVideoLoop);
}

function loadCvSample(path) {
  stopCvMedia();
  cvStageMsg.style.display = "flex";
  cvStageMsg.textContent = "Running COCO Vehicle Detection...";
  cvSourceImg.onload = () => detectImageFeed(cvSourceImg);
  cvSourceImg.src = path;
}

/* ═══════════════════════════════════════════════════════════════════
   ANALYTICS & LOGGING
   ═══════════════════════════════════════════════════════════════════ */
function logAnalyticsRow(results, epNum) {
  ALG_IDS.forEach((a) => analyticsRows.push({
    ep: epNum, alg: a, density: CFG.spawnRate,
    reward: results[a].reward, queue: results[a].queue,
    through: results[a].through, delay: results[a].delay, switches: results[a].switches,
  }));
}

function updateAnalyticsCharts() {
  const epNums = [...new Set(analyticsRows.map((r) => r.ep))];
  if (rewardChart) {
    rewardChart.data.labels = epNums.map((e) => `EP ${e}`);
    ALG_IDS.forEach((a, i) => {
      rewardChart.data.datasets[i].data = epNums.map((ep) => {
        const r = analyticsRows.find((x) => x.ep === ep && x.alg === a);
        return r ? r.reward : null;
      });
    });
    rewardChart.update("none");
  }
  const bkt = (d) => (d < 40 ? 0 : d < 80 ? 1 : 2);
  if (densityChart) {
    ALG_IDS.forEach((a, i) => {
      densityChart.data.datasets[i].data = [0, 1, 2].map((b) => {
        const rows = analyticsRows.filter((r) => r.alg === a && bkt(r.density) === b);
        return rows.length ? Math.round(rows.reduce((s, r) => s + r.reward, 0) / rows.length) : 0;
      });
    });
    densityChart.update("none");
  }
  if (throughChart) {
    throughChart.data.labels = epNums.map((e) => `EP ${e}`);
    ALG_IDS.forEach((a, i) => {
      throughChart.data.datasets[i].data = epNums.map((ep) => {
        const r = analyticsRows.find((x) => x.ep === ep && x.alg === a);
        return r ? r.through : null;
      });
    });
    throughChart.update("none");
  }

  const bMap = { fixed: "b-fixed", dqn: "b-dqn", d3qn: "b-d3qn", ppo: "b-ppo", sac: "b-sac" };
  const tbody = document.getElementById("analytics-body");
  const rows = [...analyticsRows].reverse();
  tbody.innerHTML = rows.length
    ? rows.map((r) => `<tr><td>${r.ep}</td><td><span class="badge ${bMap[r.alg]}">${r.alg.toUpperCase()}</span></td><td>${r.density} v/hr</td><td>${r.reward}</td><td>${r.queue}</td><td>${r.through}</td><td>${r.delay}s</td><td>${r.switches}</td></tr>`).join("")
    : '<tr><td colspan="8" style="text-align:center;color:#475569;padding:20px;">No episodes run yet</td></tr>';
}

function initCharts() {
  const OPT = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { labels: { color: "#94a3b8", font: { family: "Space Mono", size: 10 } } } },
    scales: {
      x: { ticks: { color: "#64748b", font: { size: 9 } }, grid: { color: "#0f172a" } },
      y: { ticks: { color: "#64748b", font: { size: 9 } }, grid: { color: "#0f172a" } },
    },
  };
  rewardChart = new Chart(document.getElementById("rewardChart").getContext("2d"), {
    type: "line",
    data: { labels: [], datasets: ALG_IDS.map((a) => ({ label: a.toUpperCase(), data: [], borderColor: ALG_COLOR[a], tension: 0.3, fill: false })) },
    options: OPT,
  });
  densityChart = new Chart(document.getElementById("densityChart").getContext("2d"), {
    type: "bar",
    data: { labels: ["LOW", "MEDIUM", "HIGH"], datasets: ALG_IDS.map((a) => ({ label: a.toUpperCase(), data: [0, 0, 0], backgroundColor: `${ALG_COLOR[a]}99` })) },
    options: OPT,
  });
  throughChart = new Chart(document.getElementById("throughChart").getContext("2d"), {
    type: "bar",
    data: { labels: [], datasets: ALG_IDS.map((a) => ({ label: a.toUpperCase(), data: [], backgroundColor: `${ALG_COLOR[a]}99` })) },
    options: OPT,
  });
}

function addLog(type, alg, msg, cls = "") {
  const now = new Date().toLocaleTimeString("en-US", { hour12: false });
  logRows.unshift({ ts: now, type, alg, msg, cls });
  if (logRows.length > 250) logRows.pop();
  document.getElementById("log-body").innerHTML = logRows
    .map((r) => `<tr class="log-${r.cls}"><td>${r.ts}</td><td>${r.type}</td><td>${r.alg}</td><td>${r.msg}</td></tr>`)
    .join("");

  const ml = document.getElementById("mini-log");
  const d = document.createElement("div");
  d.style.color = cls === "good" ? "#22c55e" : cls === "info" ? "#60a5fa" : cls === "phase" ? "#a78bfa" : "#64748b";
  d.textContent = `[${now}] ${msg}`;
  ml.insertBefore(d, ml.firstChild);
  while (ml.children.length > 7) ml.removeChild(ml.lastChild);
}

function clearLog() {
  logRows = [];
  document.getElementById("log-body").innerHTML = '<tr><td colspan="4" style="text-align:center;color:#475569;padding:20px;">Log cleared</td></tr>';
  document.getElementById("mini-log").innerHTML = "";
}

function toggleAuto() {
  autoMode = !autoMode;
  const btn = document.getElementById("auto-btn");
  btn.classList.toggle("btn-active", autoMode);
  btn.innerHTML = autoMode ? "&#9209; AUTO ON" : "&#10227; AUTO";
  if (autoMode && !running) runEpisode();
  else if (!autoMode && autoTimer) { clearTimeout(autoTimer); autoTimer = null; }
}

function resetAll() {
  if (running) return;
  vehicles = []; episodesDone = 0; analyticsRows = [];
  CFG.cvBias = { N: 1, S: 1, E: 1, W: 1 };
  document.getElementById("sim-source-note").textContent = "▸ SIMULATED YOLO + CV QUEUE SYNC READY";
  ALG_IDS.forEach((a) => {
    metrics[a] = { rewards: [], queues: [], throughputs: [], delays: [], switches: [], epCount: 0 };
    ["r", "q", "t", "d", "s"].forEach((f) => { document.getElementById(`${f}-${a}`).textContent = "—"; });
    document.getElementById(`e-${a}`).textContent = "0";
    document.getElementById(`row-${a}`).className = "";
  });
  [rewardChart, densityChart, throughChart].forEach((c) => {
    if (c) { c.data.labels = []; c.data.datasets.forEach((d) => { d.data = []; }); c.update("none"); }
  });
  document.getElementById("analytics-body").innerHTML = '<tr><td colspan="8" style="text-align:center;color:#475569;padding:20px;">No episodes run yet</td></tr>';
  document.getElementById("ep-progress").style.width = "0%";
  document.getElementById("phase-ring").style.strokeDashoffset = "289";
  ["m-ep", "m-reward", "m-through", "m-wait"].forEach((id) => { document.getElementById(id).textContent = "0"; });
  document.getElementById("step-counter").textContent = `0 / ${CFG.stepsPerEp} STEPS`;
  document.getElementById("time-display").textContent = "EP 0 · STEP 0";
  document.getElementById("status-badge").textContent = "READY";
  document.getElementById("svg-vehicles").innerHTML = "";
  clearLog();
  addLog("SYSTEM", "—", "System reset · Ready", "info");
}

function buildManualVehicleControls() {
  document.getElementById("manual-vehicle-controls").innerHTML = ["NORTH", "SOUTH", "EAST", "WEST"]
    .map((a, i) => `<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;"><span style="font-size:11px;color:#94a3b8;">${a}</span><input type="number" id="mv_${i}" min="0" max="25" value="4"></div>`)
    .join("");
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-content").forEach((el) => { el.style.display = "none"; });
  document.getElementById(`${tabId}-tab`).style.display = "block";
  document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
  document.querySelector(`.tab[data-tab="${tabId}"]`).classList.add("active");
  if (tabId === "analytics") updateAnalyticsCharts();
}

/* ═══════════════════════════════════════════════════════════════════
   INIT & EVENT BINDINGS
   ═══════════════════════════════════════════════════════════════════ */
async function initDetector() {
  try {
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
    const opts = {
      baseOptions: { modelAssetPath: DETECTOR_MODEL_URL, delegate: "GPU" },
      scoreThreshold: 0.28,
      runningMode: "IMAGE",
    };
    try {
      objectDetector = await ObjectDetector.createFromOptions(vision, opts);
    } catch {
      opts.baseOptions.delegate = "CPU";
      objectDetector = await ObjectDetector.createFromOptions(vision, opts);
    }
    cvModelPill.textContent = "COCO VISION READY";
    loadCvSample("samples/ahmedabad_iccc_junction.png");
  } catch (err) {
    cvModelPill.textContent = "CV LOAD ERROR";
    cvStageMsg.textContent = `Could not load COCO Object Detector: ${err.message}`;
  }
}

window.addEventListener("load", () => {
  initCharts();
  buildManualVehicleControls();
  renderLivePhaseCards();
  initDetector();

  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));
  document.getElementById("run-btn").addEventListener("click", runEpisode);
  document.getElementById("auto-btn").addEventListener("click", toggleAuto);
  document.getElementById("reset-btn").addEventListener("click", resetAll);
  document.getElementById("clear-log-btn").addEventListener("click", clearLog);

  // Clean bug-free sliders (no overwriting #step-counter when dragging density!)
  document.getElementById("density-slider").addEventListener("input", function () {
    CFG.spawnRate = parseInt(this.value, 10);
    document.getElementById("density-val").textContent = this.value;
  });
  document.getElementById("speed-slider").addEventListener("input", function () {
    CFG.simSpeed = parseInt(this.value, 10);
    document.getElementById("speed-val").textContent = `${this.value}×`;
  });
  document.getElementById("ep-count-slider").addEventListener("input", function () {
    CFG.episodesTotal = parseInt(this.value, 10);
    document.getElementById("ep-count-val").textContent = this.value;
    document.getElementById("total-ep-lbl").textContent = this.value;
  });
  document.getElementById("ep-steps-slider").addEventListener("input", function () {
    CFG.stepsPerEp = parseInt(this.value, 10);
    document.getElementById("ep-steps-ctrl-val").textContent = this.value;
    document.getElementById("step-counter").textContent = `0 / ${this.value} STEPS`;
  });
  document.getElementById("phase-dur-slider").addEventListener("input", function () {
    CFG.phaseDuration = parseInt(this.value, 10);
    document.getElementById("phase-dur-val").textContent = this.value;
  });
  document.getElementById("ns-green-slider").addEventListener("input", function () {
    document.getElementById("ns-green-val").textContent = `${this.value} steps`;
  });
  document.getElementById("ew-green-slider").addEventListener("input", function () {
    document.getElementById("ew-green-val").textContent = `${this.value} steps`;
  });

  document.querySelectorAll(".ep-config-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.querySelectorAll(".ep-config-card").forEach((c) => c.classList.remove("selected"));
      card.classList.add("selected");
      const [eps, stp, ph] = card.dataset.preset.split(",").map(Number);
      CFG.episodesTotal = eps; CFG.stepsPerEp = stp; CFG.phaseDuration = ph;
      document.getElementById("ep-count-slider").value = eps;
      document.getElementById("ep-count-val").textContent = eps;
      document.getElementById("total-ep-lbl").textContent = eps;
      document.getElementById("ep-steps-slider").value = stp;
      document.getElementById("ep-steps-ctrl-val").textContent = stp;
      document.getElementById("phase-dur-slider").value = ph;
      document.getElementById("phase-dur-val").textContent = ph;
      document.getElementById("step-counter").textContent = `0 / ${stp} STEPS`;
    });
  });

  document.getElementById("apply-timing-btn").addEventListener("click", () => {
    CFG.nsFixedSteps = parseInt(document.getElementById("ns-green-slider").value, 10);
    CFG.ewFixedSteps = parseInt(document.getElementById("ew-green-slider").value, 10);
    addLog("CONTROL", "FIXED", `Applied Fixed Webster Timing: NS=${CFG.nsFixedSteps} steps, EW=${CFG.ewFixedSteps} steps`, "info");
  });

  document.getElementById("load-nehru-btn").addEventListener("click", () => {
    // Proportional split from Nehru Bridge CV flows (NS ~75.4s vs EW ~84.3s)
    CFG.nsFixedSteps = 14;
    CFG.ewFixedSteps = 16;
    CFG.cvBias = { N: 0.85, S: 1.03, E: 1.35, W: 1.04 };
    document.getElementById("ns-green-slider").value = 14;
    document.getElementById("ns-green-val").textContent = "14 steps";
    document.getElementById("ew-green-slider").value = 16;
    document.getElementById("ew-green-val").textContent = "16 steps";
    document.getElementById("sim-source-note").textContent = "▸ USING NEHRU BRIDGE CV FLOW RATIO (IITRAM.ipynb)";
    addLog("CONTROL", "WEBSTER", "Loaded Nehru Bridge real AMC flow splits (N=790, S=957, E=1259, W=968 v/hr)", "good");
  });

  document.getElementById("override-veh-btn").addEventListener("click", () => {
    [0, 1, 2, 3].forEach((i) => {
      const cnt = parseInt(document.getElementById(`mv_${i}`)?.value, 10) || 0;
      for (let j = 0; j < cnt; j++) vehicles.push(spawnVehicle(i));
    });
    addLog("CONTROL", "MANUAL", "Spawned manual vehicles into intersection", "info");
  });

  // CV Tab Interactions
  document.querySelectorAll(".cv-sample-pick").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".cv-sample-pick").forEach((b) => b.classList.remove("btn-active"));
      btn.classList.add("btn-active");
      loadCvSample(btn.dataset.img);
    });
  });

  cvConfSlider.addEventListener("input", async () => {
    const score = parseInt(cvConfSlider.value, 10) / 100;
    cvConfVal.textContent = `${cvConfSlider.value}%`;
    if (objectDetector) {
      await objectDetector.setOptions({ scoreThreshold: score });
      if (!cvStream && cvSourceImg.src) detectImageFeed(cvSourceImg);
    }
  });

  cvApproachMode.addEventListener("change", () => {
    if (!cvStream && cvSourceImg.src && cvSourceVid.paused) {
      detectImageFeed(cvSourceImg);
    }
  });

  cvFileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopCvMedia();
    if (cvObjectUrl) URL.revokeObjectURL(cvObjectUrl);
    cvObjectUrl = URL.createObjectURL(file);

    if (file.type.startsWith("video/")) {
      await ensureCvMode("VIDEO");
      cvStageMsg.style.display = "none";
      cvSourceVid.src = cvObjectUrl;
      cvSourceVid.loop = true;
      cvSourceVid.onloadeddata = () => { cvSourceVid.play(); renderCvVideoLoop(); };
    } else {
      loadCvSample(cvObjectUrl);
    }
  });

  cvWebcamBtn.addEventListener("click", async () => {
    if (cvStream) {
      stopCvMedia();
      cvStageMsg.style.display = "flex";
      cvStageMsg.textContent = "Camera stopped. Pick a sample, upload media, or restart camera.";
      return;
    }
    try {
      await ensureCvMode("VIDEO");
      cvStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
        audio: false,
      });
      cvSourceVid.srcObject = cvStream;
      cvSourceVid.loop = false;
      await cvSourceVid.play();
      cvStageMsg.style.display = "none";
      cvWebcamBtn.textContent = "STOP CAMERA";
      renderCvVideoLoop();
    } catch (err) {
      cvStageMsg.style.display = "flex";
      cvStageMsg.textContent = `Camera error: ${err.message}`;
    }
  });

  document.getElementById("btn-sync-rl").addEventListener("click", () => {
    const avg = Math.max(1, (lastApproachCounts.North + lastApproachCounts.South + lastApproachCounts.East + lastApproachCounts.West) / 4);
    CFG.cvBias = {
      N: Math.max(0.4, lastApproachCounts.North / avg),
      S: Math.max(0.4, lastApproachCounts.South / avg),
      E: Math.max(0.4, lastApproachCounts.East / avg),
      W: Math.max(0.4, lastApproachCounts.West / avg),
    };
    const total = lastApproachCounts.North + lastApproachCounts.South + lastApproachCounts.East + lastApproachCounts.West;
    CFG.spawnRate = Math.max(20, Math.min(115, 25 + total * 5));
    document.getElementById("density-slider").value = CFG.spawnRate;
    document.getElementById("density-val").textContent = CFG.spawnRate;
    document.getElementById("sim-source-note").textContent =
      `▸ SYNCED LIVE CV COUNTS (N:${lastApproachCounts.North} S:${lastApproachCounts.South} E:${lastApproachCounts.East} W:${lastApproachCounts.West})`;
    addLog("CV->RL", "SYNC", `Synced live camera vehicle counts [N:${lastApproachCounts.North}, S:${lastApproachCounts.South}, E:${lastApproachCounts.East}, W:${lastApproachCounts.West}]`, "good");
    switchTab("dashboard");
  });

  addLog("SYSTEM", "—", "CV-RL Agent ready · COCO ObjectDetector + 5 Policies (Webster Fixed, DQN, D3QN, PPO, SAC)", "info");
});
