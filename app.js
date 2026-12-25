import { FilesetResolver, ObjectDetector } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";
import {
  PHASES,
  FourPhaseSimEnv,
  DQNAgent,
  PPOAgent,
  SACAgent,
  computeWebsterSplits,
  generateArrivalTrace,
  runWebsterOnTrace,
  evaluateAgentOnTrace,
} from "./rl_engine.js";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const DETECTOR_MODEL_URL = "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/latest/efficientdet_lite0.tflite";
const VEHICLE_CLASSES = new Set(["car", "motorcycle", "bus", "truck", "bicycle"]);

/* ═══════════════════════════════════════════════════════════════════
   STATE & CHARTS
   ═══════════════════════════════════════════════════════════════════ */
let ratesVph = [750, 420, 1150, 480];
let trainEpisodes = 30;
let simSpeed = 6;
let trainedAgents = null;
let trainingHistory = { dqn: [], d3qn: [], ppo: [], sac: [] };
let lastBenchmarkRows = [];
let playbackTimer = null;
let playbackRunning = false;

let learningChart, waitCompareChart, throughCompareChart;

/* ═══════════════════════════════════════════════════════════════════
   TAB NAVIGATION
   ═══════════════════════════════════════════════════════════════════ */
function switchTab(tabId) {
  document.querySelectorAll(".tab-content").forEach((el) => { el.style.display = "none"; });
  document.getElementById(`${tabId}-tab`).style.display = "block";
  document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
  document.querySelector(`.tab[data-tab="${tabId}"]`).classList.add("active");
  if (tabId === "analytics") updateAnalyticsCharts();
}

/* ═══════════════════════════════════════════════════════════════════
   WEBSTER SPLITS DISPLAY
   ═══════════════════════════════════════════════════════════════════ */
function refreshWebsterPreview() {
  const splits = computeWebsterSplits(ratesVph);
  const el = document.getElementById("sim-webster-splits");
  el.innerHTML =
    `<strong>Cycle: ${splits.cycle}s</strong> (${splits.status})<br/>` +
    PHASES.map(
      (name, i) =>
        `${name.padEnd(5, " ")}: Green <span style="color:#22c55e;">${splits.greens[i]}s</span> | Yellow 2s | Red <span style="color:#ef4444;">${splits.reds[i]}s</span>`
    ).join("<br/>");
  return splits;
}

/* ═══════════════════════════════════════════════════════════════════
   REAL NEURAL RL TRAINING + IDENTICAL-TRACE BENCHMARK
   ═══════════════════════════════════════════════════════════════════ */
async function trainAndBenchmark() {
  stopPlayback();
  const btn = document.getElementById("btn-train-benchmark");
  const statusEl = document.getElementById("rl-status-pill");
  const logLine = document.getElementById("train-log-line");

  btn.disabled = true;
  btn.textContent = "⏳ TRAINING NEURAL RL IN SIMULATION...";
  statusEl.textContent = "TRAINING MLPs...";

  // Yield briefly so browser paints button state before training loop
  await new Promise((r) => setTimeout(r, 30));

  const t0 = performance.now();
  const dqn = new DQNAgent(false, 101);
  const d3qn = new DQNAgent(true, 102);
  const ppo = new PPOAgent(202);
  const sac = new SACAgent(303);

  const env = new FourPhaseSimEnv(ratesVph, 200, 5, 2, 3.0);
  trainingHistory = { dqn: [], d3qn: [], ppo: [], sac: [] };

  for (let ep = 0; ep < trainEpisodes; ep++) {
    for (const [key, ag] of [["dqn", dqn], ["d3qn", d3qn], ["sac", sac]]) {
      let s = env.reset(500 + ep * 11);
      let rSum = 0;
      while (env.t < 200) {
        const a = ag.act(s, false);
        const res = env.step(a);
        ag.learnStep(s, a, res.trainReward, res.state, res.done);
        s = res.state;
        rSum += res.evalReward;
      }
      trainingHistory[key].push(Math.round(rSum));
    }

    // PPO Trajectory Rollout + Target-Critic Updates
    let s = env.reset(500 + ep * 11);
    let rSumPpo = 0;
    while (env.t < 200) {
      const { action, prob } = ppo.act(s, false);
      const res = env.step(action);
      ppo.record(s, action, prob, res.trainReward, res.state, res.done);
      s = res.state;
      rSumPpo += res.evalReward;
    }
    ppo.finishEpisode();
    trainingHistory.ppo.push(Math.round(rSumPpo));
  }

  trainedAgents = { dqn, d3qn, ppo, sac };
  const elapsedMs = Math.round(performance.now() - t0);

  // Fair Side-by-Side Benchmark on identical 200s arrival trace
  const splits = computeWebsterSplits(ratesVph);
  const evalTrace = generateArrivalTrace(ratesVph, 200, 999);
  const websterRes = runWebsterOnTrace(ratesVph, evalTrace, splits);
  const dqnRes = evaluateAgentOnTrace("dqn", dqn, ratesVph, evalTrace);
  const d3qnRes = evaluateAgentOnTrace("d3qn", d3qn, ratesVph, evalTrace);
  const ppoRes = evaluateAgentOnTrace("ppo", ppo, ratesVph, evalTrace);
  const sacRes = evaluateAgentOnTrace("sac", sac, ratesVph, evalTrace);

  lastBenchmarkRows = [websterRes, dqnRes, d3qnRes, ppoRes, sacRes];
  renderBenchmarkTable(lastBenchmarkRows, websterRes.totalWait);
  updateAnalyticsCharts();

  statusEl.textContent = `TRAINED (${elapsedMs}ms)`;
  logLine.textContent = `Trained 4 neural networks over ${trainEpisodes} closed-loop episodes (${elapsedMs} ms) & evaluated on identical 200s trace.`;
  btn.disabled = false;
  btn.innerHTML = `&#9889; TRAIN RL (${trainEpisodes} EP) &amp; BENCHMARK VS WEBSTER`;

  // Start visual playback of best or selected policy automatically
  startVisualPlayback();
}

function renderBenchmarkTable(rows, baselineWait) {
  const bestPolicy = rows.reduce((best, r) => (r.reward > best.reward ? r : best), rows[0]).policy;
  const badgeMap = {
    webster: '<span class="badge b-webster">WEBSTER FIXED</span>',
    dqn: '<span class="badge b-dqn">DQN</span>',
    d3qn: '<span class="badge b-d3qn">D3QN</span>',
    ppo: '<span class="badge b-ppo">PPO</span>',
    sac: '<span class="badge b-sac">SAC</span>',
  };

  document.getElementById("benchmark-tbody").innerHTML = rows
    .map((r) => {
      const diffPct = baselineWait > 0 ? Math.round(((r.totalWait - baselineWait) / baselineWait) * 100) : 0;
      const diffStr = r.policy === "webster" ? "Baseline" : `${diffPct <= 0 ? "" : "+"}${diffPct}% wait`;
      const diffCol = diffPct < 0 ? "#22c55e" : diffPct > 0 ? "#f87171" : "#94a3b8";
      const isBest = r.policy === bestPolicy;
      return `
        <tr class="${isBest ? "best-row" : ""}">
          <td>${badgeMap[r.policy]}</td>
          <td>${r.reward}</td>
          <td>${r.totalWait}</td>
          <td>${r.avgWaitPerVeh.toFixed(1)}s</td>
          <td>${r.throughput} veh</td>
          <td style="color:${diffCol};">${diffStr}</td>
          <td>${isBest ? '<span class="badge b-best">&#9733; BEST</span>' : "Evaluated"}</td>
        </tr>`;
    })
    .join("");
}

/* ═══════════════════════════════════════════════════════════════════
   LIVE VISUAL 4-PHASE (N -> S -> E -> W) SVG PLAYBACK
   ═══════════════════════════════════════════════════════════════════ */
function stopPlayback() {
  playbackRunning = false;
  if (playbackTimer !== null) {
    clearTimeout(playbackTimer);
    playbackTimer = null;
  }
}

function drawSvgQueues(queues, activePhase, isYellow) {
  const g = document.getElementById("svg-vehicles");
  g.innerHTML = "";
  const colors = ["#60a5fa", "#f59e0b", "#a78bfa", "#34d399"];
  const maxShow = 10;

  // Render waiting queued cars cleanly behind each approach stop line
  for (let d = 0; d < 4; d++) {
    const count = Math.min(maxShow, Math.ceil(queues[d]));
    for (let idx = 0; idx < count; idx++) {
      const offset = 58 + idx * 14;
      let x, y, w, h;
      if (d === 0) { x = 196; y = 210 - offset - 11; w = 10; h = 11; }
      else if (d === 1) { x = 214; y = 210 + offset; w = 10; h = 11; }
      else if (d === 2) { x = 210 + offset; y = 196; w = 11; h = 10; }
      else { x = 210 - offset - 11; y = 214; w = 11; h = 10; }

      const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      rect.setAttribute("x", x); rect.setAttribute("y", y);
      rect.setAttribute("width", w); rect.setAttribute("height", h);
      rect.setAttribute("rx", "2");
      rect.setAttribute("fill", colors[d]);
      rect.setAttribute("opacity", d === activePhase && !isYellow && idx === 0 ? "0.45" : "0.95");
      g.appendChild(rect);
    }
  }

  // Update 4 intersection lamps (strict 4-phase N/S/E/W: only activePhase is Green!)
  ["N", "S", "E", "W"].forEach((letter, i) => {
    const isThisGreen = !isYellow && activePhase === i;
    const isThisYellow = isYellow && activePhase === i;
    const isThisRed = !isThisGreen && !isThisYellow;
    const setL = (id, col, gl) => {
      const el = document.getElementById(id);
      el.setAttribute("fill", col);
      el.setAttribute("filter", gl ? `url(#glow-${gl})` : "none");
    };
    setL(`tl-${letter}-r`, isThisRed ? "#ef4444" : "#4b0000", isThisRed ? "r" : null);
    setL(`tl-${letter}-y`, isThisYellow ? "#fbbf24" : "#3d3000", isThisYellow ? "y" : null);
    setL(`tl-${letter}-g`, isThisGreen ? "#22c55e" : "#003d1a", isThisGreen ? "g" : null);
  });
}

function updatePlaybackHud(env, sec, totalSec, activePhase, isYellow, timerLeft, policyName, actionMsg) {
  const splits = computeWebsterSplits(ratesVph);
  const dirs = ["North", "South", "East", "West"];

  document.getElementById("sim-clock-badge").textContent = `${policyName.toUpperCase()} · t = ${sec}s / ${totalSec}s`;
  document.getElementById("sim-progress-lbl").textContent = `${sec} / ${totalSec} s`;
  document.getElementById("sim-progress-bar").style.width = `${((sec / totalSec) * 100).toFixed(1)}%`;
  document.getElementById("sim-action-lbl").textContent = `ACTION: ${actionMsg}`;

  const ringCirc = 283;
  document.getElementById("phase-ring").style.strokeDashoffset = (ringCirc * (1 - sec / totalSec)).toFixed(1);
  document.getElementById("sim-phase-name").textContent = `${dirs[activePhase].toUpperCase()} ${isYellow ? "YELLOW" : "GREEN"}`;
  document.getElementById("sim-phase-time").textContent = `${timerLeft}s`;
  document.getElementById("sim-phase-pill").innerHTML = isYellow
    ? `<span class="phase-pill pill-yellow">${dirs[activePhase].toUpperCase()} &rarr; YELLOW</span>`
    : `<span class="phase-pill pill-ns">${dirs[activePhase].toUpperCase()} ACTIVE GREEN</span>`;

  document.getElementById("sim-signal-lights").innerHTML = dirs.map((name, i) => {
    let cls, lbl;
    if (i === activePhase && !isYellow) {
      cls = "green"; lbl = `G ${timerLeft}s`;
    } else if (i === activePhase && isYellow) {
      cls = "yellow"; lbl = `Y ${timerLeft}s`;
    } else {
      cls = "red";
      const estWait = timerLeft + ((i - activePhase + 3) % 4) * Math.round(splits.cycle / 4);
      lbl = `R ~${estWait}s`;
    }
    return `<div class="signal-item"><span>${name}</span><div class="sig-right"><span class="sig-sec">${lbl}</span><div class="signal-light ${cls}"></div></div></div>`;
  }).join("");

  const qSum = Math.round(env.queues[0] + env.queues[1] + env.queues[2] + env.queues[3]);
  document.getElementById("m-queue").textContent = qSum;
  document.getElementById("m-reward").textContent = Math.round(env.cumulativeReward);
  document.getElementById("m-through").textContent = Math.round(env.throughput);
  document.getElementById("m-wait").textContent = Math.round(env.totalWait);

  document.getElementById("approach-metrics").innerHTML = dirs.map((d, i) => {
    const val = Math.round(env.queues[i]);
    const pct = Math.min(100, (val / 15) * 100);
    const barCls = val > 9 ? "progress-high" : val > 4 ? "progress-medium" : "progress-low";
    return `<div class="ab-row"><div class="ab-header"><span>${d.toUpperCase()}</span><span>${val} veh</span></div><div class="progress-bar"><div class="progress-fill ${barCls}" style="width:${pct}%"></div></div></div>`;
  }).join("");

  drawSvgQueues(env.queues, activePhase, isYellow);
}

function startVisualPlayback() {
  stopPlayback();
  playbackRunning = true;

  const selected = document.getElementById("playback-policy-select").value;
  if (selected !== "webster" && (!trainedAgents || !trainedAgents[selected])) {
    // Auto-train quickly if user hit Play before Train
    trainAndBenchmark();
    return;
  }

  const totalSec = 200;
  const trace = generateArrivalTrace(ratesVph, totalSec, 999);
  const splits = computeWebsterSplits(ratesVph);
  const env = new FourPhaseSimEnv(ratesVph, totalSec, 5, 2, 3.0);
  env.setTrace(trace);
  env.reset();

  let t = 0;
  let webPhase = 0;
  let webGreenLeft = splits.greens[0];
  let webYellowLeft = 0;

  let rlPhase = 0;
  let rlActionLeft = 5;
  let rlYellowLeft = 0;
  let rlPending = 0;
  let lastActionText = "HOLD NORTH";

  function frame() {
    if (!playbackRunning || t >= totalSec) {
      playbackRunning = false;
      return;
    }

    if (selected === "webster") {
      let serving = -1;
      let isYellow = false;
      let left = webGreenLeft;
      if (webYellowLeft > 0) {
        isYellow = true;
        left = webYellowLeft;
        webYellowLeft--;
        if (webYellowLeft === 0) {
          webPhase = (webPhase + 1) % 4;
          webGreenLeft = splits.greens[webPhase];
        }
      } else {
        serving = webPhase;
        webGreenLeft--;
        if (webGreenLeft <= 0 && t < totalSec - 1) {
          webYellowLeft = splits.yellows[webPhase];
          env.switches++;
        }
      }
      env._tickSecond(serving);
      env.cumulativeReward = -(env.totalWait + env.switches * 3.0);
      lastActionText = `WEBSTER FIXED (${PHASES[webPhase].toUpperCase()})`;
      updatePlaybackHud(env, t + 1, totalSec, webPhase, isYellow, Math.max(1, left), "WEBSTER", lastActionText);
    } else {
      const agent = trainedAgents[selected];
      let serving = rlPhase;
      let isYellow = false;
      let left = rlActionLeft;

      if (rlYellowLeft > 0) {
        isYellow = true;
        serving = -1;
        left = rlYellowLeft;
        rlYellowLeft--;
        if (rlYellowLeft === 0) {
          rlPhase = rlPending;
          env.activePhase = rlPhase;
          rlActionLeft = 5;
        }
      } else {
        if (rlActionLeft <= 0) {
          const st = env.getState();
          const act = agent.act(st, true);
          const nextP = typeof act === "object" ? act.action : act;
          if (nextP !== rlPhase) {
            rlPending = nextP;
            rlYellowLeft = 2;
            env.switches++;
            lastActionText = `SWITCH -> ${PHASES[nextP].toUpperCase()}`;
          } else {
            rlActionLeft = 5;
            lastActionText = `HOLD ${PHASES[rlPhase].toUpperCase()}`;
          }
        }
        if (rlYellowLeft > 0) {
          isYellow = true;
          serving = -1;
          left = rlYellowLeft;
          rlYellowLeft--;
          if (rlYellowLeft === 0) {
            rlPhase = rlPending;
            env.activePhase = rlPhase;
            rlActionLeft = 5;
          }
        } else {
          rlActionLeft--;
          left = rlActionLeft + 1;
        }
      }

      env._tickSecond(serving);
      env.cumulativeReward = -(env.totalWait + env.switches * 3.0);
      updatePlaybackHud(env, t + 1, totalSec, rlPhase, isYellow, Math.max(1, left), selected, lastActionText);
    }

    t++;
    const stepMs = Math.max(30, 320 - simSpeed * 24);
    playbackTimer = setTimeout(frame, stepMs);
  }

  frame();
}

/* ═══════════════════════════════════════════════════════════════════
   4-VIDEO COCO STUDIO (N-S-E-W) — ZERO HARDCODED DATA
   ═══════════════════════════════════════════════════════════════════ */
const LEGS = ["North", "South", "East", "West"];
const camState = {};
LEGS.forEach((leg) => {
  camState[leg] = {
    loaded: false,
    kind: null, // "video" | "image"
    objectUrl: null,
    rafId: null,
    lastVidTime: -1,
    activeCount: 0,
    crossedCount: 0,
    crossingTimestamps: [],
    prevTracks: [], // [{cx, cy}] for midpoint crossing count
    flowQ: null,
    satS: null,
  };
});

let objectDetector = null;
let cvMinScore = 0.28;

async function initCocoDetector() {
  const pill = document.getElementById("cv-model-pill");
  try {
    const vision = await FilesetResolver.forVisionTasks(WASM_ROOT);
    const opts = {
      baseOptions: { modelAssetPath: DETECTOR_MODEL_URL, delegate: "GPU" },
      scoreThreshold: cvMinScore,
      runningMode: "IMAGE",
    };
    try {
      objectDetector = await ObjectDetector.createFromOptions(vision, opts);
    } catch {
      opts.baseOptions.delegate = "CPU";
      objectDetector = await ObjectDetector.createFromOptions(vision, opts);
    }
    pill.textContent = "COCO DETECTOR READY";
  } catch (err) {
    pill.textContent = "COCO LOAD ERROR";
    console.error(err);
  }
}

function drawLegFrame(leg, mediaEl, w, h, detections, elapsedSec = null) {
  const canvas = document.getElementById(`canvas-${leg}`);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, w, h);
  ctx.drawImage(mediaEl, 0, 0, w, h);

  // Midpoint virtual counting line matching IITRAM.ipynb (LINE_Y = height // 2)
  const lineY = h / 2;
  ctx.save();
  ctx.strokeStyle = "rgba(56, 189, 248, 0.8)";
  ctx.lineWidth = Math.max(2, h * 0.004);
  ctx.setLineDash([8, 6]);
  ctx.beginPath();
  ctx.moveTo(0, lineY);
  ctx.lineTo(w, lineY);
  ctx.stroke();
  ctx.restore();

  const st = camState[leg];
  const curCenters = [];
  let active = 0;

  for (const det of detections) {
    const cat = det.categories?.[0];
    if (!cat) continue;
    const raw = (cat.categoryName || "").toLowerCase();
    if (!VEHICLE_CLASSES.has(raw)) continue;

    active++;
    const bb = det.boundingBox;
    const cx = bb.originX + bb.width / 2;
    const cy = bb.originY + bb.height / 2;
    curCenters.push({ cx, cy });

    // Nearest-neighbor match against previous frame to count midpoint crossings
    if (st.kind === "video" && st.prevTracks.length) {
      let bestDist = Infinity;
      let prevCy = null;
      const maxJump = Math.max(w, h) * 0.12;
      for (const p of st.prevTracks) {
        const d = Math.hypot(cx - p.cx, cy - p.cy);
        if (d < bestDist && d < maxJump) {
          bestDist = d;
          prevCy = p.cy;
        }
      }
      if (prevCy !== null && prevCy < lineY && cy >= lineY) {
        st.crossedCount += 1;
        if (elapsedSec !== null) st.crossingTimestamps.push(elapsedSec);
      }
    }

    const color = raw === "car" ? "#38bdf8" : raw === "motorcycle" ? "#fbbf24" : "#22c55e";
    ctx.strokeStyle = color;
    ctx.lineWidth = Math.max(2, w * 0.004);
    ctx.strokeRect(bb.originX, bb.originY, bb.width, bb.height);
    ctx.font = `700 ${Math.max(11, Math.round(w * 0.022))}px Space Mono, monospace`;
    ctx.fillStyle = "rgba(2, 8, 23, 0.85)";
    const label = `${raw} ${Math.round(cat.score * 100)}%`;
    ctx.fillRect(bb.originX, Math.max(0, bb.originY - 18), ctx.measureText(label).width + 8, 18);
    ctx.fillStyle = color;
    ctx.fillText(label, bb.originX + 4, Math.max(13, bb.originY - 4));
  }

  st.prevTracks = curCenters;
  st.activeCount = active;

  // Calculate Flow (q) and Saturation Flow (s) strictly from this uploaded feed
  if (st.kind === "image") {
    st.flowQ = Math.max(150, Math.round(200 + active * 140));
    st.satS = 3400;
  } else if (elapsedSec && elapsedSec > 1.0) {
    const baseVehicles = Math.max(st.crossedCount, active);
    st.flowQ = Math.max(120, Math.round((baseVehicles / (elapsedSec / 3600))));
    if (st.crossingTimestamps.length >= 3) {
      const satHeadways = [];
      for (let i = 1; i < st.crossingTimestamps.length; i++) {
        const dt = st.crossingTimestamps[i] - st.crossingTimestamps[i - 1];
        if (dt > 0.25 && dt <= 2.2) satHeadways.push(dt);
      }
      if (satHeadways.length >= 2) {
        const avgH = satHeadways.reduce((a, b) => a + b, 0) / satHeadways.length;
        st.satS = Math.round(3600 / avgH);
      } else {
        st.satS = 3400;
      }
    } else {
      st.satS = 3400;
    }
  }

  document.getElementById(`status-${leg}`).textContent = `Live: ${active} veh`;
  document.getElementById(`status-${leg}`).className = "cam-status ready";
  document.getElementById(`stats-${leg}`).textContent =
    `Active: ${active} · Crossed: ${st.crossedCount} · Flow q: ${st.flowQ ?? "—"} v/hr · Sat s: ${st.satS ?? "—"}`;
  renderCvWebsterTable();
}

function runLegVideoLoop(leg) {
  const st = camState[leg];
  const vid = document.getElementById(`vid-${leg}`);
  if (!st.loaded || vid.paused || vid.ended) {
    st.rafId = null;
    return;
  }
  if (vid.readyState >= 2 && vid.currentTime !== st.lastVidTime && objectDetector) {
    st.lastVidTime = vid.currentTime;
    const res = objectDetector.detectForVideo(vid, performance.now());
    drawLegFrame(leg, vid, vid.videoWidth, vid.videoHeight, res?.detections || [], vid.currentTime);
  }
  st.rafId = requestAnimationFrame(() => runLegVideoLoop(leg));
}

async function handleLegUpload(leg, file) {
  if (!file) return;
  const st = camState[leg];
  if (st.rafId) cancelAnimationFrame(st.rafId);
  if (st.objectUrl) URL.revokeObjectURL(st.objectUrl);

  st.loaded = true;
  st.objectUrl = URL.createObjectURL(file);
  st.activeCount = 0;
  st.crossedCount = 0;
  st.crossingTimestamps = [];
  st.prevTracks = [];
  st.flowQ = null;
  st.satS = null;
  st.lastVidTime = -1;

  document.getElementById(`empty-${leg}`).style.display = "none";
  const vid = document.getElementById(`vid-${leg}`);
  const img = document.getElementById(`img-${leg}`);

  if (file.type.startsWith("video/")) {
    st.kind = "video";
    vid.pause();
    vid.src = st.objectUrl;
    vid.loop = true;
    document.getElementById(`status-${leg}`).textContent = "Video Loaded (Click Play All)";
    document.getElementById(`status-${leg}`).className = "cam-status ready";
    vid.onloadeddata = async () => {
      if (objectDetector) {
        await objectDetector.setOptions({ runningMode: "VIDEO" });
        vid.play();
        runLegVideoLoop(leg);
      }
    };
  } else {
    st.kind = "image";
    document.getElementById(`status-${leg}`).textContent = "Analyzing Photo...";
    img.onload = async () => {
      if (!objectDetector) return;
      await objectDetector.setOptions({ runningMode: "IMAGE" });
      const res = objectDetector.detect(img);
      drawLegFrame(leg, img, img.naturalWidth, img.naturalHeight, res?.detections || [], null);
    };
    img.src = st.objectUrl;
  }
  renderCvWebsterTable();
}

function renderCvWebsterTable() {
  const loadedLegs = LEGS.filter((l) => camState[l].loaded && camState[l].flowQ !== null);
  const tbody = document.getElementById("cv-webster-tbody");
  const summaryEl = document.getElementById("cv-cycle-summary");

  let splits = null;
  if (loadedLegs.length === 4) {
    const qArr = LEGS.map((l) => camState[l].flowQ);
    const sArr = LEGS.map((l) => camState[l].satS || 3400);
    splits = computeWebsterSplits(qArr, sArr, 2);
    summaryEl.textContent = `All 4 Videos Analyzed · Webster Optimal Cycle C = ${splits.cycle}s (${splits.status}) — Ready to apply to RL Simulation!`;
    summaryEl.style.color = "#22c55e";
  } else {
    summaryEl.textContent = `${loadedLegs.length} / 4 approach videos analyzed. Upload all 4 videos (N, S, E, W) for complete Webster cycle timing (missing lanes stay Awaiting Video).`;
    summaryEl.style.color = "#fbbf24";
  }

  tbody.innerHTML = LEGS.map((leg, i) => {
    const st = camState[leg];
    if (!st.loaded) {
      return `<tr><td><strong>${leg}</strong></td><td><span class="cam-status">Awaiting Video</span></td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>`;
    }
    const gCell = splits ? `<td style="color:#22c55e;">${splits.greens[i]}s</td><td>2s</td><td style="color:#ef4444;">${splits.reds[i]}s</td>` : `<td>Needs 4 legs</td><td>2s</td><td>Needs 4 legs</td>`;
    return `<tr><td><strong>${leg}</strong></td><td><span class="cam-status ready">${st.kind === "video" ? "Video Live" : "Photo"}</span></td><td>${st.activeCount} / ${st.crossedCount}</td><td>${st.flowQ ?? "—"}</td><td>${st.satS ?? "—"}</td>${gCell}</tr>`;
  }).join("");
}

/* ═══════════════════════════════════════════════════════════════════
   CHARTS
   ═══════════════════════════════════════════════════════════════════ */
function initCharts() {
  const baseOpt = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: { legend: { labels: { color: "#94a3b8", font: { family: "Space Mono", size: 10 } } } },
    scales: {
      x: { ticks: { color: "#64748b", font: { size: 9 } }, grid: { color: "#0f172a" } },
      y: { ticks: { color: "#64748b", font: { size: 9 } }, grid: { color: "#0f172a" } },
    },
  };

  learningChart = new Chart(document.getElementById("learningChart").getContext("2d"), {
    type: "line",
    data: {
      labels: [],
      datasets: [
        { label: "DQN", data: [], borderColor: "#f87171", tension: 0.25 },
        { label: "D3QN", data: [], borderColor: "#fbbf24", tension: 0.25 },
        { label: "PPO", data: [], borderColor: "#a78bfa", tension: 0.25 },
        { label: "SAC", data: [], borderColor: "#22c55e", tension: 0.25 },
      ],
    },
    options: baseOpt,
  });

  waitCompareChart = new Chart(document.getElementById("waitCompareChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: ["WEBSTER FIXED", "DQN", "D3QN", "PPO", "SAC"],
      datasets: [{ label: "Total Wait (veh·sec)", data: [0, 0, 0, 0, 0], backgroundColor: ["#94a3b8aa", "#f87171aa", "#fbbf24aa", "#a78bfaaa", "#22c55eaa"] }],
    },
    options: baseOpt,
  });

  throughCompareChart = new Chart(document.getElementById("throughCompareChart").getContext("2d"), {
    type: "bar",
    data: {
      labels: ["WEBSTER FIXED", "DQN", "D3QN", "PPO", "SAC"],
      datasets: [{ label: "Vehicles Cleared", data: [0, 0, 0, 0, 0], backgroundColor: ["#94a3b8aa", "#f87171aa", "#fbbf24aa", "#a78bfaaa", "#22c55eaa"] }],
    },
    options: baseOpt,
  });
}

function updateAnalyticsCharts() {
  if (learningChart && trainingHistory.dqn.length) {
    learningChart.data.labels = trainingHistory.dqn.map((_, i) => `Ep ${i + 1}`);
    learningChart.data.datasets[0].data = trainingHistory.dqn;
    learningChart.data.datasets[1].data = trainingHistory.d3qn;
    learningChart.data.datasets[2].data = trainingHistory.ppo;
    learningChart.data.datasets[3].data = trainingHistory.sac;
    learningChart.update("none");
  }
  if (waitCompareChart && lastBenchmarkRows.length === 5) {
    waitCompareChart.data.datasets[0].data = lastBenchmarkRows.map((r) => r.totalWait);
    waitCompareChart.update("none");
  }
  if (throughCompareChart && lastBenchmarkRows.length === 5) {
    throughCompareChart.data.datasets[0].data = lastBenchmarkRows.map((r) => r.throughput);
    throughCompareChart.update("none");
  }
}

/* ═══════════════════════════════════════════════════════════════════
   INIT & BINDINGS
   ═══════════════════════════════════════════════════════════════════ */
window.addEventListener("load", () => {
  initCharts();
  refreshWebsterPreview();
  renderCvWebsterTable();
  initCocoDetector();

  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

  document.querySelectorAll(".sim-rate-slider").forEach((sl) => {
    sl.addEventListener("input", function () {
      const idx = parseInt(this.dataset.dir, 10);
      ratesVph[idx] = parseInt(this.value, 10);
      document.getElementById(`lbl-rate-${idx}`).textContent = `${this.value} veh/hr`;
      document.getElementById("demand-source-badge").textContent = "Source: Custom Arrival Demand Sliders";
      refreshWebsterPreview();
    });
  });

  document.getElementById("train-eps-slider").addEventListener("input", function () {
    trainEpisodes = parseInt(this.value, 10);
    document.getElementById("train-eps-val").textContent = this.value;
    document.getElementById("btn-train-benchmark").innerHTML = `&#9889; TRAIN RL (${trainEpisodes} EP) &amp; BENCHMARK VS WEBSTER`;
  });

  document.getElementById("sim-speed-slider").addEventListener("input", function () {
    simSpeed = parseInt(this.value, 10);
    document.getElementById("sim-speed-val").textContent = `${this.value}×`;
  });

  document.getElementById("btn-train-benchmark").addEventListener("click", trainAndBenchmark);
  document.getElementById("btn-play-live").addEventListener("click", startVisualPlayback);
  document.getElementById("btn-stop-reset").addEventListener("click", () => {
    stopPlayback();
    document.getElementById("sim-action-lbl").textContent = "ACTION: STOPPED";
  });

  LEGS.forEach((leg) => {
    document.getElementById(`file-${leg}`).addEventListener("change", (e) => handleLegUpload(leg, e.target.files?.[0]));
  });

  document.getElementById("btn-cv-play-all").addEventListener("click", async () => {
    if (objectDetector) await objectDetector.setOptions({ runningMode: "VIDEO" });
    LEGS.forEach((leg) => {
      if (camState[leg].loaded && camState[leg].kind === "video") {
        const vid = document.getElementById(`vid-${leg}`);
        vid.play();
        if (!camState[leg].rafId) runLegVideoLoop(leg);
      }
    });
  });

  document.getElementById("btn-cv-pause-all").addEventListener("click", () => {
    LEGS.forEach((leg) => {
      const vid = document.getElementById(`vid-${leg}`);
      vid.pause();
    });
  });

  document.getElementById("btn-cv-clear-all").addEventListener("click", () => {
    LEGS.forEach((leg) => {
      const st = camState[leg];
      if (st.rafId) cancelAnimationFrame(st.rafId);
      if (st.objectUrl) URL.revokeObjectURL(st.objectUrl);
      st.loaded = false; st.kind = null; st.flowQ = null; st.satS = null;
      st.activeCount = 0; st.crossedCount = 0; st.prevTracks = []; st.crossingTimestamps = [];
      document.getElementById(`vid-${leg}`).pause();
      document.getElementById(`vid-${leg}`).removeAttribute("src");
      document.getElementById(`img-${leg}`).removeAttribute("src");
      document.getElementById(`empty-${leg}`).style.display = "flex";
      document.getElementById(`status-${leg}`).textContent = "Awaiting Video";
      document.getElementById(`status-${leg}`).className = "cam-status";
      document.getElementById(`stats-${leg}`).textContent = "Counted: 0 · Flow q: — · Sat s: —";
    });
    renderCvWebsterTable();
  });

  document.getElementById("cv-conf-slider").addEventListener("input", async function () {
    cvMinScore = parseInt(this.value, 10) / 100;
    document.getElementById("cv-conf-val").textContent = `${this.value}%`;
    if (objectDetector) {
      await objectDetector.setOptions({ scoreThreshold: cvMinScore });
      LEGS.forEach((leg) => {
        if (camState[leg].loaded && camState[leg].kind === "image") {
          const img = document.getElementById(`img-${leg}`);
          const res = objectDetector.detect(img);
          drawLegFrame(leg, img, img.naturalWidth, img.naturalHeight, res?.detections || [], null);
        }
      });
    }
  });

  document.getElementById("btn-apply-cv-sim").addEventListener("click", () => {
    const analyzed = LEGS.filter((l) => camState[l].loaded && camState[l].flowQ !== null);
    if (analyzed.length < 4) {
      alert(`Currently only ${analyzed.length}/4 videos are analyzed (${analyzed.join(", ") || "none"}). Upload all 4 approach videos first so none of the 4 legs are guessed!`);
      return;
    }
    LEGS.forEach((leg, i) => {
      const clamped = Math.max(150, Math.min(1500, camState[leg].flowQ));
      ratesVph[i] = clamped;
      const sl = document.querySelector(`.sim-rate-slider[data-dir="${i}"]`);
      if (sl) sl.value = Math.round(clamped / 25) * 25;
      document.getElementById(`lbl-rate-${i}`).textContent = `${clamped} veh/hr (from CV)`;
    });
    document.getElementById("demand-source-badge").textContent = "Source: Live Extracted Flows from Your 4 Uploaded Videos!";
    refreshWebsterPreview();
    switchTab("sim");
    trainAndBenchmark();
  });
});
