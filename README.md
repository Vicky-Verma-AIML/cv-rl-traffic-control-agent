# CV-RL Based Intelligent Traffic Control Agent (4-Phase N→S→E→W)

[![Live Interactive App](https://img.shields.io/badge/Live%20App-GitHub%20Pages-22c55e?style=for-the-badge)](https://vicky-verma-aiml.github.io/cv-rl-traffic-control-agent/)
![UDGAM 2026 Runner-Up](https://img.shields.io/badge/UDGAM%202026-IITRAM%20Runner--Up-0284c7?style=for-the-badge)
![MIT IPS 2026 Award](https://img.shields.io/badge/MIT%20IPS%202026-Best%20Deeptech%20Startup-f59e0b?style=for-the-badge)

An end-to-end **Computer Vision + Reinforcement Learning** traffic signal control project built at Gujarat University (M.Sc. AI/ML Sem-4, guided by Dr. Suchit Purohit). Uses **2×2 multi-approach video flow extraction** (**YOLO / COCO vehicle detection + line-crossing tracking + Webster solver**) paired with **closed-loop 4-phase (`North → South → East → West`) neural RL training & fair baseline comparison**.

---

## Architecture: Why Phase 1 & Phase 2 Work Together

1. **Open 4-Video CV Studio (`N-S-E-W`):**
   - Real CCTV intersection recordings are passive open-loop feeds, and camera angles vary by junction.
   - Upload **any 4 approach videos or photos** (`North`, `South`, `East`, `West`) into the 2×2 browser studio (MediaPipe COCO `ObjectDetector` tracks `car`, `motorcycle`, `bus`, `truck` across the midpoint line). Un-uploaded lanes remain `Awaiting Video` — nothing is guessed or hardcoded.
   - Computes real per-leg flows (`q_i`), saturation headways (`s_i`), and **Webster Fixed-Time Green/Yellow/Red splits**.
2. **Closed-Loop 4-Phase Neural RL Simulator (`rl_engine.js`):**
   - Trains genuine 2-layer neural networks in the browser (`DQN` with Experience Replay, Dueling Double `D3QN`, `PPO` Clipped Actor-Critic, and `SAC` Soft Actor-Critic) inside the closed-loop 4-phase simulator—either on configurable approach arrival sliders or directly seeded with the `[qN, qS, qE, qW]` flows extracted from your 4 uploaded videos.
   - Evaluates **Webster Fixed-Time** and all **4 trained RL agents** on the **exact same arrival trace** (zero artificial score multipliers), displaying real wait-time reduction, throughput, and live 4-way signal countdowns.

---

## Repository Structure

```text
cv-rl-traffic-control-agent/
├── index.html                  # 4-Phase RL Simulation + Open 4-Video CV Studio UI
├── app.js                      # 2x2 COCO video tracker + live UI bindings
├── rl_engine.js                # Closed-loop 4-phase environment + real JS Neural RL (DQN, D3QN, PPO, SAC)
├── styles.css                  # Responsive dark telemetry styling
├── src/
│   ├── webster_cv.py           # YOLOv8 + BYTETracker 4-video CLI + Webster timing solver
│   ├── rl_env.py               # Custom Gymnasium 4-phase environment (FourPhaseTrafficEnv)
│   └── train_rl.py             # PyTorch / Stable-Baselines3 DQN & PPO training vs Webster
├── IITRAM_Webster_CV.ipynb     # Original Phase 1 notebook with 4-leg field results
├── docs/                       # Original PPTX, UDGAM 2026 PDF certificate, MIT-IPS award photos
└── requirements.txt            # Python dependencies
```

## Running the Local Python Pipeline

```bash
pip install -r requirements.txt
python src/webster_cv.py --north north.mp4 --south south.mp4 --east east.mp4 --west west.mp4
python src/train_rl.py --timesteps 15000
```
