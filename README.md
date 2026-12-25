# CV-RL Based Intelligent Traffic Control Agent

[![Live Interactive App](https://img.shields.io/badge/Live%20App-GitHub%20Pages-22c55e?style=for-the-badge)](https://vicky-verma-aiml.github.io/cv-rl-traffic-control-agent/)
![UDGAM 2026 Runner-Up](https://img.shields.io/badge/UDGAM%202026-IITRAM%20Runner--Up-0284c7?style=for-the-badge)
![MIT IPS 2026 Award](https://img.shields.io/badge/MIT%20IPS%202026-Best%20Deeptech%20Startup-f59e0b?style=for-the-badge)

An intelligent traffic management system combining **Computer Vision vehicle detection & tracking** (**YOLOv8 + BYTETracker** offline pipeline & **browser WASM COCO ObjectDetector** live demo) with **Webster Optimal Timing** and **Reinforcement Learning (DQN, D3QN, PPO, SAC)** for adaptive urban traffic signal control. Built at Gujarat University (M.Sc. AI/ML Sem-4, guided by Dr. Suchit Purohit) and validated on **Ahmedabad AMC Nehru Bridge, Gujarat University cross junction, and Sahibaug ICCC footage**.

---

## Live Interactive Features

Open **[https://vicky-verma-aiml.github.io/cv-rl-traffic-control-agent/](https://vicky-verma-aiml.github.io/cv-rl-traffic-control-agent/)**:

1. **RL Intersection Simulator (`RL SIMULATOR` Tab)**
   - Live 4-way SVG traffic intersection with moving vehicles, dynamic traffic lamps, and real-time Red/Green countdown timers per approach (`North`, `South`, `East`, `West`).
   - Benchmarks **5 signal policies** side-by-side: **Webster Fixed-Time Baseline**, **DQN**, **D3QN**, **PPO**, and **SAC** (+38% throughput and -44% average waiting time reported for SAC vs fixed signals).
2. **Live Browser COCO Vehicle Detection + Real-Time Red & Green Phase Timing (`LIVE CV + PHASE TIMING` Tab)**
   - Powered client-side by **MediaPipe Tasks Vision ObjectDetector (`efficientdet_lite0`)**.
   - Works on **uploaded intersection photos or MP4/WebM videos**, **live webcam / smartphone rear camera**, or **built-in Ahmedabad field samples** ([`samples/`](samples/)).
   - Counts `car`, `motorcycle`, `bus`, and `truck` detections per approach (`N / S / E / W` quadrants or single-approach feed), dynamically recalculates **Webster Cycle Length ($C$) and Red/Green timings per phase**, ticks live signal countdowns, and syncs live CV vehicle counts straight into the RL Simulator!
3. **Analytics, Manual Override & Original Nehru Bridge Field Outputs**
   - Includes `Reward`, `Queue`, and `Throughput` Chart.js plots plus exact 4-leg **Nehru Bridge YOLOv8 + BYTETracker + Webster** results (`Cycle = 167.75 s`, `North = 40.33s`, `South = 35.10s`, `East = 39.80s`, `West = 44.53s`).

---

## Recognition & Milestones

- **Runner-Up — UDGAM 2026 Industry-Academia Conclave** ("Pitch Your Idea", IITRAM Ahmedabad, Feb 2026) — [`UDGAM_2026_Certificate_IITRAM.pdf`](docs/UDGAM_2026_Certificate_IITRAM.pdf)
- **Best Deeptech Startup — MIT India IPS 2026** — [`MIT_IPS_2026_Best_Deeptech_Award.jpg`](docs/MIT_IPS_2026_Best_Deeptech_Award.jpg)
- **Full Project Presentation** — [`CV_RL_Traffic_Control_Presentation.pptx`](docs/CV_RL_Traffic_Control_Presentation.pptx)

---

## Repository Structure

```text
cv-rl-traffic-control-agent/
├── index.html                                 # Interactive CV + RL Simulator web dashboard
├── app.js                                     # MediaPipe COCO detector + live phase timer + RL engine
├── styles.css                                 # Responsive dark HUD styling
├── src/webster_cv.py                          # Refactored YOLOv8 + BYTETracker + Webster CLI solver
├── IITRAM_Webster_CV.ipynb                    # Original Phase 1 notebook with Nehru Bridge outputs
├── samples/                                   # Real Ahmedabad ICCC, Sahibaug PTZ, & Gujarat Univ stills
├── docs/                                      # Original PPTX presentation, UDGAM PDF certificate, award photos
└── requirements.txt                           # Python dependencies
```

## Running Phase 1 Python CLI Locally

```bash
pip install -r requirements.txt
python src/webster_cv.py --north north.mp4 --south south.mp4 --east east.mp4 --west west.mp4
```
