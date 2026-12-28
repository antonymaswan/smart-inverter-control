# AI-Driven Cyber-Physical Anomaly Detection & Resilient Control for Grid-Tied Microgrid Inverters

`Python 3.10+` | `PyTorch 1D-CNN` | `dq-Frame & Droop Control` | `Test Accuracy: 94.5%`

A physics-informed digital twin and real-time deep learning supervisor for detecting cyber-attacks and component degradation in grid-tied DC–AC microgrid inverters, paired with an autonomous local-droop fallback controller.

![Closed-Loop Cyber-Attack Mitigation](results/waveform_comparison.png)
*Figure 1: Closed-loop response under a 280 ms secondary communication time-delay attack (top) and a sensor False Data Injection Attack (bottom) injected at \(t = 0.40\text{ s}\). The PyTorch 1D-CNN supervisor detects the anomaly within \(20\text{ ms}\) (\(t = 0.42\text{ s}\)) and switches to safe local primary droop.*

---

## 1. System Architecture

```mermaid
flowchart LR
    A[Solar PV + DC-Link Vdc] --> B[dq-Frame Inverter Plant\nRK4 ODE @ 10 kHz]
    B --> C[Primary P-f / Q-V Droop\n& Secondary Restoration]
    D[Cyber-Attack & Fault Injector\nDelay / FDIA / ESR Aging] --> C
    B --> E[1 kHz Telemetry Buffer\n100 ms Sliding Window]
    E --> F[PyTorch 1D-CNN Supervisor\n4-Class Classifier]
    F -->|Normal| C
    F -->|Attack Detected| G[Resilient Fallback Mode\nIsolate Network + Local Droop]
    G --> B
```

---

## 2. Motivation & Threat Model

Grid-interactive Distributed Energy Resources (DERs) depend on fast digital sensor feedback and networked secondary restoration loops to regulate voltage and frequency. That cyber-physical coupling exposes converters to stealthy tampering and hardware wear that conventional threshold relays miss:

| Scenario | Class | Physical / Cyber Mechanism | Observable Signature |
| :--- | :---: | :--- | :--- |
| **Normal Operating / Transient** | `0` | Solar irradiance steps (\(\Delta P_{pv}\)), mild voltage sags (\(\pm 5\%\)), frequency shifts (\(\pm 0.2\text{ Hz}\)) | Damped step response within \(50\text{–}100\text{ ms}\) |
| **Communication Time-Delay** | `1` | Packet buffering (\(140\text{–}300\text{ ms}\)) on secondary voltage restoration feedback | Phase-margin erosion causing sustained low-frequency \(Q\) & \(V_{dc}\) oscillations |
| **Sensor FDIA** | `2` | Bias + ramp spoofing (\(\Delta v_{gd}\)) injected into grid voltage telemetry | Unnatural \(q\)-axis current & reactive power (\(Q\)) divergence while physical grid stays nominal |
| **Capacitor Degradation** | `3` | Elevated DC-link Equivalent Series Resistance (\(R_{\text{ESR}}\)) and capacitance loss | Continuous \(120\text{ Hz} / 360\text{ Hz}\) voltage ripple (\(\Delta V_{dc} = i_{\text{ripple}} R_{\text{ESR}}\)) |

---

## 3. Mathematical Formulation

### A. Synchronous \(dq\)-Frame Inverter Dynamics
Using a Phase-Locked Loop (PLL) aligned with the utility grid voltage vector (\(v_{gq} = 0\), \(V_{LL} = 480\text{ V}_{\text{rms}}\), \(f_{\text{nom}} = 60\text{ Hz}\)), three-phase \(abc\) quantities transform into DC equivalents in the rotating \(dq\)-reference frame (\(\omega = 2\pi f\)):

\[\frac{di_d}{dt} = \frac{1}{L}\Big(v_{id} - v_{gd} - R i_d + \omega L i_q\Big)\]

\[\frac{di_q}{dt} = \frac{1}{L}\Big(v_{iq} - v_{gq} - R i_q - \omega L i_d\Big)\]

\[\frac{dV_{dc}}{dt} = \frac{P_{pv} + P_{\text{droop}} - P_{ac}}{C_{dc} V_{dc}}\]

where instantaneous active and reactive power delivered to the grid are given by:

\[P_{ac} = \frac{3}{2}\left(v_{gd} i_d + v_{gq} i_q\right), \qquad Q_{ac} = -\frac{3}{2} v_{gd} i_q\]

### B. Cascaded PI & Droop Control Laws
1. **Primary Droop (Autonomous Local Reflex):**
   \[\Delta P_{\text{droop}} = -k_{p,\omega}(\omega - \omega_{\text{nom}}), \qquad Q_{\text{droop}} = -k_{q,v}(v_{gd} - v_{gd,\text{nom}})\]
2. **Secondary Restoration (Networked Feedback Channel):**
   \[Q_{\text{sec}}(t) = K_{p,\text{sec}} e_v(t - \tau_d) + K_{i,\text{sec}} \int_0^t e_v(\sigma - \tau_d)\,d\sigma, \qquad e_v = v_{gd,\text{nom}} - v_{gd,\text{comm}}\]
3. **Decoupled Inner Current Controllers:**
   \[v_{id} = K_{p,i}(i_{d,\text{ref}} - i_d) + K_{i,i}\int (i_{d,\text{ref}} - i_d)\,dt + v_{gd} - \omega L i_q\]
   \[v_{iq} = K_{p,i}(i_{q,\text{ref}} - i_q) + K_{i,i}\int (i_{q,\text{ref}} - i_q)\,dt + v_{gq} + \omega L i_d\]

### C. Hybrid Physics + PyTorch 1D-CNN Supervisor
* **Input Window:** \(6\text{ channels} \times 100\text{ samples}\) (\(100\text{ ms}\) sliding horizon at \(1\text{ kHz}\)): \(\mathbf{X}_t = [V_{dc},\ i_d,\ i_q,\ P_{ac},\ Q_{ac},\ v_{gd,\text{meas}}]^\top\).
* **Architecture:** 3-block `Conv1d` \(\rightarrow\) `BatchNorm1d` \(\rightarrow\) `ReLU` \(\rightarrow\) `MaxPool1d` backbone with `AdaptiveAvgPool1d(1)` (\(\approx 15\text{k}\) parameters, \(<0.5\text{ ms}\) CPU inference).
* **Resilient Fallback Action:** When 3 consecutive sliding windows exceed \(p > 0.75\) alongside a physical deadband check (\(\vert{}Q\vert{} > 150\text{ VAR}\) or \(\vert{}\Delta V_{dc}\vert{} > 2.0\text{ V}\)), the supervisor isolates the compromised secondary channel (\(Q_{\text{sec}} = 0\)), switches to a bounded local voltage reference, and engages conservative IEEE 1547-style primary droop.

---

## 4. Experimental Results

### Cyber-Physical Anomaly Signatures
![Anomaly Signatures](results/attack_signatures.png)
*Figure 2: Time-domain signatures of DC-link voltage (\(V_{dc}\)) and reactive power (\(Q\)) across all four operating and fault/attack regimes.*

### PyTorch 1D-CNN Confusion Matrix
Evaluated on **384 unseen test windows** split strictly by simulation episode to prevent temporal leakage (**94.5% overall accuracy**, **100% recall** on Time-Delay Attacks, Sensor FDIAs, and Capacitor Aging):

![Confusion Matrix](results/confusion_matrix.png)
*Figure 3: Normalized confusion matrix across unseen simulation episodes.*

---

## 5. Repository Structure & Quickstart

```text
smart-inverter-control/
├── simulations/
│   └── inverter_plant.py         # Fixed-step RK4 dq-frame inverter & droop model
├── data/
│   └── generate_dataset.py       # 4-class labeled time-series dataset generator
├── models/
│   ├── cnn_detector.py           # PyTorch 1D-CNN training & confusion matrix evaluation
│   ├── resilient_controller.py   # Closed-loop real-time inference & fallback control
│   └── detector_bundle.pt        # Pre-trained weights & channel normalization stats
└── results/
    ├── waveform_comparison.png
    ├── attack_signatures.png
    ├── confusion_matrix.png
    ├── normal_transients.png
    └── baseline_check.png
```

### Run Locally
```bash
git clone https://github.com
cd smart-inverter-control
pip install -r requirements.txt

# 1. Generate synthetic dataset & anomaly signature waveforms
python data/generate_dataset.py

# 2. Train PyTorch 1D-CNN classifier & save confusion matrix
python models/cnn_detector.py

# 3. Run closed-loop cyber-attack mitigation benchmark
python models/resilient_controller.py
```
