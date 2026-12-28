import os
os.environ["TORCH_CPP_LOG_LEVEL"] = "ERROR"

import sys
from collections import deque
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from simulations.inverter_plant import GridTiedInverter
from models.cnn_detector import InverterCNN1D

CLASS_NAMES = [
    "Normal Operating",
    "Time-Delay Attack",
    "Sensor FDIA",
    "Capacitor Aging",
]

class AISupervisedInverter:
    """
    Wraps GridTiedInverter with a real-time PyTorch 1D-CNN anomaly supervisor
    and an autonomous local droop fallback mode.
    """

    def __init__(self, bundle_path="models/detector_bundle.pt", dt=1e-4):
        self.inv = GridTiedInverter(dt=dt)
        self.dt = dt

        # Load trained PyTorch 1D-CNN + training normalization statistics
        bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
        self.model = InverterCNN1D(in_channels=6, num_classes=4)
        self.model.load_state_dict(bundle["model_state_dict"])
        self.model.eval()
        self.mean = bundle["mean"]  # (1, 6, 1)
        self.std = bundle["std"]    # (1, 6, 1)

        self.reset()

    def reset(self):
        self.inv.reset()
        init_row = np.array(
            [self.inv.V_dc_ref, 15.0, 0.0, 1.5 * self.inv.v_gd_nom * 15.0, 0.0, self.inv.v_gd_nom],
            dtype=np.float32,
        )
        self.window = deque([init_row.copy() for _ in range(100)], maxlen=100)
        self.mitigation_active = False
        self.detected_class = 0
        self.detection_time = None
        self.consec_anomalies = 0

    def _infer_window(self):
        arr = np.array(self.window, dtype=np.float32).T[None, :, :]
        arr_norm = (arr - self.mean) / self.std
        with torch.no_grad():
            probs = torch.softmax(self.model(torch.tensor(arr_norm)), dim=1).numpy()[0]
        pred_cls = int(np.argmax(probs))
        return pred_cls, float(probs[pred_cls])

    def step(self, k, t, p_pv, v_gd_true, v_gd_measured, f_grid, delay_steps, enable_ai=True):
        # If AI mitigation is active, isolate compromised sensor & secondary network loop
        if enable_ai and self.mitigation_active:
            v_gd_ctrl = self.inv.v_gd_nom  # Switch to safe local nominal voltage reference
            delay_ctrl = 0                 # Bypass delayed secondary communication channel
            self.inv.kp_sec = 0.0          # Disable secondary integrator windup
            self.inv.ki_sec = 0.0
            self.inv.int_sec = 0.0
            self.inv.k_droop_q = 120.0     # Conservative local primary droop
        else:
            v_gd_ctrl = v_gd_measured
            delay_ctrl = delay_steps

        out = self.inv.step(
            t,
            p_pv=p_pv,
            v_gd=v_gd_ctrl,
            f_grid=f_grid,
            delay_steps=delay_ctrl,
        )

        # Log 1 kHz sensor telemetry (every 10 physics steps)
        if k % 10 == 0:
            p_obs = 1.5 * v_gd_true * out["i_d"]
            q_obs = -1.5 * v_gd_true * out["i_q"]
            row = np.array(
                [out["v_dc"], out["i_d"], out["i_q"], p_obs, q_obs, v_gd_measured],
                dtype=np.float32,
            )
            self.window.append(row)

            # Run PyTorch inference every 10 ms after initial 0.25s startup settling
            if enable_ai and not self.mitigation_active and k >= 2500 and k % 100 == 0:
                pred_cls, conf = self._infer_window()
                # Physical deadband guard (>150 VAR or >2.0 V) + 1D-CNN confidence > 0.75
                q_dev = abs(q_obs) > 150.0
                v_dev = abs(out["v_dc"] - self.inv.V_dc_ref) > 2.0
                if pred_cls != 0 and conf > 0.75 and (q_dev or v_dev):
                    self.consec_anomalies += 1
                    if self.consec_anomalies >= 3:
                        self.mitigation_active = True
                        self.detected_class = pred_cls
                        self.detection_time = t
                else:
                    self.consec_anomalies = 0

        return out, self.mitigation_active

def simulate_comparison(attack_type="delay"):
    T_end = 1.4
    dt = 1e-4
    steps = int(T_end / dt)
    t_attack = 0.40

    results = {}
    for mode, enable_ai in [("unmitigated", False), ("mitigated", True)]:
        sim = AISupervisedInverter(dt=dt)
        # Higher secondary loop gain reflects aggressive grid-support tuning susceptible to delay
        sim.inv.kp_sec = 2.5
        sim.inv.ki_sec = 55.0
        t_log, q_log, vdc_log = [], [], []

        for k in range(steps):
            t = k * dt
            p_pv = 14000.0
            # Mild natural grid voltage fluctuation after t=0.40s excites delayed feedback
            v_gd_true = sim.inv.v_gd_nom * (0.97 if (attack_type == "delay" and t >= t_attack) else 1.0)
            v_gd_meas = v_gd_true
            f_grid = 60.0
            delay = 0

            if t >= t_attack:
                if attack_type == "delay":
                    delay = 2800  # 280 ms communication time-delay attack
                elif attack_type == "fdia":
                    v_gd_meas = v_gd_true + 28.0 + 55.0 * (t - t_attack)

            out, _ = sim.step(k, t, p_pv, v_gd_true, v_gd_meas, f_grid, delay, enable_ai=enable_ai)
            if k % 10 == 0:
                t_log.append(t)
                q_log.append(-1.5 * v_gd_true * out["i_q"] / 1000.0)
                vdc_log.append(out["v_dc"])

        results[mode] = {
            "t": np.array(t_log),
            "q": np.array(q_log),
            "vdc": np.array(vdc_log),
            "det_time": sim.detection_time,
            "det_class": CLASS_NAMES[sim.detected_class],
        }
    return t_attack, results

def generate_hero_plot():
    t_att1, res_delay = simulate_comparison("delay")
    t_att2, res_fdia = simulate_comparison("fdia")

    det_t1 = res_delay["mitigated"]["det_time"]
    det_t2 = res_fdia["mitigated"]["det_time"]

    if det_t1 is not None:
        print(f"Time-Delay Attack (t={t_att1:.2f}s) -> AI Detected '{res_delay['mitigated']['det_class']}' at t={det_t1:.3f}s (Latency: {(det_t1 - t_att1)*1000:.0f} ms)")
    else:
        print("Time-Delay Attack: Not triggered")

    if det_t2 is not None:
        print(f"Sensor FDIA Attack (t={t_att2:.2f}s) -> AI Detected '{res_fdia['mitigated']['det_class']}' at t={det_t2:.3f}s (Latency: {(det_t2 - t_att2)*1000:.0f} ms)")
    else:
        print("Sensor FDIA Attack: Not triggered")

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.0), sharex=True)

    # Panel 1: Time-Delay Attack - Reactive Power Q
    l1, = axes[0, 0].plot(res_delay["unmitigated"]["t"], res_delay["unmitigated"]["q"], color="tab:red", linestyle="--", linewidth=1.6, label="Baseline PI (Unmitigated)")
    l2, = axes[0, 0].plot(res_delay["mitigated"]["t"], res_delay["mitigated"]["q"], color="tab:blue", linewidth=1.8, label="AI-Supervised Fallback (Ours)")
    l3 = axes[0, 0].axvline(t_att1, color="k", linestyle=":", linewidth=1.4, label="Attack Onset (0.40s)")
    l4 = None
    if det_t1 is not None:
        l4 = axes[0, 0].axvline(det_t1, color="tab:green", linestyle="-.", linewidth=1.5, label=f"AI Triggered ({det_t1:.2f}s)")
    axes[0, 0].set_ylabel("Reactive Power Q (kVAR)")
    axes[0, 0].set_title("280 ms Communication Time-Delay Attack: Q Stability")
    axes[0, 0].grid(True, alpha=0.3)

    # Panel 2: Time-Delay Attack - DC-Link Voltage
    axes[0, 1].plot(res_delay["unmitigated"]["t"], res_delay["unmitigated"]["vdc"], color="tab:red", linestyle="--", linewidth=1.6)
    axes[0, 1].plot(res_delay["mitigated"]["t"], res_delay["mitigated"]["vdc"], color="tab:blue", linewidth=1.8)
    axes[0, 1].axvline(t_att1, color="k", linestyle=":", linewidth=1.4)
    if det_t1 is not None:
        axes[0, 1].axvline(det_t1, color="tab:green", linestyle="-.", linewidth=1.5)
    axes[0, 1].set_ylabel("DC-Link Voltage V_dc (V)")
    axes[0, 1].set_title("280 ms Time-Delay Attack: DC Bus Regulation")
    axes[0, 1].grid(True, alpha=0.3)

    # Panel 3: Sensor FDIA - Reactive Power Q
    axes[1, 0].plot(res_fdia["unmitigated"]["t"], res_fdia["unmitigated"]["q"], color="tab:red", linestyle="--", linewidth=1.6)
    axes[1, 0].plot(res_fdia["mitigated"]["t"], res_fdia["mitigated"]["q"], color="tab:blue", linewidth=1.8)
    axes[1, 0].axvline(t_att2, color="k", linestyle=":", linewidth=1.4)
    if det_t2 is not None:
        axes[1, 0].axvline(det_t2, color="tab:green", linestyle="-.", linewidth=1.5)
    axes[1, 0].set_ylabel("Reactive Power Q (kVAR)")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 0].set_title("Sensor False Data Injection (FDIA): Q Divergence vs. Recovery")
    axes[1, 0].grid(True, alpha=0.3)

    # Panel 4: Sensor FDIA - DC-Link Voltage
    axes[1, 1].plot(res_fdia["unmitigated"]["t"], res_fdia["unmitigated"]["vdc"], color="tab:red", linestyle="--", linewidth=1.6)
    axes[1, 1].plot(res_fdia["mitigated"]["t"], res_fdia["mitigated"]["vdc"], color="tab:blue", linewidth=1.8)
    axes[1, 1].axvline(t_att2, color="k", linestyle=":", linewidth=1.4)
    if det_t2 is not None:
        axes[1, 1].axvline(det_t2, color="tab:green", linestyle="-.", linewidth=1.5)
    axes[1, 1].set_ylabel("DC-Link Voltage V_dc (V)")
    axes[1, 1].set_xlabel("Time (s)")
    axes[1, 1].set_title("Sensor FDIA: DC Bus Stability")
    axes[1, 1].grid(True, alpha=0.3)

    handles = [l1, l2, l3] + ([l4] if l4 is not None else [])
    fig.suptitle("Closed-Loop Cyber-Attack Mitigation (Baseline PI vs. PyTorch 1D-CNN Supervisor)", fontsize=13, y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, fontsize=9.5)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/waveform_comparison.png", dpi=150)
    plt.close(fig)
    print("Saved unobstructed GitHub hero visual to results/waveform_comparison.png")


if __name__ == "__main__":
    generate_hero_plot()
