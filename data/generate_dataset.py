import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Allow importing GridTiedInverter from simulations/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from simulations.inverter_plant import GridTiedInverter

CLASS_NAMES = [
    "0: Normal Operating / Transient",
    "1: Time-Delay Attack",
    "2: Sensor FDIA",
    "3: Capacitor Aging",
]

def run_episode(label, rng, record_full=False):
    """
    Simulates one 1.2s microgrid episode for the given class label (0..3).
    Downsamples 10 kHz physics (dt=1e-4) to 1 kHz sensor telemetry (1200 steps).
    """
    inv = GridTiedInverter(dt=1e-4)
    T_end = 1.2
    steps = int(T_end / inv.dt)
    downsample = 10  # 10 kHz -> 1 kHz telemetry

    # Randomize baseline operating point & event onset time
    p_base = rng.uniform(10000.0, 18000.0)
    t_event = rng.uniform(0.35, 0.55)

    # Class 0: Normal transient parameters
    p_step = rng.uniform(-5000.0, 6000.0)
    v_dip_factor = rng.uniform(0.93, 1.05)
    f_shift = rng.uniform(-0.20, 0.20)

    # Class 1: Time-delay attack (140 ms to 300 ms -> 1400 to 3000 steps)
    delay_steps = int(rng.uniform(1400, 3000))

    # Class 2: False Data Injection Attack (bias + ramp on v_gd feedback)
    fdia_bias = rng.choice([-1.0, 1.0]) * rng.uniform(18.0, 42.0)
    fdia_ramp = rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 65.0)

    # Class 3: Capacitor degradation (elevated ESR + capacitance drop)
    esr_aged = rng.uniform(0.45, 0.85)  # Ohms (healthy ~ 0.02 Ohm)
    inv.C_dc = inv.C_dc * rng.uniform(0.55, 0.75)

    telemetry = []
    t_log = []

    for k in range(steps):
        t = k * inv.dt
        p_pv = p_base
        v_gd_true = inv.v_gd_nom
        f_grid = inv.f_nom
        delay = 0
        v_gd_sensor_offset = 0.0
        esr_ripple = 0.0

        if t >= t_event:
            dt_ev = t - t_event
            if label == 0:
                # Normal step in solar PV, mild grid voltage sag/swell, or frequency shift
                p_pv = p_base + p_step
                v_gd_true = inv.v_gd_nom * v_dip_factor
                f_grid = inv.f_nom + f_shift
            elif label == 1:
                # Cyber-attack: Communication packet delay on secondary loop
                delay = delay_steps
            elif label == 2:
                # Cyber-attack: False Data Injection spoofing grid voltage sensor
                v_gd_sensor_offset = fdia_bias + fdia_ramp * dt_ev
            elif label == 3:
                # Physical fault: Aged capacitor ESR causes 120 Hz + 360 Hz ripple
                i_ripple = (p_pv / 800.0) * (
                    0.35 * np.sin(2 * np.pi * 120.0 * t)
                    + 0.15 * np.sin(2 * np.pi * 360.0 * t)
                )
                esr_ripple = i_ripple * esr_aged

        v_gd_measured = v_gd_true + v_gd_sensor_offset
        out = inv.step(t, p_pv=p_pv, v_gd=v_gd_measured, f_grid=f_grid, delay_steps=delay)

        # Add physical ESR voltage ripple and realistic small sensor noise
        v_dc_obs = out["v_dc"] + esr_ripple + rng.normal(0.0, 0.15)
        i_d_obs = out["i_d"] + rng.normal(0.0, 0.08)
        i_q_obs = out["i_q"] + rng.normal(0.0, 0.08)
        p_obs = 1.5 * v_gd_true * out["i_d"] + rng.normal(0.0, 25.0)
        q_obs = -1.5 * v_gd_true * out["i_q"] + rng.normal(0.0, 25.0)
        v_gd_obs = v_gd_measured + rng.normal(0.0, 0.2)

        if k % downsample == 0:
            t_log.append(t)
            telemetry.append([v_dc_obs, i_d_obs, i_q_obs, p_obs, q_obs, v_gd_obs])

    telemetry = np.array(telemetry, dtype=np.float32)  # Shape: (1200, 6)
    t_log = np.array(t_log, dtype=np.float32)

    if record_full:
        return t_log, telemetry

    # Extract 4 sliding windows (each 100 ms = 100 samples) per episode
    start_idx = int(t_event * 1000) + 20
    windows = []
    if label == 0:
        # 2 pre-event steady-state windows + 2 post-transient windows = 4 windows/episode
        for idx in [120, 220, start_idx, start_idx + 120]:
            if idx + 100 <= len(telemetry):
                windows.append(telemetry[idx : idx + 100].T)
    else:
        for offset in [0, 80, 160, 240]:
            if start_idx + offset + 100 <= len(telemetry):
                windows.append(telemetry[start_idx + offset : start_idx + offset + 100].T)

    return windows

def generate_dataset(episodes_per_class=120, seed=42):
    rng = np.random.default_rng(seed)
    X_list, y_list = [], []

    for label in range(4):
        print(f"Simulating {episodes_per_class} episodes for {CLASS_NAMES[label]}...")
        for _ in range(episodes_per_class):
            wins = run_episode(label, rng, record_full=False)
            for w in wins:
                X_list.append(w)
                y_list.append(label)

    X = np.array(X_list, dtype=np.float32)  # (N, 6, 100)
    y = np.array(y_list, dtype=np.int64)    # (N,)

    os.makedirs("data", exist_ok=True)
    np.savez_compressed("data/inverter_dataset.npz", X=X, y=y)
    print(f"Saved dataset to data/inverter_dataset.npz | X shape: {X.shape}, y shape: {y.shape}")

def plot_attack_signatures():
    rng = np.random.default_rng(7)
    os.makedirs("results", exist_ok=True)
    fig, axes = plt.subplots(4, 2, figsize=(12, 9), sharex=True)

    colors = ["tab:green", "tab:red", "tab:purple", "tab:orange"]
    for label in range(4):
        t, data = run_episode(label, rng, record_full=True)
        axes[label, 0].plot(t, data[:, 0], color=colors[label], linewidth=1.3)
        axes[label, 0].axhline(800.0, color="k", linestyle="--", alpha=0.4)
        axes[label, 0].set_ylabel("V_dc (V)")
        axes[label, 0].set_title(f"{CLASS_NAMES[label]} — DC-Link Voltage")
        axes[label, 0].grid(True, alpha=0.3)

        axes[label, 1].plot(t, data[:, 4] / 1000.0, color=colors[label], linewidth=1.3)
        axes[label, 1].set_ylabel("Q (kVAR)")
        axes[label, 1].set_title(f"{CLASS_NAMES[label]} — Reactive Power")
        axes[label, 1].grid(True, alpha=0.3)

    axes[3, 0].set_xlabel("Time (s)")
    axes[3, 1].set_xlabel("Time (s)")
    plt.suptitle("Cyber-Physical Anomaly Signatures vs. Normal Microgrid Transients", fontsize=13)
    plt.tight_layout()
    plt.savefig("results/attack_signatures.png", dpi=150)
    plt.close(fig)
    print("Saved GitHub visual to results/attack_signatures.png")

if __name__ == "__main__":
    plot_attack_signatures()
    generate_dataset(episodes_per_class=120, seed=42)
