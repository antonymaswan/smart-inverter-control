import numpy as np
import matplotlib.pyplot as plt
from collections import deque


class GridTiedInverter:
    """
    3-phase dq-frame grid-tied inverter with cascaded PI loops,
    primary P-f / Q-V droop control, and secondary voltage restoration.
    """

    def __init__(self, dt=1e-4):
        self.dt = dt

        # Nominal Grid & Filter Parameters (60 Hz, 480 V LL)
        self.f_nom = 60.0
        self.omega_nom = 2.0 * np.pi * self.f_nom
        self.V_grid_ll = 480.0
        self.v_gd_nom = self.V_grid_ll * np.sqrt(2.0 / 3.0)  # ~391.9 V

        self.L = 5e-3
        self.R = 0.1
        self.C_dc = 2200e-6
        self.V_dc_ref = 800.0

        # Inner Current Loop PI Gains
        self.kp_i = 15.0
        self.ki_i = 300.0

        # Outer DC-Link Voltage Loop PI Gains
        self.kp_v = 0.5
        self.ki_v = 15.0

        # Primary Droop Gains (IEEE 1547 style)
        self.k_droop_p = 1500.0  # W per (rad/s) frequency deviation
        self.k_droop_q = 250.0   # VAR per Volt grid voltage deviation

        # Secondary Restoration PI Gains (slower communication-based loop)
        self.kp_sec = 0.8
        self.ki_sec = 12.0

        self.reset()

    def reset(self):
        self.state = np.array([15.0, 0.0, self.V_dc_ref], dtype=float)
        self.int_v = 15.0
        self.int_id = 0.0
        self.int_iq = 0.0
        self.int_sec = 0.0
        # FIFO buffer for secondary control communication channel 
        self.comm_buffer = deque([self.v_gd_nom] * 5000, maxlen=5000)

    def _dynamics(self, state, v_id, v_iq, v_gd, v_gq, omega, p_total):
        i_d, i_q, v_dc = state
        v_dc = max(v_dc, 100.0)

        di_d = (v_id - v_gd - self.R * i_d + omega * self.L * i_q) / self.L
        di_q = (v_iq - v_gq - self.R * i_q - omega * self.L * i_d) / self.L

        p_ac = 1.5 * (v_gd * i_d + v_gq * i_q)
        dv_dc = (p_total - p_ac) / (self.C_dc * v_dc)

        return np.array([di_d, di_q, dv_dc])

    def step(self, t, p_pv, v_gd=None, f_grid=None, delay_steps=0):
        i_d, i_q, v_dc = self.state
        v_gd = self.v_gd_nom if v_gd is None else v_gd
        v_gq = 0.0
        omega = self.omega_nom if f_grid is None else 2.0 * np.pi * f_grid

        # Push current grid voltage measurement into communication buffer
        self.comm_buffer.append(v_gd)
        idx = max(0, len(self.comm_buffer) - 1 - int(delay_steps))
        v_gd_comm = self.comm_buffer[idx]

        # 1. Primary Droop Control (instant local response)
        p_droop = -self.k_droop_p * (omega - self.omega_nom)
        q_droop = -self.k_droop_q * (v_gd - self.v_gd_nom)

        # 2. Secondary Restoration Loop (uses networked v_gd_comm)
        err_sec = self.v_gd_nom - v_gd_comm
        self.int_sec = np.clip(self.int_sec + err_sec * self.dt, -500.0, 500.0)
        q_sec = self.kp_sec * err_sec + self.ki_sec * self.int_sec

        q_ref = np.clip(q_droop + q_sec, -15000.0, 15000.0)

        # 3. Outer DC-Link Voltage Regulator -> i_d_ref
        err_v = v_dc - self.V_dc_ref
        self.int_v = np.clip(self.int_v + err_v * self.dt, -100.0, 100.0)
        i_d_ref = np.clip(self.kp_v * err_v + self.ki_v * self.int_v, -80.0, 80.0)
        i_q_ref = np.clip(-q_ref / (1.5 * max(v_gd, 50.0)), -50.0, 50.0)

        # 4. Inner Decoupled dq Current Controllers
        err_id = i_d_ref - i_d
        self.int_id += err_id * self.dt
        v_id = self.kp_i * err_id + self.ki_i * self.int_id + v_gd - omega * self.L * i_q

        err_iq = i_q_ref - i_q
        self.int_iq += err_iq * self.dt
        v_iq = self.kp_i * err_iq + self.ki_i * self.int_iq + v_gq + omega * self.L * i_d

        # 5. RK4 Integration (p_pv + p_droop represents solar + battery droop support)
        p_total = p_pv + p_droop
        k1 = self._dynamics(self.state, v_id, v_iq, v_gd, v_gq, omega, p_total)
        k2 = self._dynamics(self.state + 0.5 * self.dt * k1, v_id, v_iq, v_gd, v_gq, omega, p_total)
        k3 = self._dynamics(self.state + 0.5 * self.dt * k2, v_id, v_iq, v_gd, v_gq, omega, p_total)
        k4 = self._dynamics(self.state + self.dt * k3, v_id, v_iq, v_gd, v_gq, omega, p_total)
        self.state = self.state + (self.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        # 6. Inverse Park Transform for 3-phase logging
        theta = omega * t
        i_a = i_d * np.cos(theta) - i_q * np.sin(theta)
        i_b = i_d * np.cos(theta - 2 * np.pi / 3) - i_q * np.sin(theta - 2 * np.pi / 3)
        i_c = i_d * np.cos(theta + 2 * np.pi / 3) - i_q * np.sin(theta + 2 * np.pi / 3)

        return {
            "t": t,
            "i_d": self.state[0],
            "i_q": self.state[1],
            "v_dc": self.state[2],
            "i_a": i_a,
            "i_b": i_b,
            "i_c": i_c,
            "p_ac": 1.5 * v_gd * self.state[0],
            "q_ac": -1.5 * v_gd * self.state[1],
            "v_gd": v_gd,
            "f_grid": omega / (2.0 * np.pi),
        }


if __name__ == "__main__":
    inv = GridTiedInverter(dt=1e-4)
    steps = int(1.5 / inv.dt)
    history = []

    for k in range(steps):
        t = k * inv.dt
        # Event 1 (t=0.3s): Normal solar irradiance step (10 kW -> 18 kW)
        p_pv = 10000.0 if t < 0.3 else 18000.0
        # Event 2 (t=0.7s): Normal 5% grid voltage dip (heavy motor start nearby)
        v_gd = inv.v_gd_nom * (0.95 if 0.7 <= t < 1.1 else 1.0)
        # Event 3 (t=1.1s): Normal -0.15 Hz grid frequency sag
        f_grid = 59.85 if t >= 1.1 else 60.0

        history.append(inv.step(t, p_pv=p_pv, v_gd=v_gd, f_grid=f_grid))

    t_arr = np.array([h["t"] for h in history])
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(t_arr, [h["v_dc"] for h in history], color="tab:blue")
    axes[0].axhline(800.0, color="k", linestyle="--", alpha=0.5)
    axes[0].set_ylabel("V_dc (V)")
    axes[0].set_title("Normal Microgrid Transients (Solar Step, Voltage Dip, Freq Sag)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_arr, [h["p_ac"] / 1000.0 for h in history], color="tab:green", label="Active Power P (kW)")
    axes[1].set_ylabel("P (kW)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_arr, [h["q_ac"] / 1000.0 for h in history], color="tab:orange", label="Reactive Power Q (kVAR)")
    axes[2].set_ylabel("Q (kVAR)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/normal_transients.png", dpi=150)
    plt.show()
