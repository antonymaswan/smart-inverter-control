import numpy as np
import matplotlib.pyplot as plt

class GridTiedInverter: 
    """
    Average-value 3-phase grid-tied DC-AC inverter in the synchronous dq-frame
    with cascaded outer DC-link voltage PI control and decoupled inner dq current PI control.
    """

    def __init__(self, dt=1e-4):
        self.dt = dt

        # Grid & Filter Parameters
        self.f_nom = 60.0
        self.omega = 2.0 * np.pi * self.f_nom
        self.V_grid_ll = 480 # Line to line RMS (V)
        self.v_gd = self.V_grid_ll * np.sqrt(2.0 / 3.0) # Peak phase voltage
        self.v_gq = 0.0 ## Phase Locked Loop aligned to d-axis

        self.L = 5e-3 # Filter inductance
        self.R = 0.1 # Filter resistance
        self.C_dc = 2200e-6 # DC-link capacitance 
        self.V_dc_ref = 800.0

        # Inner current loop
        self.kp_i = 15.0
        self.ki_i = 300.0

        # Outer DC-Link voltage loop
        self.kp_v = 0.5
        self.ki_v = 15.0

        self.reset()

    def reset(self):
        # State vector: [i_d, i_q, V_dc]
        self.state = np.array([15.0, 0.0, self.V_dc_ref], dtype=float)
        # PI integrators
        self.int_v = 15.0
        self.int_id = 0.0
        self.int_iq = 0.0
        self.q_ref = 0.0 # Reactive power reference (VAR)

    def _dynamics(self, state, v_id, v_iq, p_pv):
        i_d, i_q, v_dc = state
        v_dc = max(v_dc, 100)

        # L-filter dq-frame ODEs
        di_d = (v_id - self.v_gd - self.R * i_d + self.omega * self.L * i_q) / self.L
        di_q = (v_iq - self.v_gq - self.R * i_q - self.omega * self.L * i_d) / self.L

        # AC active power delivered to grid (power-invariant/amplitude-invariant scaling)
        p_ac = 1.5 * (self.v_gd * i_d + self.v_gq * i_q)
        dv_dc = (p_pv - p_ac) / (self.C_dc * v_dc)

        return np.array([di_d, di_q, dv_dc])

    def step(self, t, p_pv):
        i_d, i_q, v_dc = self.state

        # 1. Outer Loop: DC-Link Voltage Regulator -> i_d_ref
        # Note sign: if v_dc > V_dc_ref, we need MORE positive i_d to export power

        err_v = v_dc - self.V_dc_ref
        self.int_v += err_v * self.dt
        self.int_v = np.clip(self.int_v, -100.0, 100.0)
        i_d_ref = self.kp_v * err_v + self.ki_v * self.int_v
        i_d_ref = np.clip(i_d_ref, -80.0, 80.0)

        
        # Reactive current reference from Q_ref = -1.5 * v_gd * i_q
        i_q_ref = -self.q_ref / (1.5 * self.v_gd)

        # 2. Inner Loop: Decoupled dq Current Controllers -> v_id, v_iq
        err_id = i_d_ref - i_d
        self.int_id += err_id * self.dt
        v_id = (
            self.kp_i * err_id 
            + self.ki_i * self.int_id
            + self.v_gd
            - self.omega * self.L * i_q
        )

        err_iq = i_q_ref - i_q
        self.int_iq += err_iq * self.dt

        v_iq = (
            self.kp_i * err_iq 
            + self.ki_i * self.int_iq
            + self.v_gq
            + self.omega * self.L * i_d
        )

        # 3. 4th-Order Runge-Kutta (RK4) Integration Step
        k1 = self._dynamics(self.state, v_id, v_iq, p_pv)
        k2 = self._dynamics(self.state + 0.5 * self.dt * k1, v_id, v_iq, p_pv)
        k3 = self._dynamics(self.state + 0.5 * self.dt * k2, v_id, v_iq, p_pv)
        k4 = self._dynamics(self.state + self.dt * k3, v_id, v_iq, p_pv)
        self.state = self.state + (self.dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

        # 4. Inverse Park Transform (dq -> abc) for 3-phase sensor logging
        theta = self.omega * t
        i_a = i_d * np.cos(theta) - i_q * np.sin(theta)
        i_b = i_d * np.cos(theta - 2 * np.pi / 3) - i_q * np.sin(theta - 2 * np.pi / 3)
        i_c = i_d * np.cos(theta + 2 * np.pi / 3) - i_q * np.sin(theta + 2 * np.pi / 3)

        p_ac = 1.5 * self.v_gd * self.state[0]
        q_ac = -1.5 * self.v_gd * self.state[1]

        return {
            "t": t,
            "i_d": self.state[0],
            "i_q": self.state[1],
            "v_dc": self.state[2],
            "i_a": i_a,
            "i_b": i_b,
            "i_c": i_c,
            "p_ac": p_ac,
            "q_ac": q_ac,
        }


if __name__ == "__main__":
    inv = GridTiedInverter(dt=1e-4)
    T_end = 1.0
    steps = int(T_end / inv.dt)

    history = []
    for k in range(steps):
        t = k * inv.dt
        # Step solar input power from 10 kW to 20 kW at t = 0.5 s
        p_pv = 10000.0 if t < 0.5 else 20000.0
        history.append(inv.step(t, p_pv))

    t_arr = np.array([h["t"] for h in history])
    v_dc_arr = np.array([h["v_dc"] for h in history])
    i_d_arr = np.array([h["i_d"] for h in history])
    i_a_arr = np.array([h["i_a"] for h in history])
    i_b_arr = np.array([h["i_b"] for h in history])
    i_c_arr = np.array([h["i_c"] for h in history])

    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(t_arr, v_dc_arr, color="tab:blue", linewidth=1.5)
    axes[0].axhline(800.0, color="k", linestyle="--", alpha=0.6)
    axes[0].set_ylabel("DC-Link V_dc (V)")
    axes[0].set_title("Baseline Grid-Tied Inverter Response (10 kW -> 20 kW Solar Step at t=0.5s)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_arr, i_d_arr, color="tab:green", linewidth=1.5, label="i_d (Active)")
    axes[1].set_ylabel("d-axis Current (A)")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_arr, i_a_arr, label="i_a", alpha=0.85)
    axes[2].plot(t_arr, i_b_arr, label="i_b", alpha=0.85)
    axes[2].plot(t_arr, i_c_arr, label="i_c", alpha=0.85)
    axes[2].set_ylabel("3-Phase Currents (A)")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_xlim(0.45, 0.65)  # Zoom in around the transient
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/baseline_check.png", dpi=150)
    plt.show()
        
        








