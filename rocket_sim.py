import numpy as np
import matplotlib.pyplot as plt

# Outcome labels (these become the classes for the network later)
CRASHED, LANDED, STALLED = 0, 1, 2

p = 1.2105          # air density (kg/m^3)
g = 9.8067          # gravity (m/s^2)
delta_t = 0.1       # time step (s)
SAFE_SPEED = 5.0    # touchdown at or below this speed counts as landed (m/s)


def simulate(mi=26000, Fthrust=760000, Cd=1.0, A=1.85**2 * np.pi,
             ignition_alt=1500, y0=3000, mass_flow_rate=300,
             min_throttle=0.3, goal_decel=8.0, Kp=0.3, record=False):
    """Run one landing.

    Returns (label, final_speed, final_altitude), where label is
    0 = crashed, 1 = landed, 2 = stalled mid-air.
    With record=True it also returns (t_log, v_log, y_log) for plotting.
    """

    # start at terminal velocity (drag balances weight), as in your original
    v = np.sqrt((2 * mi * g) / (p * A * Cd))   # downward speed (m/s)
    y = y0                                      # altitude (m)
    t = 0.0

    t_log, v_log, y_log = [], [], []

    while v > 0 and y > 0:
        Fgrav = mi * g
        Fdrag = 0.5 * p * v**2 * A * Cd

        if y > ignition_alt:
            throttle = 0.0                      # engine off: free fall
        else:
            # speed we would like to have at this altitude
            # (v^2 = 2*a*y, never below 2 m/s)
            target_v = max(2.0, np.sqrt(2 * goal_decel * y))
            hover = Fgrav / Fthrust             # throttle that exactly balances weight
            # push harder when too fast, ease off when slower than target
            throttle = hover + Kp * (v - target_v)
            throttle = min(1.0, max(min_throttle, throttle))

        current_thrust = Fthrust * throttle     # set on every pass, no NameError
        current_flow = mass_flow_rate * throttle

        Fnet = (current_thrust + Fdrag) - Fgrav  # positive = upward
        a = Fnet / mi

        v = v - a * delta_t
        y = y - v * delta_t
        t = t + delta_t
        mi -= current_flow * delta_t

        if record:
            t_log.append(t)
            v_log.append(v)
            y_log.append(y)

    # decide the outcome
    if y <= 0:
        label = LANDED if v <= SAFE_SPEED else CRASHED
    else:
        label = STALLED                          # speed hit zero while still in the air

    if record:
        return label, v, y, (t_log, v_log, y_log)
    return label, v, y


if __name__ == "__main__":
    # run one example and plot it (plotting stays out of simulate())
    names = {CRASHED: "crashed", LANDED: "landed", STALLED: "stalled mid-air"}
    label, v, y, (t_log, v_log, y_log) = simulate(ignition_alt=1500, record=True)
    print(names[label], "| final speed:", round(v, 2), "| final altitude:", round(y, 2))

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 7))
    ax1.plot(t_log, v_log, color="C0")
    ax1.axhline(0, color="black", linewidth=0.5)
    ax1.set_ylabel("Velocity (m/s)")
    ax1.set_title("Velocity time graph")
    ax1.grid(True)

    ax2.plot(t_log, y_log, color="C0")
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Altitude (m)")
    ax2.grid(True)

    plt.tight_layout()
    plt.show()