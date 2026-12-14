import numpy as np
from rocket_sim import simulate
from pathlib import Path

X_list, y_list = [], []

for i in range(5000):
    mi = np.random.uniform(20000, 30000)
    Fthrust = np.random.uniform(700000, 800000)
    Cd = np.random.uniform(0.5, 1.5)
    A = np.random.uniform(1.5**2 * np.pi, 2**2 * np.pi)
    ignition_alt = np.random.uniform(100, 2900)

    label, v, y = simulate(mi=mi, Fthrust=Fthrust, Cd=Cd, A=A,
                           ignition_alt=ignition_alt)

    X_list.append([mi, Fthrust, Cd, A, ignition_alt])
    y_list.append(label)

X = np.array(X_list)
y = np.array(y_list)

print(np.bincount(y))

idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

np.savez(Path(__file__).parent / "landing.npz",
         x_train=X[:4000], y_train=y[:4000],
         x_test=X[4000:], y_test=y[4000:])