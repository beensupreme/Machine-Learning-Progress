import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

np.random.seed(0)
d = np.load(Path(__file__).parent / "digits.npz")
X, y = d["x_train"].reshape(-1, 64)/16, d["y_train"]
Xt, yt = d["x_test"].reshape(-1, 64)/16, d["y_test"]

W1, b1 = np.random.randn(64, 128) * 0.05, np.zeros(128)
W2, b2 = np.random.randn(128, 10) * 0.05, np.zeros(10)

print(d["x_train"].shape)
print(d["x_train"].reshape(-1, 64).shape)
print(d["y_train"].shape)
print(d["y_train"][0].shape)

plt.imshow(d["x_train"][0], cmap = "gray")
plt.title(d["y_train"][0])
plt.show()

def forward(X):
    h = np.maximum(0, X @ W1 + b1)
    z = h @ W2 + b2
    p = np.exp(z-z.max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True)

lr = 0.3

for epoch in range(30):
    for i in range(0, 1437, 64):
        xb, yb = X[i:i+64], y[i:i+64]
        h, p = forward(xb)
        dz = p.copy(); dz[range(len(yb)), yb] -= 1; dz /= len(yb)
        dh = (dz @ W2.T) * (h>0)
        W2 -= 0.1 * h.T @ dz; b2 -= lr * dz.sum(0)
        W1 -= 0.1 * xb.T @ dh; b1 -= lr * dh.sum(0)

while True:
    s = input("Test image number (0-359, or q to quit): ")
    if s == "q":
        break
    idx = int(s)
    p = forward(Xt[idx:idx+1])[1]
    plt.imshow(d["x_test"][idx], cmap="gray")
    plt.title(f"Guess: {p.argmax()}  (confidence {p.max():.0%})")
    plt.show()
    print("Actual:", yt[idx])

idx = 5
x = Xt[idx:idx+1]
p = forward(x)[1]
print("predicted: ", p.argmax(), " Actual: ", yt[idx])
print("Confidence: ", p.max())
print(np.round(p, 4))

print((forward(Xt)[1].argmax(1) == yt).mean())