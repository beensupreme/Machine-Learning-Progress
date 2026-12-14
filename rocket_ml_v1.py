import numpy as np
from pathlib import Path

np.random.seed(0)

d = np.load(Path(__file__).parent / "landing.npz")
X, y = d["x_train"], d["y_train"]
Xt, yt = d["x_test"], d["y_test"]

#binary system
y = (y == 1).astype(int)
yt = (yt == 1).astype(int)

# normalise using the TRAINING mean and std only
mean = X.mean(0)
std = X.std(0)

X = (X - mean) / std
Xt = (Xt - mean) / std

W1, b1 = np.random.randn(5, 16) * 0.05, np.zeros(16)
W2, b2 = np.random.randn(16, 2) * 0.05, np.zeros(2)

def forward(X):
    h = np.maximum(0, X @ W1 + b1)
    z = h @ W2 + b2
    p = np.exp(z - z.max(1, keepdims=True))
    return h, p / p.sum(1, keepdims=True)

lr = 0.3

for epoch in range(30):
    for i in range(0, len(X), 64):
        xb, yb = X[i:i+64], y[i:i+64]
        h, p = forward(xb)
        dz = p.copy(); dz[range(len(yb)), yb] -= 1; dz /= len(yb)
        dh = (dz @ W2.T) * (h > 0)
        W2 -= lr * h.T @ dz; b2 -= lr * dz.sum(0)
        W1 -= lr * xb.T @ dh; b1 -= lr * dh.sum(0)

# results
probs = forward(Xt)[1]
pred = probs.argmax(1)
conf = probs.max(1)

print("baseline (always guess the majority):", max(yt.mean(), 1 - yt.mean()))
print("train accuracy:", (forward(X)[1].argmax(1) == y).mean())
print("test accuracy: ", (pred == yt).mean())

# every wrong prediction
wrong = np.where(pred != yt)[0]
print(len(wrong), "wrong out of", len(yt))
for i in wrong[:10]:
    print(i, d["x_test"][i].round(1), "pred", pred[i], "actual", yt[i], "conf", round(conf[i], 2))

# save predictions and the trained model for later analysis
np.savez(Path(__file__).parent / "predictions.npz",
         x_test=d["x_test"], actual=yt, pred=pred, conf=conf)
np.savez(Path(__file__).parent / "model.npz",
         W1=W1, b1=b1, W2=W2, b2=b2, mean=mean, std=std)

while True:
    s = input("Test row (0-999, q to quit): ")
    if s == "q":
        break
    idx = int(s)
    p = forward(Xt[idx:idx+1])[1]
    print("inputs (raw):", d["x_test"][idx].round(2))
    print("predicted:", p.argmax(), "| actual:", yt[idx], "| confidence:", round(p.max(), 3))