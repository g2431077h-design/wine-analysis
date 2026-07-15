import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



df = pd.read_csv("data/wine.csv")

x = df["alcohol"].to_numpy()
y = df["quality"].to_numpy()


a, b = np.polyfit(x, y, 1)
y_pred = a * x + b

ss_res = np.sum((y - y_pred) ** 2)
ss_tot = np.sum((y - np.mean(y)) ** 2)
r2 = 1 - ss_res / ss_tot


mse = np.mean((y - y_pred) ** 2)

print("説明変数：alcohol")
print("目的変数：quality")
print(f"回帰係数：{a:.4f}")
print(f"切片：{b:.4f}")
print(f"決定係数 R²：{r2:.4f}")
print(f"平均二乗誤差 MSE：{mse:.4f}")

order = np.argsort(x)
x_sorted = x[order]
y_pred_sorted = y_pred[order]

plt.figure(figsize=(8, 6))

plt.scatter(
    x,
    y,
    alpha=0.4,
    label="Actual data"
)

plt.plot(
    x_sorted,
    y_pred_sorted,
    linewidth=2,
    label="Regression line"
)

plt.xlabel("Alcohol")
plt.ylabel("Quality")
plt.title("Linear Regression: Alcohol and Wine Quality")
plt.grid()
plt.legend()
plt.tight_layout()

plt.savefig("linear_regression.png", dpi=300)

plt.show()
