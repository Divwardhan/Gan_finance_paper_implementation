import numpy as np
import matplotlib.pyplot as plt

def compute_drawdown(returns):
    prices = np.exp(np.cumsum(returns))
    peak = np.maximum.accumulate(prices)
    drawdown = (prices - peak) / peak
    return drawdown

def plot_drawdown(real, fake):
    plt.plot(compute_drawdown(real), label="Real")
    plt.plot(compute_drawdown(fake), label="Synthetic")
    plt.legend()
    plt.title("Drawdown Comparison")
    plt.show()
