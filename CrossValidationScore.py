import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt('math_scores.txt')

# Cross-validation score function
def cross_val_score(data, bin_width, min_val=0.0, max_val=100.0):
    bins = np.arange(min_val, max_val + bin_width, bin_width)
    hist, _ = np.histogram(data, bins=bins)
    n = len(data)
    score = (2 / ((n-1) * bin_width)) - ((n+1) / ((n-1) * bin_width)) * np.sum(hist**2)
    return score

# Try a range of bin widths
bin_widths = np.linspace(1, 100.0, 100)
scores = [cross_val_score(data, bw) for bw in bin_widths]

# Plot cross-validation scores
plt.plot(bin_widths, scores, marker='o')
plt.xlabel("Bin Width")
plt.ylabel("Cross-Validation Score")
plt.title("Optimal Bin Width via Cross-Validation")
plt.grid(True)
plt.savefig("cross_val_scores.png")
plt.show()