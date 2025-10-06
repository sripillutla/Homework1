import numpy as np
import matplotlib.pyplot as plt
from helper import plotHisto
import random

#INPUTS
#data: list of data points
#numbins: number of bins in the output histogram
#minimum: the minimum value of the histogram range
#maximum: the maximum value of the histogram range
#
#RETURNS:
#histo: a list of length numbins, with each entry containing the number of data points in the corresponding histogram bin
# 0. FILL IN
def buildHisto (data, numbins, minimum, maximum):
    bin_width = (maximum - minimum) / numbins
    histo = [0] * numbins
    for value in data:
        if minimum <= value < maximum:
            index = int((value - minimum) / bin_width)
            if index == numbins:
                index -= 1
            histo[index] += 1
    return histo

data = np.loadtxt('math_scores.txt')



# 1. Build and plot histogram with 10 bins
# Histogram 1: 10 bins
histo1 = buildHisto(data, 10, 0, 100)
plotHisto(histo1, "hist1.png", 0, 100)


# 2. Build and plot histogram with 200 bins
# Histogram 2: 200 bins
histo2 = buildHisto(data, 200, 0, 100)
plotHisto(histo2, "hist2.png", 0, 100)

# 3. How many bins would be good for this data set - we have a formula from Lecture 2 to Calculate the optimal bin width

def cross_val_score(data, bin_width, min_val=0.0, max_val=100.0):
    bins = np.arange(min_val, max_val + bin_width, bin_width)
    hist, _ = np.histogram(data, bins=bins)
    n = len(data)
    score = (2 / ((n-1) * bin_width)) - ((n+1) / ((n-1) * bin_width)) * np.sum(hist**2)
    return score

# Try a range of bin widths
bin_widths = np.linspace(1, 1000.0, 1000)
scores = [cross_val_score(data, bw) for bw in bin_widths]

# Plot cross-validation scores
plt.plot(bin_widths, scores, marker='o')
plt.xlabel("Bin Width")
plt.ylabel("Cross_Validation_Score")
plt.title("Optimal Bin Width via Cross-Validation")
plt.grid(True)
plt.savefig("CrossValidationScore.png")
plt.show()

# Histogram 3: Optimal bins
histo3 = buildHisto(data, 20, 0, 100)
plotHisto(histo3, "hist3.png", 0, 100)

# 4. Randomly select 10% of the data and plot with number of bins from 3
# Histogram 4: 10% sample with optimal bins
sample_size = int(0.1 * len(data))
sample = np.random.choice(data, size=sample_size, replace=False)
histo4 = buildHisto(sample, 20, 0, 100)
plotHisto(histo4, "hist4.png", 0, 100)
