import numpy as np

clean = np.load("data/processed/X_test.npy")
flare = np.load("results/flare/X_test_flare.npy")

diff = np.abs(flare - clean)

print("Arrays identical:", np.array_equal(clean, flare))
print("Maximum difference:", diff.max())
print("Mean difference:", diff.mean())
print("Samples changed:", np.any(diff > 1e-6, axis=1).sum())
