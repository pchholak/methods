import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Given
m = 3
data_dir = os.path.expanduser("~/data/ml/")
fpath_places = os.path.join(data_dir, "places_tf.csv")

# Read data
df_places = pd.read_csv(fpath_places, index_col="id")
# print(df_places)

# Standardize variables
df_zscores = (df_places - df_places.mean()) / df_places.std()
Z = df_zscores.to_numpy()
# print(Z.shape)

# Compute sample correlation matrix
n = Z.shape[0]
R = (Z.T @ Z) / (n - 1)
# print(R)

# Eigen-decomposition of R
eigvals, eigvecs = np.linalg.eigh(R)
# print("eigenvals:", eigvals)
# print("eigenvecs:", eigvecs)

# Compute factor loadings
Q_m = np.fliplr(eigvecs[:, -m:])
sqrt_sorted_eigvals_m = np.sqrt(eigvals[-1 : -(m + 1) : -1])
L = Q_m @ np.diag(sqrt_sorted_eigvals_m)
print(L)

# Communalities and specific variances
communalities = np.sum(L**2, axis=1)
total_communality = communalities.sum()
spec_variances = 1 - communalities
print("Communalities:", communalities)
print("Total communality:", total_communality)
print("Sum of eigenvalues:", (sqrt_sorted_eigvals_m**2).sum())
print("Specific variances:", spec_variances)


# Show components matrix as image
components = L
vmax = np.abs(components).max()
fig, ax = plt.subplots()
im = ax.imshow(components, cmap="RdBu_r", vmax=vmax, vmin=-vmax)
ax.set_yticks(np.arange(len(df_places.columns)))
ax.set_yticklabels(df_places.columns)
ax.set_xticks(np.arange(m))
ax.set_xticklabels([f"C{i+1}" for i in range(m)])
plt.colorbar(im)
plt.tight_layout()
plt.show()
