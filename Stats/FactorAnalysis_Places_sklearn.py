import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler

# Given
m = 3
data_dir = os.path.expanduser("~/data/ml/")
fpath_places = os.path.join(data_dir, "places_tf.csv")

# Read data
df_places = pd.read_csv(fpath_places, index_col="id")
print(df_places)

# Standardize variables
Z = StandardScaler().fit_transform(df_places.to_numpy())
# print(Z.shape)

# Factor analysis
fa = FactorAnalysis(n_components=m, svd_method="lapack", rotation="varimax")
# fa = FactorAnalysis(n_components=m, svd_method="lapack")
# fa = FactorAnalysis(n_components=m, svd_method="randomized")
fa.fit(Z)
components = fa.components_.T
print("\nCovariance:\n", fa.get_covariance())
print("\nComponents:\n", components)
print("\nNoise Variance:\n", fa.noise_variance_)

# Show components matrix as image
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
