import matplotlib.pyplot as plt
import pandas as pd
from factor_analyzer import FactorAnalyzer
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity, calculate_kmo
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler

# Loading data
X_raw, y_raw = load_iris(return_X_y=True, as_frame=True)
print(X_raw.head())  # show data sample
print(X_raw.info())  # show df info

# Preprocess data
#   Standardize data
X = (X_raw - X_raw.mean()) / X_raw.std()
print(X.head())


# Adequacy Test
# => Bartlett’s test of sphericity checks whether or not the observed variables intercorrelate at all using the observed correlation matrix against the identity matrix. If the test found statistically insignificant, you should not employ a factor analysis.
chi_square_value, p_value = calculate_bartlett_sphericity(X)
print(chi_square_value, p_value)

# => Kaiser-Meyer-Olkin (KMO) Test measures the suitability of data for factor analysis. KMO estimates the proportion of variance among all the observed variable; lower proportion is more suitable for factor analysis. KMO values range between 0 and 1: value of KMO less than 0.6 is considered inadequate.
kmo_all, kmo_model = calculate_kmo(X)
print(kmo_model)

# Choosing the number of factors
#   Create factor analysis object and perform factor analysis
fa = FactorAnalyzer(n_factors=4, rotation=None)
fa.fit(X)

#   Check Eigenvalues
ev, v = fa.get_eigenvalues()
print(ev)

# #   Create scree plot (elbow method) using matplotlib
# plt.plot(ev, "o-")
# plt.title("Scree Plot")
# plt.xlabel("Factors")
# plt.ylabel("Eigenvalue")
# plt.grid()
# plt.show()

# Performing Factor Analysis
#   Create factor analysis object and perform factor analysis
fa = FactorAnalyzer(n_factors=2, rotation="varimax")
fa.fit(X)

#   Found loadings for 2 factors
print(pd.DataFrame(fa.loadings_, index=X.columns))

#   Get variance of each factor
print(fa.get_factor_variance())
