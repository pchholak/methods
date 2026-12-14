import matplotlib.pyplot as plt
import pandas as pd
from factor_analyzer import FactorAnalyzer
from sklearn.datasets import load_iris

# Loading data
df = pd.read_csv("~/data/ml/bfi.csv")

# Preprocess data
#   Drop unnecessary columns
df.drop(["rownames", "gender", "education", "age"], axis=1, inplace=True)

#   Drop missing values rows
df.dropna(inplace=True)

print(df.info())
print(df.head())

# Adequacy Test
# => Bartlett’s test of sphericity checks whether or not the observed variables intercorrelate at all using the observed correlation matrix against the identity matrix. If the test found statistically insignificant, you should not employ a factor analysis.
from factor_analyzer.factor_analyzer import calculate_bartlett_sphericity

chi_square_value, p_value = calculate_bartlett_sphericity(df)
print(chi_square_value, p_value)

# => Kaiser-Meyer-Olkin (KMO) Test measures the suitability of data for factor analysis. KMO estimates the proportion of variance among all the observed variable; lower proportion is more suitable for factor analysis. KMO values range between 0 and 1: value of KMO less than 0.6 is considered inadequate.
from factor_analyzer.factor_analyzer import calculate_kmo

kmo_all, kmo_model = calculate_kmo(df)
print(kmo_model)

# Choosing the number of factors
#   Create factor analysis object and perform factor analysis
# fa = FactorAnalyzer()
# fa.analyze(df, 25, rotation=None)
fa = FactorAnalyzer(n_factors=25, rotation=None)
fa.fit(df)

#   Check Eigenvalues
ev, v = fa.get_eigenvalues()
print(ev)

# #   Create scree plot (elbow method) using matplotlib
# plt.scatter(range(1, df.shape[1] + 1), ev)
# plt.plot(range(1, df.shape[1] + 1), ev)
# plt.title("Scree Plot")
# plt.xlabel("Factors")
# plt.ylabel("Eigenvalue")
# plt.grid()
# plt.show()

# Performing Factor Analysis
#   Create factor analysis object and perform factor analysis
fa = FactorAnalyzer(n_factors=6, rotation="varimax")
fa.fit(df)

#   Found loadings for 6 factors
print(pd.DataFrame(fa.loadings_, index=df.columns))
# - Factor 1 has high factor loadings for E1,E2,E3,E4, and E5 (Extraversion)
# - Factor 2 has high factor loadings for N1,N2,N3,N4, and N5 (Neuroticism)
# - Factor 3 has high factor loadings for C1,C2,C3,C4, and C5 (Conscientiousness)
# - Factor 4 has high factor loadings for O1,O2,O3,O4, and O5 (Opennness)
# - Factor 5 has high factor loadings for A1,A2,A3,A4, and A5 (Agreeableness)
# - Factor 6 has none of the high loagings for any variable and is not easily interpretable. Its good if we take only five factors.

#   Create factor analysis object and perform factor analysis using 5 factors
fa = FactorAnalyzer(n_factors=5, rotation="varimax")
fa.fit(df)

#   Found loadings for 5 factors
print(pd.DataFrame(fa.loadings_, index=df.columns))

#   Get variance of each factor
print(fa.get_factor_variance())
