import matplotlib.pyplot as plt
import statsmodels.api as sm
from patsy import dmatrices

# Data
df = sm.datasets.get_rdataset("Guerry", "HistData").data

vars = ['Department', 'Lottery', 'Literacy', 'Wealth', 'Region']
df = df[vars]
df = df.dropna()
# print(df[-5:])

# Design matrices (endogenous and exogenous)
y, X = dmatrices('Lottery ~ Literacy + Wealth + Region', data=df, return_type='dataframe')
# print(y[:3])
# print(X[:3])

# Model fit and summary
mod = sm.OLS(y, X)      # Describe model
res = mod.fit()         # Fit model
print(res.summary())    # Summarize model
# print(res.params)    # Summarize model
# print(res.rsquared)    # Summarize model
# print(dir(res))

# Diagnostics and specification tests
print(sm.stats.linear_rainbow(res)) # (F-stat, p-val)

sm.graphics.plot_partregress('Lottery', 'Wealth', ['Region', 'Literacy'], data=df, obs_labels=False)
plt.show()
