import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import statsmodels.api as sm
from statsmodels.sandbox.regression.gmm import IV2SLS

# Load the datasets
df1 = pd.read_csv('homework_13.1.csv')
df2 = pd.read_csv('homework_13.2.csv')
df3 = pd.read_csv('homework_13.3.csv')

# =============================================================================
# QUESTION 1: Use instrumental variables to find the effect of X on Z
# =============================================================================

print("QUESTION 1: Effect of X on Z using IV")
print("=" * 50)

# In IV, we need to identify:
# - Y (outcome): Z
# - X (treatment): X  
# - Z (instrument): Y (this seems to be the instrument based on the question)

# Two-Stage Least Squares manually:
# First stage: regress X on instrument Y
X1 = df1['X'].values.reshape(-1, 1)
Y_instrument = df1['Y'].values.reshape(-1, 1)
Z_outcome = df1['Z'].values

# First stage regression: X ~ Y
first_stage = LinearRegression()
first_stage.fit(Y_instrument, X1)
X_predicted = first_stage.predict(Y_instrument)

# Second stage regression: Z ~ X_predicted
second_stage = LinearRegression()
second_stage.fit(X_predicted.reshape(-1, 1), Z_outcome)
iv_coefficient_q1 = second_stage.coef_[0]

print(f"IV coefficient (effect of X on Z): {iv_coefficient_q1:.4f}")

# Alternative using statsmodels IV2SLS
# Outcome: Z, Endogenous: X, Instruments: Y
try:
    iv_model = IV2SLS(df1['Z'], sm.add_constant(df1['X']), sm.add_constant(df1['Y']))
    iv_results = iv_model.fit()
    print(f"IV coefficient (statsmodels): {iv_results.params[1]:.4f}")
except:
    print("Statsmodels IV failed, using manual calculation")

print(f"\nClosest answer: {iv_coefficient_q1:.4f}")

# =============================================================================
# QUESTION 2: Use 2SLS to find effect of X2 on Y2
# =============================================================================

print("\n\nQUESTION 2: Effect of X2 on Y2 using 2SLS")
print("=" * 50)

# Here Z2 is likely the instrument for X2, outcome is Y2
X2_endo = df2['X2'].values
Z2_instrument = df2['Z2'].values  
Y2_outcome = df2['Y2'].values

# First stage: X2 ~ Z2
first_stage_q2 = LinearRegression()
first_stage_q2.fit(Z2_instrument.reshape(-1, 1), X2_endo)
X2_predicted = first_stage_q2.predict(Z2_instrument.reshape(-1, 1))

# Second stage: Y2 ~ X2_predicted
second_stage_q2 = LinearRegression()
second_stage_q2.fit(X2_predicted.reshape(-1, 1), Y2_outcome)
iv_coefficient_q2 = second_stage_q2.coef_[0]

print(f"2SLS coefficient (effect of X2 on Y2): {iv_coefficient_q2:.4f}")

# Alternative approach with statsmodels
try:
    iv_model_q2 = IV2SLS(df2['Y2'], sm.add_constant(df2['X2']), sm.add_constant(df2['Z2']))
    iv_results_q2 = iv_model_q2.fit()
    print(f"2SLS coefficient (statsmodels): {iv_results_q2.params[1]:.4f}")
except:
    print("Using manual calculation")

print(f"\nClosest answer: {iv_coefficient_q2:.4f}")

# =============================================================================
# QUESTION 3: Identify compliers in homework_13.3.csv
# =============================================================================

print("\n\nQUESTION 3: Identifying compliers")
print("=" * 50)

# Compliers are those for whom changing Z from 0 to 1 increases X
# Since ZW_int = Z3 * W3, and this affects X3, we need to understand
# how X3 responds to changes in Z3

# Let's run a regression to see how X3 relates to Z3, W3, and ZW_int
# X3 ~ Z3 + W3 + ZW_int

X_reg = sm.add_constant(df3[['Z3', 'W3', 'ZW_int']])
model_compliers = sm.OLS(df3['X3'], X_reg).fit()
print("Regression of X3 on Z3, W3, ZW_int:")
print(model_compliers.summary().tables[1])

# The effect of Z3 on X3 is: coefficient_Z3 + coefficient_ZW_int * W3
# For compliers, this should be positive (increasing Z3 increases X3)

coef_Z3 = model_compliers.params['Z3']
coef_ZW_int = model_compliers.params['ZW_int']
coef_W3 = model_compliers.params['W3']

print(f"\nCoefficient on Z3: {coef_Z3:.4f}")
print(f"Coefficient on ZW_int: {coef_ZW_int:.4f}")
print(f"Coefficient on W3: {coef_W3:.4f}")

# The marginal effect of Z3 on X3 = coef_Z3 + coef_ZW_int * W3
# Compliers have positive marginal effect
df3['marginal_effect_Z3'] = coef_Z3 + coef_ZW_int * df3['W3']
compliers = df3['marginal_effect_Z3'] > 0

print(f"\nNumber of compliers: {compliers.sum()}")
print(f"Number of non-compliers: {(~compliers).sum()}")

# Check correlation with W3
compliers_pos_W3 = df3[df3['W3'] > 0]['marginal_effect_Z3'] > 0
compliers_neg_W3 = df3[df3['W3'] < 0]['marginal_effect_Z3'] > 0

print(f"Proportion of compliers with positive W3: {compliers_pos_W3.mean():.4f}")
print(f"Proportion of compliers with negative W3: {compliers_neg_W3.mean():.4f}")

if coef_ZW_int > 0:
    print("\nCompliers are those with POSITIVE W3 values")
else:
    print("\nCompliers are those with NEGATIVE W3 values")

# =============================================================================
# QUESTION 4: Instrument validity analysis
# =============================================================================

print("\n\nQUESTION 4: Instrument validity")
print("=" * 50)

print("Given code:")
print("Z4 = np.random.normal(0, 1, num)")
print("W4 = np.random.normal(0, 1, num)")  
print("ZW_int = W4 * Z4")
print("X4 = Z4 + W4 - 2 * ZW_int + np.random.normal(0, 1, num)")
print("Y4 = W4 + X4 - Z4 + np.random.normal(0, 1, num)")

print("\nFor Z4 to be a valid instrument:")
print("1. Relevance: Z4 must affect X4 (✓ - Z4 appears in X4 equation)")
print("2. Exogeneity: Z4 must not directly affect Y4 (except through X4)")

print("\nLet's substitute X4 into Y4:")
print("Y4 = W4 + X4 - Z4 + ε")
print("Y4 = W4 + (Z4 + W4 - 2*W4*Z4 + ε1) - Z4 + ε2")
print("Y4 = W4 + Z4 + W4 - 2*W4*Z4 - Z4 + ε1 + ε2")
print("Y4 = 2*W4 - 2*W4*Z4 + ε1 + ε2")

print("\nZ4 does NOT appear directly in the reduced form of Y4!")
print("Z4 only affects Y4 through X4.")
print("\nTherefore, Z4 IS a valid instrument.")

# Summary of answers
print("\n" + "="*60)
print("SUMMARY OF ANSWERS:")
print("="*60)
print(f"Question 1 - IV coefficient: {iv_coefficient_q1:.4f}")
print(f"Question 2 - 2SLS coefficient: {iv_coefficient_q2:.4f}")
print("Question 3 - Compliers depend on sign of interaction coefficient")
print("Question 4 - Z4 is a valid instrument (Option C)")