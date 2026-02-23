import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

st.title("ISLR Regression Slope Reversal Demo")
st.markdown("""
This app simulates a **Data Generating Process (DGP)** as described in ISLR:
$y = \\beta_0 + \\beta_1 x + \\epsilon$, where $\\beta_1 > 0$ (positive correlation).
""")

# (i) DGP Parameters
st.sidebar.header("1. Define the DGP")
beta0 = st.sidebar.number_input("Intercept (β₀)", value=5.0)
beta1 = st.sidebar.number_input("Slope (β₁) — must be positive", value=2.0, min_value=0.01, step=0.1)
sigma = st.sidebar.slider("Noise Level (σ)", 0.0, 5.0, 1.0, step=0.1)

st.sidebar.markdown(f"**DGP:** $y = {beta0} + {beta1}x + \\epsilon$, $\\epsilon \\sim N(0, {sigma}^2)$")

# (ii) 4 x-values
st.sidebar.header("2. Select 4 X-values")
x_input = st.sidebar.text_input("Enter 4 x-values (comma-separated)", "1, 2, 3, 4")

try:
    x_vals = [float(x.strip()) for x in x_input.split(",")]
    if len(x_vals) != 4:
        st.error("Please enter exactly 4 x-values.")
        st.stop()
except ValueError:
    st.error("Invalid input. Please enter numeric values separated by commas.")
    st.stop()

# Generate y values
np.random.seed(42)
errors = np.random.normal(0, sigma, 4)
y_vals = beta0 + beta1 * np.array(x_vals) + errors
df4 = pd.DataFrame({'x': x_vals, 'y': y_vals})

def fit_reg(df):
    model = LinearRegression()
    model.fit(df[['x']], df['y'])
    return model

model4 = fit_reg(df4)
slope4 = model4.coef_[0]
intercept4 = model4.intercept_

# (iii) First scatterplot
st.subheader("Step 1 — Original 4 Points and Regression Line")
st.markdown(f"Fitted regression: $\\hat{{y}} = {intercept4:.2f} + {slope4:.2f}x$ — slope is **positive** ✅")

fig1, ax1 = plt.subplots(figsize=(7, 4))
ax1.scatter(df4['x'], df4['y'], color='steelblue', s=80, zorder=5, label='4 Data Points')
x_range = np.linspace(min(x_vals) - 1, max(x_vals) + 1, 200).reshape(-1, 1)
ax1.plot(x_range, model4.predict(x_range), color='red', linestyle='--',
         label=f'Regression line (slope = {slope4:.2f})')
ax1.set_xlabel("x")
ax1.set_ylabel("y")
ax1.set_title("Scatterplot: 4 Points")
ax1.legend()
st.pyplot(fig1)

# (iv) Mathematically derive 5th point that GUARANTEES slope flip
# OLS slope: b1 = Sxy / Sxx
# After adding (x5, y5), new slope = (Sxy + delta_xy) / (Sxx + delta_xx)
# We need new slope < 0
# Strategy: place x5 far to the right (high leverage), solve for y5 that guarantees negative slope

x_mean4 = np.mean(x_vals)
y_mean4 = np.mean(y_vals)
sxy4 = np.sum((df4['x'] - x_mean4) * (df4['y'] - y_mean4))
sxx4 = np.sum((df4['x'] - x_mean4) ** 2)

# Place x5 far from the mean for maximum leverage
x5 = x_mean4 + max(abs(np.array(x_vals) - x_mean4)) * 5 + 10

# After adding (x5, y5):
# new_x_mean = (4*x_mean4 + x5) / 5
# new slope = [sum_i(xi - new_xm)(yi - new_ym)] / [sum_i(xi - new_xm)^2]
# We solve numerically: pick y5 low enough to guarantee negative slope
# Using the exact formula:
# new_slope = [sxy4 + (4/5)*(x5-x_mean4)*(y5-y_mean4)] / [sxx4 + (4/5)*(x5-x_mean4)^2]
# Set numerator < 0 and solve for y5:
# sxy4 + (4/5)*(x5-x_mean4)*(y5-y_mean4) < 0
# y5 < y_mean4 - (5*sxy4) / (4*(x5-x_mean4))

dx = x5 - x_mean4
y5_critical = y_mean4 - (5 * sxy4) / (4 * dx)
# Push y5 well below the threshold to ensure flip
y5 = y5_critical - abs(y5_critical) * 0.5 - 5

# Verify the flip
df5 = pd.concat([df4, pd.DataFrame({'x': [x5], 'y': [y5]})], ignore_index=True)
model5 = fit_reg(df5)
slope5 = model5.coef_[0]
intercept5 = model5.intercept_

# If for any reason it didn't flip (edge case), push y5 further down
attempts = 0
while np.sign(slope5) >= 0 and attempts < 20:
    y5 -= abs(y5) * 0.5 + 10
    df5 = pd.concat([df4, pd.DataFrame({'x': [x5], 'y': [y5]})], ignore_index=True)
    model5 = fit_reg(df5)
    slope5 = model5.coef_[0]
    intercept5 = model5.intercept_
    attempts += 1

st.subheader("Step 2 — The Influential 5th Point")
st.info(f"""
**Derived 5th coordinate:** $(x_5, y_5) = ({x5:.2f},\\ {y5:.2f})$

This point was mathematically constructed to have **high leverage** (x₅ is far from the mean of the
original x-values) and a **very low y-value**, pulling the regression slope below zero.
""")

# (v) Second scatterplot
st.subheader("Step 3 — New Regression with All 5 Points")
st.markdown(f"New fitted regression: $\\hat{{y}} = {intercept5:.2f} + {slope5:.2f}x$ — slope is **negative** ✅")

fig2, ax2 = plt.subplots(figsize=(7, 4))
ax2.scatter(df4['x'], df4['y'], color='steelblue', s=80, zorder=5, label='Original 4 Points')
ax2.scatter([x5], [y5], color='green', marker='X', s=150, zorder=6, label=f'5th Point ({x5:.1f}, {y5:.1f})')
x_range5 = np.linspace(min(df5['x']) - 1, max(df5['x']) + 1, 200).reshape(-1, 1)
ax2.plot(x_range5, model5.predict(x_range5), color='darkred',
         label=f'New regression line (slope = {slope5:.2f})')
# Also show original line for comparison
ax2.plot(x_range5, model4.predict(x_range5), color='red', linestyle=':', alpha=0.5,
         label=f'Original line (slope = {slope4:.2f})')
ax2.set_xlabel("x")
ax2.set_ylabel("y")
ax2.set_title("Scatterplot: 5 Points — Slope Reversed")
ax2.legend()
st.pyplot(fig2)

if slope5 < 0:
    st.success(f"✅ Slope successfully flipped from **{slope4:.2f}** to **{slope5:.2f}**.")
else:
    st.error("Slope did not flip. This is unexpected — please report this input combination.")

# Written paragraph (required by task)
st.subheader("Discussion: Does a 5th Point Always Exist?")
st.markdown("""
**Yes, such a fifth point always exists**, regardless of the original four points or the
data-generating process. The reason lies in the geometry of ordinary least squares regression.
The OLS slope is determined entirely by the cross-product sum $S_{xy}$ and the sum of squares
$S_{xx}$. By placing a fifth point at a sufficiently extreme value of $x$ — far from the mean
of the original four points — we give that point enormous leverage, meaning it exerts
disproportionate influence on the estimated slope. Once $x_5$ is far enough from the original
mean, we can always choose a $y_5$ that is low enough to make the new $S_{xy}$ negative, which
in turn forces the slope to be negative regardless of how strongly positive the original slope was.
In the limit, as $x_5 \\to \\infty$, the influence of the original four points on the slope
becomes negligible, and the fifth point essentially determines the slope on its own. This
demonstrates a fundamental and important lesson from ISLR: with small samples, a single
influential observation can completely overturn the estimated relationship between $x$ and $y$,
even when the true underlying data-generating process has a strong positive slope. This is why
diagnostics for leverage and influence — such as Cook's distance and hat values — are essential
tools in regression analysis.
""")