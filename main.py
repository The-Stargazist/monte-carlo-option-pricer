import numpy as np
from scipy.stats import norm, qmc

#Define Model & Simulation Parameters
S0 = 100.0    # Initial Stock Price
K = 105.0     # Strike Price
T = 0.5       # Time to Maturity (Years)
r = 0.05      # Risk-Free Rate
sigma = 0.20  # Volatility
N = 1048576   # Number of Antithetic Pairs

#Generate Quasi-Random Numbers 
sobol_engine = qmc.Sobol(d=1)
U = sobol_engine.random(N).squeeze()
Z = norm.ppf(U)

#calc drift and volatility constants
Drift = (r - 0.5 * sigma**2) * T   
Volf = sigma * np.sqrt(T)           

#Antithetic Variates over 2 paths
S_t1 = S0 * np.exp(Drift + Volf * Z)
S_t2 = S0 * np.exp(Drift - Volf * Z)

#Calcuate payoff after combinng paths and taking the avg
Payoffs = 0.5 * (np.maximum(S_t1 - K, 0) + np.maximum(S_t2 - K, 0))

#finally get option price
avg_payoff = np.mean(Payoffs)
Discount_Factor = np.exp(-r * T)
opt_price = avg_payoff * Discount_Factor

#calculate error
sd = np.std(Payoffs)
se = sd / np.sqrt(N)

# --- 8. Print Results ---
print(f"Option Price: {opt_price:.4f}")
print(f"Standard Error : {se:.6f}")