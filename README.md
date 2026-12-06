# Fault-tolerant predictive EMS for an LFP solar–battery site (simulation code)

- `ftsim.py` – plant (1-RC LFP model, assumed flat OCV), sensor faults, standard and augmented EKF, CUSUM, hourly LP-MPC, closed-loop `simulate()`.
- `profiles.py` – synthetic load / PV / tariff profiles (hot climate).
- `run_batches.py` – re-runs every scenario in the paper (needs numpy, cvxpy with Clarabel).
- `ft_runs.csv`, `ft_summary*.csv` – results used in the paper (means of 3 seeds).

Controllers: `std` standard EKF + MPC; `aug` augmented EKF + capacity-aware MPC; `ft` aug + CUSUM + 2-sigma SOC back-off + calibration excursion; `ftnc` ft without calibration; `oracle` true SOC.
Limits: assumed OCV curve, perfect model match between plant and estimator, synthetic data, perfect forecasts.
