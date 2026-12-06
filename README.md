# Sensor drift vs battery ageing: fault-tolerant predictive EMS for an LFP solar-battery site

A battery's energy management system (EMS) plans with the state of charge (SOC) the BMS reports. On LFP cells the voltage curve is almost flat, so a current sensor that drifts slowly, or a battery that loses capacity, can make that SOC badly wrong. This project looks at what that does to a predictive EMS, and how the controller can protect itself.

![Control structure](figures/fig1_architecture.png)

## Setup

- 1 MWh / 500 kW LFP battery (1116 × 280 Ah cells, lumped 1-RC model), 600 kWp PV, commercial building, 620 kW import limit, time-of-use tariff. Synthetic hourly load and PV, 60 summer days per run.
- Hourly economic MPC (24 h linear program, CVXPY + Clarabel). Plant and EKF step every minute.
- Faults: current-sensor offset of 0.2%, 0.5% (10-day ramp) and 1% of 1C (step); 3 mV voltage offset; capacity fade to 85%; bias plus fade.
- Controllers:
  - `std`: standard EKF [SOC, V1] with nameplate capacity
  - `aug`: augmented EKF [SOC, V1, current bias, 1/capacity] and a capacity-aware MPC
  - `ft`: `aug` plus a CUSUM drift alarm and SOC limits pulled in by 2σ of the filter's SOC error
  - `oracle`: true SOC, for reference

## Results (mean of 3 noise seeds, 60 days)

| Fault | Controller | SOC RMSE (%) | BMS cut-off (h) | Outside 5-95% SOC (h) | Cost ($) |
|---|---|---|---|---|---|
| none | std | 0.06 | 0 | 7.8 | 75,426 |
| none | ft | 0.09 | 0 | 0.4 | 75,469 |
| 0.5% C bias (ramp) | std | 3.73 | 36.2 | 389.8 | 75,529 |
| 0.5% C bias (ramp) | ft | 0.09 | 0 | 0.4 | 75,469 |
| 1% C bias (step) | std | 14.40 | 305.0 | 446.4 | 76,196 |
| 1% C bias (step) | ft | 0.19 | 0 | 9.6 | 75,472 |
| 85% capacity | std | 7.53 | 301.3 | 431.0 | 76,315 |
| 85% capacity | ft | 0.10 | 0 | 0.7 | 76,709 |
| 0.5% bias + 85% capacity | std | 10.96 | 424.9 | 534.2 | 76,308 |
| 0.5% bias + 85% capacity | ft | 0.10 | 0 | 0.7 | 76,709 |
| 3 mV voltage bias | std | 0.40 | 0 | 34.6 | 75,418 |
| 3 mV voltage bias | ft | 0.74 | 0 | 8.0 | 75,494 |

Full tables: `ft_summary.csv`, `ft_summary_window.csv`, `ft_summary_flatwindow.csv`, raw runs in `ft_runs.csv`.

- The standard chain let the real SOC hit the BMS cut-off for up to 425 h in 60 days, while the energy bill hardly moved. Under capacity fade it even looked cheaper than the oracle, because it was using energy outside the safe limits.
- The fault-tolerant scheme removed every cut-off for about 0.06% extra cost.
- CUSUM on the bias estimate caught every current drift in 0.3 to 7.5 days and gave no false alarm on a battery that was only ageing.

![Combined fault](figures/fig3_timeseries.png)
![Safety comparison](figures/fig4_safety.png)

## Limitations (read before reusing the numbers)

- **Perfect model match.** The estimator uses exactly the plant's OCV curve and parameters. This flatters the estimator, especially when the battery stays on the flat part of the curve.
- **Assumed OCV curve** (analytic fit with a typical LFP shape, `figures/fig2_ocv.png`), no hysteresis, no temperature effects.
- **Voltage-sensor bias is not handled.** With a 3 mV offset the augmented filter is worse than the standard one.
- The calibration charge in `ft` never triggered in these tests, so its value is untested.
- Synthetic load and PV, perfect forecasts, lumped pack, 3 seeds.

## Run

```
pip install -r requirements.txt
python ftsim.py ft 0.005 0.85 20     # one run: mode, bias (fraction of 1C), capacity ratio, days
python run_batches.py                # all scenarios, about 10 min on 2 cores
```

A paper on this work is in preparation.

Ghulam Hasnain · MIT licence
