# Notebook Contract

These notebooks should be visualization and audit layers over script-generated artifacts:

1. `01_data_quality.ipynb`: contract universe, tradable panel, roll audit.
2. `02_regime_diagnostics.ipynb`: regime persistence, transition, state profile, stress overlay.
3. `03_signal_attribution.ipynb`: conditional sleeve IC/PnL and signal decay.
4. `04_backtest_comparison.ipynb`: E0-E4 performance, risk, margin, cost attribution.

Scripts own the reproducible data generation. Notebooks should not contain hidden model-selection logic.
