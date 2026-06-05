# Stage4C Instrument Regime Interpretation

This report explains Stage4C instrument-level regimes from scaled feature drivers. It does not refit any model.

## Coverage

- Instruments interpreted: 22
- State driver rows: 2280
- Label audit rows: 279
- Model disagreement rows: 66
- Plots written: 22
- Primary timeline rows loaded: 70766
- State profile rows loaded: 129
- Selected model parameter groups loaded: 5

## Label Audit

- Confidence counts: {"high": 62, "low": 183, "medium": 34}
- Low-confidence state labels: 183
- Existing labels contradicted by top drivers: 67
- State labels downgraded by unstable profiles: 66

## Model Disagreement

- Primary/benchmark comparisons below 70% semantic agreement: 17

## Interpretation Policy

- Existing Stage4C labels are preserved as audit fields, not assumed to be final truth.
- Suggested labels are derived from each instrument's own top scaled feature drivers.
- Plots use neutral state names plus suggested semantic tags.
- Stage5 signal attribution remains the final gate for trading value.
