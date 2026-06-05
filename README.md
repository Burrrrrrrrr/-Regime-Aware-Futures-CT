# Regime-Aware Futures CTA

This project implements the engineering skeleton for:

`Regime-Aware Futures CTA Strategy with Dynamic Risk-Constrained Portfolio Optimization`

The design follows `Regime_Aware_Futures_CTA_Proposal.docx` and splits the research into four layers:

1. Regime layer: environment regime probabilities and stress overlay.
2. Stage A: dynamic signal sleeve allocation and alpha confidence.
3. Stage B: regime-conditioned futures portfolio optimizer.
4. Backtest, attribution, robustness checks, and final reporting.

## Pipeline

| Stage | Script | Purpose |
|---|---|---|
| Stage0 | `scripts/build_stage0_contract_master.py` | Product master, concrete contract master, fee/margin/risk rule snapshots, calendar/session metadata, roll eligibility audit. |
| Stage1 | `scripts/build_stage1_tradable_futures_panel.py` | AkShare daily futures data, tradable active-contract panel, research continuous panel, roll calendar, data quality report. |
| Stage2 | `scripts/build_stage2_signal_sleeves.py` | Trend, carry, basis, reversal, volume/OI, liquidity signals. |
| Stage3 | `scripts/build_stage3_regime_features.py` | Regime feature panel for environment and stress heads. |
| Stage4 | `scripts/build_stage4_regime_models.py` | Environment regime model and stress overlay probabilities. |
| Stage4B | `scripts/build_stage4b_sector_regime.py` | Stabilized sector-level environment and stress regime probabilities. |
| Stage4C | `scripts/build_stage4c_instrument_regime.py` | Instrument-level environment and stress regime probabilities. |
| Stage4C Interpretation | `scripts/build_stage4c_regime_interpretation.py` | Instrument-level regime driver interpretation, label audit, and plots. |
| Stage5 | `scripts/build_stage5_signal_attribution.py` | Conditional signal performance by regime. |
| Stage6 | `scripts/build_stage6_dynamic_signal_allocation.py` | Regime-aware signal sleeve weights and alpha signal. |
| Stage7 | `scripts/build_stage7_risk_model.py` | Rolling covariance, stress covariance, margin/cost risk inputs. |
| Stage8 | `scripts/build_stage8_optimizer_backtest.py` | Dynamic optimizer, target contracts, trade ledger, PnL. |
| Stage9 | `scripts/build_stage9_ablation_robustness.py` | E0-E4 comparisons, ablations, robustness, statistical tests. |
| Stage10 | `scripts/build_stage10_report.py` | Delivery manifest and report outline. |

Run a dry run:

```bash
cd /home/ljgao/ljgao_code/CTA
python3 scripts/run_pipeline.py --dry-run
```

Run stages once data builders are implemented:

```bash
python3 scripts/run_pipeline.py --from-stage stage0 --to-stage stage10
```

Run Stage0 only:

```bash
python3 scripts/build_stage0_contract_master.py
```

Stage0 uses AkShare when it is installed and writes raw snapshots under `data_raw/stage0/<as_of_date>/`.
Official exchange URLs are recorded in `outputs/stage0_contract_master/data_source_registry.csv` as authority references.
When AkShare is unavailable or an interface fails, Stage0 still writes complete schemas plus `raw_source_audit.csv` so the missing source is explicit.
DCE `futures_contract_info_dce` is treated as a fragile free source; when it fails, Stage0 generates DCE contract rows from official product-month rules and the trading calendar, with `source_status=generated_pending_dce_contract_info`.

Run Stage1 daily panel:

```bash
PYTHONPATH=/tmp/cta_stage0_deps:src python3 scripts/build_stage1_tradable_futures_panel.py
```

The default Stage1 research window starts at `2016-01-01`. For a quick smoke run:

```bash
CTA_STAGE1_START_DATE=2026-05-01 CTA_STAGE1_END_DATE=2026-06-02 PYTHONPATH=/tmp/cta_stage0_deps:src python3 scripts/build_stage1_tradable_futures_panel.py
```

Stage1 uses `akshare.get_futures_daily` and Stage0 metadata. Active/next contracts for trade date `t` are selected from the prior available trade date's volume/open-interest ranking when available. The current free AkShare DCE endpoint is audited explicitly when it fails, and DCE instruments remain flagged in `data_quality_report.csv` until a DCE fallback source is connected.
Long Stage1 pulls are chunked by year, reuse raw snapshots, and retry failed yearly chunks in smaller quarterly chunks.

Stage2 builds a long candidate signal panel at `sleeve -> signal_name -> raw_signal`
granularity. Trend, carry/term-structure, basis proxy, reversal, volume/OI, and
liquidity stress sleeves each emit multiple candidate signals for later IC,
regime-conditional significance, turnover, and cost-adjusted analysis. Stage2
also emits `instrument_state` candidates for regime modeling, including
single-instrument volatility, trend efficiency, choppiness, drawdown pressure,
high-low range volatility, margin rate, volume/open-interest percentiles, and
near-limit flags. `signal_metadata.csv` records intended usage, valid scopes,
source columns, as-of policy, aggregation hints, and whether carry/basis fields
are futures-curve proxies rather than true spot basis.

Stage3 aggregates Stage1 market panels and Stage2 candidate signals into
`regime_feature_panel.parquet`. The panel is multi-scope:

- `scope=global`: universe-level market and stress features.
- `scope=sector`: sector-level signal aggregates and sector market context.
- `scope=instrument`: single-instrument regime candidates sourced from Stage2.

Each row includes `sector`, `instrument`, `source_stage`, `source_signal_name`,
and `asof_date`, so Stage4 can separately build global, sector, and instrument
regime models without losing lineage. All features are `t` as-of and intended
for filtered `t+1` execution decisions.

Run Stage4 regime models:

```bash
python3 scripts/build_stage4_regime_models.py
```

Stage4 implements the CTA daily upgrade of the regime workflow:
GARCH shock extraction, residualisation, robust scaling, expanding OOS refits,
and filtered probabilities only. The environment primary model is a Student-t
HMM with a Student-t mixture benchmark. The stress primary model is rolling
Wasserstein distribution distance, with stress T-HMM and Student-t mixture
benchmarks. Outputs are written under `outputs/stage4_regime_models/`,
including probability panels, timelines, state profiles, transition matrix,
model selection report, GARCH diagnostics, scaling diagnostics, and an OOS
audit table.

Run sector and instrument regime models:

```bash
python3 scripts/build_stage4b_sector_regime.py
python3 scripts/build_stage4c_instrument_regime.py
MPLCONFIGDIR=/tmp/matplotlib python3 scripts/build_stage4c_regime_interpretation.py
```

Stage4B and Stage4C consume the Stage3 `scope=sector` and `scope=instrument`
feature rows. Each sector or instrument is fitted independently with expanding
yearly OOS refits and filtered probabilities only. The preprocessing protocol
matches Stage4A: GARCH shock extraction, entity-aware residualisation, and
robust scaling. Stage4B sector and Stage4C instrument environment regimes use
a stabilized Student-t HMM primary with dynamic state count, adaptive
persistence gates, slow-feature selection, and hysteresis/min-dwell timeline
stabilization. Stage4B uses slower sector-level persistence targets than
Stage4C because sector environments are intended to be higher-level market
context. The Student-t mixture remains a benchmark. The stress primary model
is rolling Wasserstein distance with stress T-HMM and Student-t mixture
benchmarks.
Outputs are written under `outputs/stage4b_sector_regime/` and
`outputs/stage4c_instrument_regime/`. Stage4B and Stage4C also write
environment stability diagnostics, feature-role audit, raw timeline, and
v1-v2 comparison artifacts. Stage4C writes post-processing interpretation
artifacts under
`outputs/stage4c_instrument_regime/interpretation/`.

Run tests without loading global pytest plugins:

```bash
python3 scripts/run_tests.py
```

The wrapper sets `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` so unrelated environment plugins such as `mcp_eval` cannot require optional packages like `anthropic` before project tests start.

## Design Lineage

- `regime_v5`: stage-based pipeline, output registry, validation discipline.
- `regime_v3`: signal-response mapping and conditional signal attribution.
- `regime_v6`: two-head regime design, soft exposure weighting, warning diagnostics.
- `Regime_project`: HMM/JM model family, rolling OOS, validation/test separation.

## Current State

Stage0 through Stage4C and Stage4C interpretation are implemented and have
been run on the current daily research panel. Stage5 onward still provides
stable file contracts and will be filled once regime-conditioned signal
attribution and portfolio construction are connected.
