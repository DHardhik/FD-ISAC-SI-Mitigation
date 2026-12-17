# Main_Codes: Python implementation of Liu et al. (JSAC 2023)

The system model, the penalty-based BCD algorithm (Algorithm 1), the baselines and the paper's figures.

| File | What it does |
|---|---|
| `i_config.py` | All simulation constants. Each one is tagged as given by the paper, derived, or assumed by us |
| `ii_channels.py` | Rician user and SI channels, radar echo channel, steering vectors |
| `iii_metrics.py` | Rates, SINRs, beampattern gains, residual SI |
| `iv_updates.py` | The closed-form BCD block updates |
| `v_algorithm.py` | Algorithm 1: runs the updates until the objective stops changing |
| `vi_sensing.py` | Echo simulation, range–velocity map and angle spectrum |
| `vii_baselines.py` | NSP, radar-only, communication-only and half-duplex designs |
| `experiments/` | One script per paper figure (2, 3, 4, 5, 7, 8, 9) and a calibration sweep |
| `tests/` | Checks of every closed-form update against numerical optimization |
| `results/` | Our figures (files ending in `_paper` use the paper's printed settings, the others our stable settings) |
| `ASSUMPTIONS.md` | Every value the paper does not give, and what we chose |

## Run

```bash
python -m pytest -q                      # tests
python run_all.py --mc 5                 # all figures, quick
python run_all.py --mc 100               # all figures as in results/ (about half an hour)
python run_all.py --mc 30 --preset stable
python experiments/exp_si_sweep.py --mc 100 --jobs 4    # one figure at a time also works
```

## Two settings (`--preset`)

- `paper` (default): Algorithm 1 exactly as printed, with penalty β = 1e-25. This β is beyond double precision, so the receive
  beam picks up round-off; the trends still match the paper.
- `stable`: the penalty acts on the normalized SI channel with β = 1e-6, solved exactly. This is the version the neural-network
  code compares against.
