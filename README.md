# Learning the Joint Transmit–Receive Beamformers of Full-Duplex ISAC

Project Elective, IIIT Bangalore. R. Sreenivasa Raju, Hardhik Dhavala. Supervisor: Prof. Amrita Mishra.

A full-duplex base station transmits and receives at the same time. It serves an uplink user and a downlink user and senses a
target, but its own transmission leaks into its receiver (self-interference, SI). Liu *et al.* (IEEE JSAC 2023) design the
transmit and receive beams with an iterative BCD algorithm. We do two things:

1. **Reproduce the BCD method in Python** (`Codes/Main_Codes`).
2. **Replace BCD with a neural network** that outputs both beams in one forward pass. The network is trained without labels and
   enforces the SI null exactly with a projection (`Codes/nn_feasibility`).

With 16 antennas the network comes within about 0.5% of projected gradient ascent on the same objective and scores higher than
our BCD on average. It takes about 1 ms per design, 86–4000× faster than our BCD. The full story is in `Paper/` and `Report/`.

## Folder layout

| Folder | What is inside |
|---|---|
| `Codes/Main_Codes/` | Our implementation of the paper's system model, BCD algorithm, baselines and figures |
| `Codes/nn_feasibility/` | The neural network, trained networks (`*.pt`), every experiment in our paper and the saved results (`w14_results/`) |
| `Paper/` | Our paper draft (PDF) |
| `Report/` | Weekly project report (PDF) |
| `Presentations/` | Slides from the meetings (PDF) |

## Setup

Python 3.11 (tested), CPU only. No GPU is needed.

```bash
pip install -r requirements.txt
```

## Quick checks (a few minutes)

```bash
cd Codes/Main_Codes && python -m pytest -q          # BCD update equations
cd ../nn_feasibility && python test_nn_online.py    # network code matches the numpy model
```

## Reproduce the results

The array size is set with the environment variable `NN_NT` (16, 32, 64 or 128).
On Windows PowerShell write `$env:NN_NT="16"; python ...` instead of `NN_NT=16 python ...`.

**Paper figures from the saved results** (seconds; writes `Paper/figures/*.pdf`):

```bash
cd Codes/nn_feasibility
python paper_make_figs.py
python paper_make_figs_n16.py
```

**Rerun the experiments** (the trained networks are included, so nothing is retrained unless you pass `--retrain`):

```bash
cd Codes/nn_feasibility
export W14_MAXIT=1000 NN_MAXIT=1000                  # let BCD converge, as in the paper
NN_NT=16 python w14_run.py 4000 500 200 60           # quality, leftover SI, latency, sum rate vs rho   (~5 min)
NN_NT=16 python w14_si_sweep.py 200                  # sum rate vs SI power
NN_NT=16 python w15_review.py 200 500                # Table I: network vs BCD, BCD-MS, BCD-warm, PGA, NSP   (~7 min)
NN_NT=16 python w15_detect.py 100                    # target detection over 100 channels
NN_NT=16 python w15_seeds.py                         # three more training seeds (trains 3 networks)
python w14_plots.py                                  # figures and tables in w14_results/
```

For N = 32, 64 and 128 use `w14_run.py 4000 500 100 60` (50 channels for 128). BCD gets slow at N = 128 (seconds per solve),
so those runs take from tens of minutes to about an hour on a laptop.

**Reproduce the original paper's figures with BCD only:**

```bash
cd Codes/Main_Codes
python run_all.py --mc 5             # quick test
python run_all.py --mc 100           # figures as in results/ (about half an hour)
```

## What to keep in mind

- Channels are synthetic (Rician), the channel state is known perfectly, the target angle is known, and the target is at 7.5 m.
- The objective F is our own normalization of the paper's weighted objective (see `Codes/Main_Codes/ASSUMPTIONS.md` for every
  value the paper does not give).
- Our BCD is plain Python/NumPy; an optimized version would be faster, but the network would still be much faster.
- The original paper's PDF is not included (copyright). It is: Z. Liu, S. Aditya, H. Li, B. Clerckx, "Joint Transmit and Receive
  Beamforming Design in Full-Duplex Integrated Sensing and Communications," IEEE JSAC, vol. 41, no. 9, pp. 2907–2919, 2023.
