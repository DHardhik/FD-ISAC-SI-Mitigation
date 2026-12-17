# Paper 5 implementation: choices of α, β and every assumed value

Team Sreenivas and Hardhik, IIIT Bangalore. Draft of 15 Nov 2026. Values are read from `i_config.py`, `v_algorithm.py` and `experiments/common.py`.
Paper = Liu, Aditya, Li, Clerckx, "Joint Transmit and Receive Beamforming Design in Full-Duplex ISAC", IEEE JSAC 41(9), 2023.

## A. Given by the paper (used as is)

N<sub>t</sub> = N<sub>r</sub> = 16, N<sub>u</sub> = N<sub>d</sub> = 2; f<sub>c</sub> = 2.4 GHz; bandwidth 20 MHz; P<sub>d</sub> = 20 dBm, P<sub>u</sub> = 10 dBm; noise −94 dBm;
path loss η(d) with exponent 2.2, d<sub>0</sub> = 1 m; target (45°, 7.5 m, 20 m/s), uplink user (−50°, 10 m), downlink user (−30°, 100 m); SI 10–60 dB above noise;
QPSK symbols; tolerance ε = 10⁻⁵; Monte Carlo 1000 runs (we use 100 for the sweeps).

## B. Not given by the paper: what we chose and why

| Item | Paper | What we use | Why / what it affects |
|---|---|---|---|
| Weights α₁…α₄ | only ϱ = α_com/α_rad, with α₁ = α₂ = α_com and α₃ = α₄ = α_rad. The individual values and the units of G<sub>t</sub>, G<sub>r</sub> are not stated | **Stable preset:** α₁ = α₂ = 1, α₃ = κ/(N<sub>t</sub>P<sub>d</sub>)/ϱ = 0.01/ϱ, α₄ = κ s<sub>w</sub>/(N<sub>r</sub> ϱ) with s<sub>w</sub> = P<sub>u</sub>σ<sub>max</sub>(H<sub>u</sub>)², κ = 16. **Paper-literal preset:** (ϱ, ϱ, 1, 1) on raw gains | Sets the balance between rates and radar gains, so it changes every curve level. Only the ratio ϱ is meaningful in the paper; we need the absolute scale because the penalty is not scale-free. κ = 16 makes each radar term range 0 to 16 for unit-power beamformers |
| ϱ = ∞ | communication only | Stable: (1, 1, 0, 0), the exact limit. Paper-literal: ϱ = 10⁶ as a stand-in (fixed 15 Nov 2026) | The earlier paper-literal code used (1, 1, 0, 0) while finite ϱ used (ϱ, ϱ, 1, 1): a different overall scale, so ϱ = ∞ was not the limit of the other curves (−148 dB vs −258 dB residual at 60 dB SI in a 30-trial test) |
| Penalty β | 10⁻²⁵ | **Stable:** β = 10⁻⁶ on the normalised SI channel G<sub>si</sub> = H<sub>si</sub>/√η<sub>si</sub> (so β<sub>eff</sub> = 10⁻⁶ η<sub>si</sub>), exact Sherman–Morrison solve. **Paper-literal:** 10⁻²⁵ with a dense `np.linalg.solve` | With 10⁻²⁵ the SI term is about 10²⁵ times larger than the rest, beyond float64: the receive beam is corrupted by round-off (Section 6 of the guide) |
| Meaning of "SI power" | not defined | Total SI per receive antenna is noise + si_dB when ‖p‖² = P<sub>d</sub> and p is unstructured: η<sub>si</sub> = σ² 10^(si/10)/P<sub>d</sub>. LoS direction 0° | Fixes the scale of H<sub>si</sub> |
| Rician factor K | not given | K = 10 (linear) for H<sub>u</sub>, H<sub>d</sub>, H<sub>si</sub>. LoS = a(θ<sub>rx</sub>) b<sup>H</sup>(θ<sub>tx</sub>) (the paper prints b<sup>T</sup>; with it the beam appears at −θ) | About 91% of channel power is LoS; the random part is 9% |
| Extra loss on user links | not given | 20 dB on H<sub>u</sub>, H<sub>d</sub> | Calibration: gives half-duplex ≈ 10 bits/s/Hz as in Fig. 7. Moves all rate levels |
| Echo strength | radar equation, RCS not given | −32 dB re noise per receive antenna for an unstructured p | From the paper's footnote 1 (SI/echo 134.15 dB, at most 80 dB after analog cancellation, digital SI up to 60 dB, so echo ≈ −20 dB when the beam points at the target). The radar equation with RCS 1 m² made the echo about +20 dB and the uplink receiver nulled the target |
| log base | log₂ in (20), ρ = 1/E | natural log in the surrogate (ρ = 1/E is exact only for ln) | Rates inside the BCD surrogate are in nats |
| Typos fixed | Eq. 30/32 omit ρ<sub>u</sub>; Eq. 42 has H<sub>d</sub>u<sub>d</sub>u<sub>d</sub><sup>H</sup>H<sub>d</sub><sup>H</sup> and "−α₃ Z<sub>t</sub> I" | ρ<sub>u</sub> included; H<sub>d</sub><sup>H</sup>u<sub>d</sub>u<sub>d</sub><sup>H</sup>H<sub>d</sub>, −α₃ Z<sub>t</sub> | Dimensional consistency |
| Algorithm details | Algorithm 1 | one random feasible start (‖p‖² = P<sub>d</sub>, ‖w‖ = 1, ‖ω<sub>u</sub>‖² = P<sub>u</sub>); max 100 iterations; 60 bisection steps; w normalised at the end (Eq. 44) | The loop is a local method: its result depends on the start (std of the objective across starts ≈ 0.5 to 0.7 in our NN test) |
| Monte Carlo | 1000 | 100 per point (sweeps), median plotted with a 25–75% band | Time. The paper does not say mean or median |

## C. The objective used to compare BCD with a neural network

F = ln(1+γ<sub>u</sub>) + ln(1+γ<sub>d</sub>) + G<sub>t</sub>/P<sub>d</sub> + G<sub>r</sub>, with ‖p‖² = P<sub>d</sub>, ‖w‖ = 1 and w<sup>H</sup>H<sub>si</sub>p = 0 enforced exactly (projection). Rates in nats; both radar terms range 0 to 16.
This is our definition of "the same problem" (the paper's (16) with α<sub>rad</sub> = 1 for unit-power beamformers).
Known caveat: BCD (as the paper defines it) treats w without a norm constraint inside the iterations, so the effective weight on G<sub>r</sub> depends on ‖w<sub>raw</sub>‖; BCD's own p with a re-optimised w scores about 1 nat higher than BCD's answer, so BCD is a heuristic for F, not an exact solver.
