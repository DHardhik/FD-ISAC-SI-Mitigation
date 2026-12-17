"""Figure: one channel at rho = 100, N = 16; BCD stopped at 100 iterations vs converged BCD vs the network.
usage: python w14_fig_cap16.py      -> w14_results/fig_cap_correction_N16.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w14_results")
r100, r1k = np.load(os.path.join(OUTD, "N16_raw.npz")), np.load(os.path.join(OUTD, "N16_it1000_raw.npz"))
N = 16; th = np.linspace(-90, 90, 1801)
B = np.exp(1j * np.pi * np.arange(N)[None, :] * np.sin(np.deg2rad(th))[:, None])
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, (v, ttl, user) in zip(axs, (("p", "Transmit beampattern |b(θ)ᴴp|², ϱ = 100", -30), ("w", "Receive beampattern |wᴴa(θ)|², ϱ = 100", -50))):
    ref = r1k[f"pat_radar_only_{v}"]; off = 10 * np.log10((np.abs(B.conj() @ ref) ** 2).max())
    g = lambda x: 10 * np.log10(np.abs(B.conj() @ x) ** 2 + 1e-12) - off
    ax.plot(th, g(ref), color="#1f77b4", lw=1, label="Radar-only")
    ax.plot(th, g(r100[f"pat_100_bcd_{v}"]), ":", color="#2e8b57", lw=1.8, label="BCD stopped at 100 iterations")
    ax.plot(th, g(r1k[f"pat_100_bcd_{v}"]), "--", color="#2e8b57", lw=1.6, label="BCD converged")
    ax.plot(th, g(r1k[f"pat_100_nn_{v}"]), color="#d62728", lw=1.3, label="Neural network")
    ax.axvline(45, color="k", ls="--", lw=.8); ax.axvline(user, color="tab:red", ls="-.", lw=.8)
    ax.text(46, 2, "target", fontsize=8); ax.text(user + 1, 2, "DL user" if v == "p" else "UL user", fontsize=8)
    ax.set_ylim(-40, 5); ax.grid(alpha=.3); ax.set_title(ttl, fontsize=10); ax.set_xlabel("Azimuth [deg]")
axs[0].set_ylabel("dB rel. to radar-only peak"); axs[0].legend(fontsize=8, loc="lower left")
plt.tight_layout(); fig.savefig(os.path.join(OUTD, "fig_cap_correction_N16.png"), dpi=170); plt.close(fig)
print("saved fig_cap_correction_N16.png")
