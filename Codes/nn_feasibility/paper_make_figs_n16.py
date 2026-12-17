"""Draws the paper's N = 16 beampattern and range-velocity figures (same channel as the stored results).
usage: python paper_make_figs_n16.py      -> Paper/figures/*.pdf"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
os.environ.setdefault("NN_NT", "16")
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nn_online as O
import nn_paperfigs as P
import paper_figs as PF
import w14_run as W
from vii_baselines import radar_only, complete_baseline
from vi_sensing import simulate_rx_stream, range_doppler_map, estimate_peak, to_velocity_positive

RES = os.path.join(HERE, "w14_results")
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Paper", "figures")
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.1, "pdf.fonttype": 42})
C_BCD, C_NN, C_RO, C_PEN = "#2e8b57", "#d62728", "#1f77b4", "#ff7f0e"
raw = np.load(os.path.join(RES, "N16_it1000_raw.npz"))
N = 16

# ---------------------------------------------------------------- rebuild the sweep's first channel and check it
sc0, ch0 = PF.paper_scene(200, 60, 1060)
sc = dict(sc0); sc["rho"] = torch.full((200,), 1.0, dtype=O.DT)
a = torch.load(os.path.join(HERE, "net_w14_N16.pt"), weights_only=False); net = O.Net(a["D"]); net.load_state_dict(a["state"]); net.eval()
old_feats = O.make_features
O.make_features = W.feats_nogsi
with torch.no_grad():
    X, b, vd, uu = O.make_features(ch0, sc); p, wr = net(X, b, vd, uu); w, _, _ = W.post(p, wr, ch0)
O.make_features = old_feats
dp = np.linalg.norm(p[0].numpy() - raw["pat_1_nn_p"]) / np.linalg.norm(raw["pat_1_nn_p"])
print(f"check: recomputed network beam vs stored, relative difference {dp:.1e}")
assert dp < 1e-5, "channel does not match the stored sweep"

# ---------------------------------------------------------------- Fig: beampatterns, rho = 1 and 100
th = np.linspace(-90, 90, 1801)
B = np.exp(1j * np.pi * np.arange(N)[None, :] * np.sin(np.deg2rad(th))[:, None])
fig, axs = plt.subplots(2, 2, figsize=(3.5, 2.9), sharex=True, sharey=True)
for j, key in enumerate(("1", "100")):
    for i, (nb, nn_, nr, user, lab) in enumerate((("bcd_p", "nn_p", "p", -30, "TX"), ("bcd_w", "nn_w", "w", -50, "RX"))):
        ax = axs[i, j]; r = np.abs(B.conj() @ raw[f"pat_radar_only_{nr}"]) ** 2; off = 10 * np.log10(r.max())
        dB = lambda v: 10 * np.log10(np.abs(B.conj() @ v) ** 2 + 1e-12) - off
        ax.plot(th, dB(raw[f"pat_radar_only_{nr}"]), color=C_RO, lw=0.8, label="Radar-only")
        ax.plot(th, dB(raw[f"pat_{key}_{nb}"]), "--", color=C_BCD, lw=1.2, label="BCD")
        ax.plot(th, dB(raw[f"pat_{key}_{nn_}"]), color=C_NN, lw=1.0, label="Proposed")
        ax.axvline(45, color="k", ls=":", lw=0.8); ax.axvline(user, color="0.4", ls="-.", lw=0.8)
        ax.set_ylim(-40, 3); ax.set_xticks([-90, -50, 0, 45, 90]); ax.set_title(f"{lab}, ϱ = {key}", fontsize=7.5, pad=2)
        if j == 0: ax.set_ylabel("Gain (dB)")
        if i == 1: ax.set_xlabel("Angle (deg)")
axs[0, 0].legend(loc="lower left", fontsize=5.5, handlelength=1.6, framealpha=0.9)
plt.tight_layout(pad=0.3, w_pad=0.4, h_pad=0.4); fig.savefig(os.path.join(OUT, "beampatterns_N16.pdf")); plt.close(fig)

# ---------------------------------------------------------------- Fig: range-velocity maps on the same channel, rho = 1
cfg = PF.cfg_for(sc0["ang"][0].numpy(), sc0["dist"][0].numpy()); c = PF.numpy_ch(ch0, 0)
wu_of = lambda p_, w_: P.mrt_mmse(c["Hu"], c["Hd"], p_, w_, cfg.Pu, cfg.sigma2_d)[0]
pen, _ = P.load_net(os.path.join(HERE, "net_v3_pen_mu1e3_long.pt"))          # penalty network, mu = 1e3, 8000 steps
si_dB = 10 * torch.log10(ch0["esi"] ** 2 * O.Pd / O.S2U)
pp, pw = P.design(pen, ch0, sc, "pen", (si_dB / 60)[:, None].float())
pp, pw = pp[0].numpy(), pw[0].numpy()
ro = complete_baseline(c, cfg, *radar_only(cfg))
designs = [("Radar-only", ro["p"], ro["w"], ro["wu"]),
           ("Penalty network", pp, pw, wu_of(pp, pw)),
           ("BCD", raw["pat_1_bcd_p"], raw["pat_1_bcd_w"], wu_of(raw["pat_1_bcd_p"], raw["pat_1_bcd_w"])),
           ("Proposed", raw["pat_1_nn_p"], raw["pat_1_nn_w"], wu_of(raw["pat_1_nn_p"], raw["pat_1_nn_w"]))]
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.45), sharey=True)
for ax, (name, p_, w_, wu_) in zip(axs, designs):
    s, sd = simulate_rx_stream(c, w_, p_, wu_, cfg, rng=np.random.default_rng(3))
    Pm, r_ax, v_ax = range_doppler_map(s, sd, cfg, n_range=10); r_hat, v_hat, _ = estimate_peak(Pm, r_ax, v_ax)
    Pv, v_pos = to_velocity_positive(Pm, v_ax, v_max=60.0)
    Z = 10 * np.log10(Pv + 1e-30); Z = Z - Z.max()
    im = ax.pcolormesh(r_ax, v_pos, Z, shading="nearest", cmap="viridis", vmin=-40, vmax=0, rasterized=True)
    ax.plot([r_hat], [v_hat], "s", ms=5, mfc="none", mec="w", mew=0.9); ax.grid(False)
    ax.set_title(f"{name}\npeak at {r_hat:.1f} m, {v_hat:.1f} m/s", fontsize=7, pad=2); ax.set_xlabel("Range (m)")
    print(f"{name}: peak {r_hat:.1f} m, {v_hat:.1f} m/s")
axs[0].set_ylabel("Velocity (m/s)")
cb = fig.colorbar(im, ax=axs, pad=0.01, fraction=0.02); cb.set_label("dB (rel. to peak)", fontsize=7); cb.ax.tick_params(labelsize=6)
fig.savefig(os.path.join(OUT, "range_velocity_N16.pdf"), bbox_inches="tight", pad_inches=0.02, dpi=300); plt.close(fig)
print("saved beampatterns_N16.pdf, range_velocity_N16.pdf")
