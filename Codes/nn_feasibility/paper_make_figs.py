"""Draws the paper's figures from the saved results (sum rate, trade-off, leftover SI, latency, N = 32/64/128).
usage: python paper_make_figs.py      -> Paper/figures/*.pdf"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "w14_results")
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "Paper", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.2, "lines.markersize": 3, "pdf.fonttype": 42})
C_BCD, C_NN, C_NSP, C_HD = "#2e8b57", "#d62728", "#6a3d8f", "#c98b66"
NS = (16, 32, 64, 128)


def load(N):
    d = json.load(open(os.path.join(RES, f"N{N}_it1000.json")))
    return d, np.load(os.path.join(RES, f"N{N}_it1000_raw.npz"))


def rx(k):
    return 1e5 if k == "inf" else float(k)


def rho_axis(ax, label=True):
    ax.set_xscale("log"); ax.set_xticks([0.01, 1, 100, 1e5]); ax.set_xticklabels(["0.01", "1", "100", "∞"])
    ax.minorticks_off()
    if label: ax.set_xlabel("Priority ϱ")


# 1. sum rate against rho, one panel per N (page width)
fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.85))
for ax, N in zip(axs, NS):
    d, _ = load(N); sw = d["sweep"]; si = "60"; keys = list(sw["BCD"].keys()); x = [rx(k) for k in keys]
    for m, c, ls, lab in (("BCD", C_BCD, "--", "BCD"), ("NN", C_NN, "-", "Proposed network")):
        y = np.array([sw[m][k][si]["sum_rate"] for k in keys]); e = np.array([sw[m][k][si]["sum_rate_ci95"] for k in keys])
        ax.plot(x, y, ls, color=c, marker="o", label=lab); ax.fill_between(x, y - e, y + e, color=c, alpha=0.2, lw=0)
    ax.axhline(sw["NSP"][si]["sum_rate"], color=C_NSP, ls=":", label="NSP")
    ax.axhline(sw["Half-duplex"][si]["sum_rate"], color=C_HD, ls="-.", label="Half-duplex")
    rho_axis(ax); ax.set_title(f"N = {N}", fontsize=8, pad=2)
axs[0].set_ylabel("Sum rate (bit/s/Hz)"); axs[0].legend(loc="lower right", handlelength=1.8)
plt.tight_layout(pad=0.3, w_pad=0.6); fig.savefig(os.path.join(OUT, "sumrate_vs_rho.pdf")); plt.close(fig)

# 1b. combined figure (page width): top row sum rate vs rho at 60 dB SI, bottom row sum rate vs SI power (si_sweep_N*.json), one column per N
from matplotlib.lines import Line2D
if all(os.path.exists(os.path.join(RES, f"si_sweep_N{N}.json")) for N in NS):
    RC = {"1": "#d81b60", "10": "#004d40", "100": "#1e88e5", "1000": "#5e35b1", "inf": "#f4511e"}
    RL = {"1": "1", "10": "10", "100": "100", "1000": "1000", "inf": "∞"}
    fig, axs = plt.subplots(2, 4, figsize=(7.16, 3.55))
    for j, N in enumerate(NS):
        d, _ = load(N); sw = d["sweep"]; keys = list(sw["BCD"].keys()); x = [rx(k) for k in keys]
        ax = axs[0, j]
        for m, c, ls in (("BCD", C_BCD, "--"), ("NN", C_NN, "-")):
            y = np.array([sw[m][k]["60"]["sum_rate"] for k in keys]); e = np.array([sw[m][k]["60"]["sum_rate_ci95"] for k in keys])
            ax.plot(x, y, ls, color=c, marker="o", ms=2.2); ax.fill_between(x, y - e, y + e, color=c, alpha=0.2, lw=0)
        ax.axhline(sw["NSP"]["60"]["sum_rate"], color=C_NSP, ls=":"); ax.axhline(sw["Half-duplex"]["60"]["sum_rate"], color=C_HD, ls="-.")
        rho_axis(ax); ax.set_title(f"N = {N}", fontsize=8, pad=2)
        s = json.load(open(os.path.join(RES, f"si_sweep_N{N}.json"))); ss = s["sweep"]; si = [str(v) for v in s["si_levels"]]; xs = s["si_levels"]
        ax = axs[1, j]
        for k in RC:
            ax.plot(xs, [ss["NN"][k][v]["sum_rate"] for v in si], "-", color=RC[k], marker="o", ms=2.2)
            ax.plot(xs, [ss["BCD"][k][v]["sum_rate"] for v in si], "--", color=RC[k], lw=0.9)
        ax.plot(xs, [ss["NSP"][v]["sum_rate"] for v in si], ":", color=C_NSP, marker="^", ms=2.2)
        ax.plot(xs, [ss["Half-duplex"][v]["sum_rate"] for v in si], "-.", color=C_HD, marker="d", ms=2.2)
        ax.set_xticks([20, 30, 40, 50, 60]); ax.set_xlabel("SI power (dB)")
    axs[0, 0].set_ylabel("Sum rate (bit/s/Hz)"); axs[1, 0].set_ylabel("Sum rate (bit/s/Hz)")
    h1 = [Line2D([], [], color=C_NN, marker="o", ms=2.5, label="Proposed (vs ϱ)"), Line2D([], [], color=C_BCD, ls="--", marker="o", ms=2.5, label="BCD [1] (vs ϱ)"),
          Line2D([], [], color=C_NSP, ls=":", marker="^", ms=2.5, label="NSP"), Line2D([], [], color=C_HD, ls="-.", marker="d", ms=2.5, label="Half-duplex")]
    h2 = [Line2D([], [], color=RC[k], lw=1.6, label=f"ϱ = {RL[k]}") for k in RC] + \
         [Line2D([], [], color="0.3", ls="-", label="solid: Proposed"), Line2D([], [], color="0.3", ls="--", label="dashed: BCD [1]")]
    fig.legend(handles=h1, loc="upper center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.legend(handles=h2, loc="center", ncol=7, fontsize=6.5, frameon=False, bbox_to_anchor=(0.53, 0.452))
    fig.subplots_adjust(left=0.075, right=0.995, top=0.9, bottom=0.11, wspace=0.3, hspace=0.78)
    fig.savefig(os.path.join(OUT, "sumrate_all_N.pdf")); plt.close(fig)

# 1c. N = 16 alone (column width): sum rate vs rho, and sum rate vs SI power, each with its own legend
RC = {"1": "#d81b60", "10": "#004d40", "100": "#1e88e5", "1000": "#5e35b1", "inf": "#f4511e"}
RL = {"1": "1", "10": "10", "100": "100", "1000": "1000", "inf": "∞"}
d, _ = load(16); sw = d["sweep"]; keys = list(sw["BCD"].keys()); x = [rx(k) for k in keys]
fig, ax = plt.subplots(figsize=(3.5, 2.1))
for m, c, ls, lab in (("NN", C_NN, "-", "Proposed network"), ("BCD", C_BCD, "--", "BCD")):
    y = np.array([sw[m][k]["60"]["sum_rate"] for k in keys]); e = np.array([sw[m][k]["60"]["sum_rate_ci95"] for k in keys])
    ax.plot(x, y, ls, color=c, marker="o", label=lab); ax.fill_between(x, y - e, y + e, color=c, alpha=0.2, lw=0)
ax.axhline(sw["NSP"]["60"]["sum_rate"], color=C_NSP, ls=":", label="NSP")
ax.axhline(sw["Half-duplex"]["60"]["sum_rate"], color=C_HD, ls="-.", label="Half-duplex")
rho_axis(ax); ax.set_ylabel("Average sum rate (bit/s/Hz)"); ax.legend(loc="lower right", handlelength=2.2)
plt.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "sumrate_rho_N16.pdf")); plt.close(fig)


def si_panel(ax, N, ms=3):
    s = json.load(open(os.path.join(RES, f"si_sweep_N{N}.json"))); ss = s["sweep"]; si = [str(v) for v in s["si_levels"]]; xs = s["si_levels"]
    for k in RC:
        ax.plot(xs, [ss["NN"][k][v]["sum_rate"] for v in si], "-", color=RC[k], marker="o", ms=ms)
        ax.plot(xs, [ss["BCD"][k][v]["sum_rate"] for v in si], "--", color=RC[k], marker="s", ms=ms * 0.8, mfc="none", lw=0.9)
    ax.plot(xs, [ss["NSP"][v]["sum_rate"] for v in si], ":", color=C_NSP, marker="^", ms=ms)
    ax.plot(xs, [ss["Half-duplex"][v]["sum_rate"] for v in si], "-.", color=C_HD, marker="d", ms=ms)
    ax.set_xticks([20, 30, 40, 50, 60]); ax.set_xlabel("SI power (dB)")


from matplotlib.lines import Line2D
H_SI = [Line2D([], [], color=RC[k], lw=1.6, label=f"ϱ = {RL[k]}") for k in RC] + \
       [Line2D([], [], color="0.3", ls="-", marker="o", ms=3, label="Proposed (solid)"), Line2D([], [], color="0.3", ls="--", marker="s", mfc="none", ms=2.5, label="BCD (dashed)"),
        Line2D([], [], color=C_NSP, ls=":", marker="^", ms=3, label="NSP"), Line2D([], [], color=C_HD, ls="-.", marker="d", ms=3, label="Half-duplex")]
fig, ax = plt.subplots(figsize=(3.5, 2.75))
si_panel(ax, 16); ax.set_ylabel("Average sum rate (bit/s/Hz)")
fig.legend(handles=H_SI, loc="upper center", ncol=3, fontsize=6.5, frameon=False, handlelength=2.6, columnspacing=1.2)
fig.subplots_adjust(left=0.13, right=0.98, top=0.76, bottom=0.15)
fig.savefig(os.path.join(OUT, "sumrate_si_N16.pdf")); plt.close(fig)

# 1d. N = 32, 64, 128 together (page width): top row vs rho, bottom row vs SI power
fig, axs = plt.subplots(2, 3, figsize=(7.16, 3.0))
for j, N in enumerate((32, 64, 128)):
    d, _ = load(N); sw = d["sweep"]; keys = list(sw["BCD"].keys()); x = [rx(k) for k in keys]
    ax = axs[0, j]
    for m, c, ls in (("NN", C_NN, "-"), ("BCD", C_BCD, "--")):
        y = np.array([sw[m][k]["60"]["sum_rate"] for k in keys]); e = np.array([sw[m][k]["60"]["sum_rate_ci95"] for k in keys])
        ax.plot(x, y, ls, color=c, marker="o", ms=2.5); ax.fill_between(x, y - e, y + e, color=c, alpha=0.2, lw=0)
    ax.axhline(sw["NSP"]["60"]["sum_rate"], color=C_NSP, ls=":"); ax.axhline(sw["Half-duplex"]["60"]["sum_rate"], color=C_HD, ls="-.")
    rho_axis(ax); ax.set_title(f"({'abc'[j]}) N = {N}, against ϱ (SI 60 dB)", fontsize=7.5, pad=2)
    ax = axs[1, j]; si_panel(ax, N, ms=2.5); ax.set_title(f"({'def'[j]}) N = {N}, against SI power", fontsize=7.5, pad=2)
axs[0, 0].set_ylabel("Avg. sum rate (bit/s/Hz)"); axs[1, 0].set_ylabel("Avg. sum rate (bit/s/Hz)")
h1 = [Line2D([], [], color=C_NN, marker="o", ms=2.5, label="Proposed network"), Line2D([], [], color=C_BCD, ls="--", marker="o", ms=2.5, label="BCD"),
      Line2D([], [], color=C_NSP, ls=":", label="NSP"), Line2D([], [], color=C_HD, ls="-.", label="Half-duplex")]
fig.legend(handles=h1, loc="upper center", ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.legend(handles=H_SI, loc="center", ncol=9, fontsize=6, frameon=False, bbox_to_anchor=(0.53, 0.445), handlelength=2.0, columnspacing=0.8)
fig.subplots_adjust(left=0.07, right=0.995, top=0.89, bottom=0.12, wspace=0.22, hspace=1.0)
fig.savefig(os.path.join(OUT, "sumrate_N32_64_128.pdf")); plt.close(fig)

# 1e. rate-sensing trade-off, N = 16 (review_N16.json from w15_review.py): sum rate vs sensing gain, traced over rho
rv = os.path.join(RES, "review_N16.json")
if os.path.exists(rv):
    A = json.load(open(rv))["A"]; ks = list(A.keys())
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    sty = {"NN": (C_NN, "-", "o", "Proposed network"), "BCD": (C_BCD, "--", "s", "BCD (one start)"), "BCD-MS": ("#7fbf7b", ":", "D", "BCD-MS (best of 5 starts)"),
           "PGA": ("0.35", "-.", "x", "PGA (no network)")}
    for m, (c, ls, mk, lab) in sty.items():
        g = [50 * (A[k][m]["gt"]["mean"] + A[k][m]["gr"]["mean"]) for k in ks]; s = [A[k][m]["sr"]["mean"] for k in ks]
        ax.plot(g, s, ls, color=c, marker=mk, ms=3.2, mfc="none" if m != "NN" else c, label=lab, lw=1.1)
    gN = 50 * (A[ks[0]]["NSP"]["gt"]["mean"] + A[ks[0]]["NSP"]["gr"]["mean"]); ax.plot([gN], [A[ks[0]]["NSP"]["sr"]["mean"]], "^", color=C_NSP, ms=5, label="NSP")
    for k, dx, dy in (("0.01", -32, -1), ("1", -24, -3), ("10", 4, 2), ("inf", 4, -7)):
        if k in A:
            ax.annotate("ϱ = ∞" if k == "inf" else f"ϱ = {k}", (50 * (A[k]["NN"]["gt"]["mean"] + A[k]["NN"]["gr"]["mean"]), A[k]["NN"]["sr"]["mean"]),
                        textcoords="offset points", xytext=(dx, dy), fontsize=6, color=C_NN)
    ax.set_xlim(-2, 103); ax.set_xlabel("Sensing gain towards the target (% of maximum)"); ax.set_ylabel("Average sum rate (bit/s/Hz)")
    ax.legend(loc="lower left", fontsize=6, handlelength=2.2)
    plt.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "tradeoff_N16.pdf")); plt.close(fig)

# 2. where the power goes, N = 16 (column width): TX and RX
d, _ = load(16); sw = d["sweep"]; keys = list(sw["BCD"].keys()); x = [rx(k) for k in keys]
fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True)
for ax, (ct, cu, lt, lu, ttl) in zip(axs, (("tx_target", "tx_dl", "target", "DL user", "Transmit beam p"), ("rx_target", "rx_ul", "target", "UL user", "Receive beam w"))):
    for m, ls, mk in (("BCD", "--", "s"), ("NN", "-", "o")):
        ax.plot(x, [100 * sw[m][k]["60"][ct] for k in keys], ls, color="#1f4e9c", marker=mk, label=f"{'BCD' if m == 'BCD' else 'Proposed'}: {lt}")
        ax.plot(x, [100 * sw[m][k]["60"][cu] for k in keys], ls, color="#e07b00", marker=mk, label=f"{'BCD' if m == 'BCD' else 'Proposed'}: {lu}")
    rho_axis(ax); ax.set_title(ttl, fontsize=8, pad=2); ax.set_ylim(-3, 103)
    ax.legend(loc="center left", fontsize=5.5, handlelength=1.6)
axs[0].set_ylabel("Normalized beam gain (%)")
plt.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(os.path.join(OUT, "power_share_N16.pdf")); plt.close(fig)

# 3. leftover SI per test scenario (CDF), N = 16 and 128 (column width)
fig, ax = plt.subplots(figsize=(3.5, 1.9))
cols = {16: "#1b9e77", 128: "#e7298a"}
for N in (16, 128):
    _, r = load(N)
    for k, ls, lab in (("NN (float64)", "-", "NN, double precision"), ("NN (float32 projection)", ":", "NN, single precision"), ("BCD", "--", "BCD")):
        v = np.sort(np.maximum(r["leak_noise_" + k], -300)); ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=cols[N], label=f"N={N}, {lab}")
ax.axvline(0, color="k", lw=0.8); ax.text(-32, 0.4, "noise\nfloor", fontsize=6.5)
ax.set_xlim(-305, 10); ax.set_xlabel(r"Leftover SI $|\mathbf{w}^H\mathbf{H}_{\mathrm{si}}\mathbf{p}|^2$ relative to noise (dB)"); ax.set_ylabel("CDF over test scenarios")
ax.legend(loc="center left", fontsize=5.5, handlelength=1.8)
plt.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "si_leak_cdf.pdf")); plt.close(fig)

# 4. latency against N (column width)
L = {N: load(N)[0]["latency"] for N in NS}
fig, ax = plt.subplots(figsize=(3.5, 2.0))
ax.plot(NS, [L[N]["bcd_rho100_mean_ms"] for N in NS], "s-", color=C_BCD, label="BCD, ϱ = 100")
ax.plot(NS, [L[N]["bcd_mean_ms"] for N in NS], "s--", color=C_BCD, alpha=0.7, label="BCD, ϱ = 1")
ax.plot(NS, [L[N]["nn_seq_ms"]["total"] for N in NS], "o-", color=C_NN, label="Proposed, one scenario (end to end)")
ax.plot(NS, [L[N]["nn_batch"]["256"]["per_scenario_ms"] for N in NS], "^-", color="#1f4e9c", label="Proposed, batch of 256 (per scenario)")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
ax.set_xlabel("Number of antennas N = Nt = Nr"); ax.set_ylabel("Time per scenario (ms)"); ax.legend(fontsize=6, loc="center right")
plt.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "latency.pdf")); plt.close(fig)
# 3b. leftover SI per test scenario (CDF), N = 16 only (column width)
fig, ax = plt.subplots(figsize=(3.5, 1.8))
_, r = load(16)
for k, ls, c, lab in (("NN (float64)", "-", C_NN, "Proposed, double precision"), ("NN (float32 projection)", ":", "#1f4e9c", "Proposed, single precision"), ("BCD", "--", C_BCD, "BCD (converged)")):
    v = np.sort(np.maximum(r["leak_noise_" + k], -300)); ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=c, label=lab)
ax.axvline(0, color="k", lw=0.8); ax.text(-30, 0.45, "noise\nlevel", fontsize=6.5)
ax.set_xlim(-305, 10); ax.set_xlabel("Leftover SI relative to noise (dB)"); ax.set_ylabel("CDF over scenarios")
ax.legend(loc="center left", fontsize=6, handlelength=2.2)
plt.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "si_leak_N16.pdf")); plt.close(fig)
# 5. page-width combinations used by the paper (saves space): N = 16 sum-rate results, and leftover SI + computation time
if os.path.exists(rv):
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.45))
    ax = axs[0]; d, _ = load(16); sw = d["sweep"]; keys = list(sw["BCD"].keys()); x = [rx(k) for k in keys]
    for m, c, ls, lab in (("NN", C_NN, "-", "Proposed network"), ("BCD", C_BCD, "--", "BCD (one start)")):
        y = np.array([sw[m][k]["60"]["sum_rate"] for k in keys]); e = np.array([sw[m][k]["60"]["sum_rate_ci95"] for k in keys])
        ax.plot(x, y, ls, color=c, marker="o", ms=2.5, label=lab); ax.fill_between(x, y - e, y + e, color=c, alpha=0.2, lw=0)
    ax.axhline(sw["NSP"]["60"]["sum_rate"], color=C_NSP, ls=":", label="NSP"); ax.axhline(sw["Half-duplex"]["60"]["sum_rate"], color=C_HD, ls="-.", label="Half-duplex")
    rho_axis(ax); ax.set_ylabel("Average sum rate (bit/s/Hz)"); ax.legend(loc="lower right", fontsize=5.8, handlelength=2.0)
    ax.set_title("(a) against the priority ϱ (SI 60 dB)", fontsize=7.5, pad=2)
    ax = axs[1]; A = json.load(open(rv))["A"]; ks = list(A.keys())
    for m, (c, ls, mk, lab) in sty.items():
        g = [50 * (A[k][m]["gt"]["mean"] + A[k][m]["gr"]["mean"]) for k in ks]; s = [A[k][m]["sr"]["mean"] for k in ks]
        ax.plot(g, s, ls, color=c, marker=mk, ms=2.8, mfc="none" if m != "NN" else c, label=lab, lw=1.0)
    ax.plot([gN], [A[ks[0]]["NSP"]["sr"]["mean"]], "^", color=C_NSP, ms=4.5, label="NSP")
    for k, dx, dy in (("0.01", -30, -1), ("1", -22, -3), ("10", 4, 2), ("inf", 4, -7)):
        ax.annotate("ϱ = ∞" if k == "inf" else f"ϱ = {k}", (50 * (A[k]["NN"]["gt"]["mean"] + A[k]["NN"]["gr"]["mean"]), A[k]["NN"]["sr"]["mean"]),
                    textcoords="offset points", xytext=(dx, dy), fontsize=5.8, color=C_NN)
    ax.set_xlim(-2, 103); ax.set_xlabel("Sensing gain towards target (% of max.)"); ax.legend(loc="lower left", fontsize=5.6, handlelength=2.0)
    ax.set_title("(b) rate-sensing trade-off (SI 60 dB)", fontsize=7.5, pad=2)
    ax = axs[2]; si_panel(ax, 16, ms=2.5)
    ax.legend(handles=H_SI, loc="center", ncol=2, fontsize=5.4, handlelength=2.2, columnspacing=0.8, framealpha=0.9, bbox_to_anchor=(0.5, 0.5))
    ax.set_title("(c) against the SI power", fontsize=7.5, pad=2)
    plt.tight_layout(pad=0.3, w_pad=0.5); fig.savefig(os.path.join(OUT, "sumrate_N16_all.pdf")); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.16, 1.75))
ax = axs[0]; _, r = load(16)
for k, ls, c, lab in (("NN (float64)", "-", C_NN, "Proposed, double precision"), ("NN (float32 projection)", ":", "#1f4e9c", "Proposed, single precision"), ("BCD", "--", C_BCD, "BCD (converged)")):
    v = np.sort(np.maximum(r["leak_noise_" + k], -300)); ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=c, label=lab)
ax.axvline(0, color="k", lw=0.8); ax.text(-40, 0.45, "noise\nlevel", fontsize=6.5)
ax.set_xlim(-305, 10); ax.set_xlabel("Leftover SI relative to noise (dB)"); ax.set_ylabel("CDF over scenarios"); ax.legend(loc="center left", fontsize=6, handlelength=2.2)
ax.set_title("(a) leftover SI, N = 16, 500 random scenarios", fontsize=7.5, pad=2)
ax = axs[1]
ax.plot(NS, [L[N]["bcd_rho100_mean_ms"] for N in NS], "s-", color=C_BCD, label="BCD, ϱ = 100")
ax.plot(NS, [L[N]["bcd_mean_ms"] for N in NS], "s--", color=C_BCD, alpha=0.7, label="BCD, ϱ = 1")
ax.plot(NS, [L[N]["nn_seq_ms"]["total"] for N in NS], "o-", color=C_NN, label="Proposed, one scenario (end to end)")
ax.plot(NS, [L[N]["nn_batch"]["256"]["per_scenario_ms"] for N in NS], "^-", color="#1f4e9c", label="Proposed, batch of 256 (per scenario)")
ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS]); ax.minorticks_off()
ax.set_xlabel("Number of antennas N = Nt = Nr"); ax.set_ylabel("Time per scenario (ms)"); ax.legend(fontsize=5.8, loc="center right")
ax.set_title("(b) time to design the beams, one CPU core", fontsize=7.5, pad=2)
plt.tight_layout(pad=0.3, w_pad=1.0); fig.savefig(os.path.join(OUT, "leak_latency.pdf")); plt.close(fig)
print("saved to", OUT, os.listdir(OUT))
