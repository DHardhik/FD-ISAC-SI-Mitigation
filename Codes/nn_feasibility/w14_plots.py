"""Figures and tables from the w14_run.py results.
usage: python w14_plots.py      -> w14_results/*.png and w14_results/tables.md"""
import os, sys, json, math, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "w14_results")
C_BCD, C_NN, C_NSP, C_HD, C_32 = "#2e8b57", "#d62728", "#6a3d8f", "#c98b66", "#ff9f1c"
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})


def load(suffix=""):
    R = {}
    for f in glob.glob(os.path.join(OUTD, f"N*{suffix}.json")):
        if suffix == "" and "_it" in os.path.basename(f):
            continue
        d = json.load(open(f))
        if "sweep" not in d:
            continue
        raw = os.path.join(OUTD, f"N{d['N']}{suffix}_raw.npz")
        d["raw"] = np.load(raw) if os.path.exists(raw) else None
        R[d["N"]] = d
    return dict(sorted(R.items()))


def rho_x(key):
    return 1e5 if key == "inf" else float(key)


def rho_axis(ax):
    ax.set_xscale("log")
    ticks = [0.01, 0.1, 1, 10, 100, 1000, 1e5]
    ax.set_xticks(ticks); ax.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1000", "∞"])
    ax.set_xlabel("ϱ  (communication weight / radar weight)")


def fig_sumrate_vs_rho(R, R100=None):
    n = len(R); fig, axs = plt.subplots(1, n, figsize=(4.6 * n, 4.2), squeeze=False); axs = axs[0]
    for ax, (N, d) in zip(axs, R.items()):
        si = str(max(d["si_levels"])); sw = d["sweep"]
        keys = list(sw["BCD"].keys()); x = [rho_x(k) for k in keys]
        if R100 and N in R100:
            s1 = R100[N]["sweep"]["BCD"]
            ax.plot(x, [s1[k][si]["sum_rate"] for k in keys], "--", color=C_BCD, alpha=0.35, lw=1.3, label="BCD stopped at 100 iterations")
        for m, c, ls, lab in (("BCD", C_BCD, "--", f"BCD (paper's method, ≤{d.get('bcd_max_iter', 100)} it.)"), ("NN", C_NN, "-", "Neural network")):
            y = np.array([sw[m][k][si]["sum_rate"] for k in keys]); e = np.array([sw[m][k][si]["sum_rate_ci95"] for k in keys])
            ax.plot(x, y, ls, color=c, marker="o", ms=4, lw=1.8, label=lab); ax.fill_between(x, y - e, y + e, color=c, alpha=0.18, lw=0)
        ax.axhline(sw["NSP"][si]["sum_rate"], color=C_NSP, ls=":", lw=1.5, label="NSP method")
        ax.axhline(sw["Half-duplex"][si]["sum_rate"], color=C_HD, ls="-.", lw=1.5, label="Half-duplex")
        rho_axis(ax); ax.set_title(f"N = {N} antennas  (SI {si} dB, {d['n_mc']} channels per point)", fontsize=10)
        ax.set_ylabel("Average sum rate [bit/s/Hz]")
    axs[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Sum rate against the priority ϱ at the paper's geometry (shaded: 95% confidence interval of the mean)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(OUTD, f"fig_sumrate_vs_rho{TAG}.png"), dpi=150); plt.close(fig)


def fig7_vs_si(R, N=16, rhos=("1", "3", "10", "100", "inf")):
    if N not in R:
        return
    d = R[N]; sw = d["sweep"]; S = d["si_levels"]
    cols = dict(zip(rhos, ["#d62d78", "#e69f00", "#0b5058", "#3a7fc1", "#ff5a36"]))
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, m, ttl in ((axs[0], "BCD", "BCD (paper's method)"), (axs[1], "NN", "Neural network (exact SI null)")):
        for k in rhos:
            y = [sw[m][k][str(s)]["sum_rate"] for s in S]; e = [sw[m][k][str(s)]["sum_rate_ci95"] for s in S]
            ax.errorbar(S, y, yerr=e, marker="o", ms=5, capsize=3, color=cols[k], lw=1.6, label="ϱ = ∞" if k == "inf" else f"ϱ = {k}")
        ax.plot(S, [sw["NSP"][str(s)]["sum_rate"] for s in S], "^:", color=C_NSP, label="NSP method")
        ax.plot(S, [sw["Half-duplex"][str(s)]["sum_rate"] for s in S], "d-.", color=C_HD, label="Half-duplex")
        ax.set_title(ttl, fontsize=11); ax.set_xlabel("SI power [dB]"); ax.set_xticks(S)
    axs[0].set_ylabel("Average sum rate [bit/s/Hz]"); axs[0].legend(fontsize=8, ncol=2, loc="center right")
    fig.suptitle(f"Fig. 7 redone: N = {N}, {d['n_mc']} channels per point, error bars = 95% confidence interval", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUTD, "fig7_sumrate_vs_SI_N16.png"), dpi=150); plt.close(fig)


def kink_check(R, N=16):
    """how much the BCD rho = 1 curve moves just from which 50 channels are drawn"""
    if N not in R or R[N]["raw"] is None:
        return None
    d = R[N]; raw = d["raw"]; out = {}
    for s in d["si_levels"]:
        a = raw[f"BCD_1_{s}"]; sr = a[:, 0] + a[:, 1]
        out[s] = dict(mean_all=float(sr.mean()), std=float(sr.std(ddof=1)), ci95_at_50=float(1.96 * sr.std(ddof=1) / math.sqrt(50)),
                      means_of_four_50_blocks=[float(sr[i * 50:(i + 1) * 50].mean()) for i in range(len(sr) // 50)])
    return out


def fig_power_share(R, R100=None):
    n = len(R); fig, axs = plt.subplots(2, n, figsize=(4.6 * n, 7.6), squeeze=False, sharex=True)
    for j, (N, d) in enumerate(R.items()):
        si = str(max(d["si_levels"])); sw = d["sweep"]; keys = list(sw["BCD"].keys()); x = [rho_x(k) for k in keys]
        for i, (ct, cu, lt, lu) in enumerate((("tx_target", "tx_dl", "towards target", "to downlink user"), ("rx_target", "rx_ul", "towards target", "from uplink user"))):
            ax = axs[i, j]
            if R100 and N in R100 and i == 0:
                s1 = R100[N]["sweep"]["BCD"]
                ax.plot(x, [100 * s1[k][si][ct] for k in keys], "--", color="#1f4e9c", alpha=0.3, lw=1.2, label="BCD stopped at 100 it.: towards target")
            for m, ls in (("BCD", "--"), ("NN", "-")):
                ax.plot(x, [100 * sw[m][k][si][ct] for k in keys], ls, color="#1f4e9c", marker="o", ms=3.5, lw=1.7, label=f"{m}: {lt}")
                ax.plot(x, [100 * sw[m][k][si][cu] for k in keys], ls, color="#e07b00", marker="s", ms=3.5, lw=1.7, label=f"{m}: {lu}")
            rho_axis(ax); ax.set_ylim(-3, 103)
            ax.set_title(f"N = {N}: {'TRANSMIT beam p' if i == 0 else 'RECEIVE beam w'}", fontsize=10)
            if j == 0:
                ax.set_ylabel("% of the best possible gain")
        axs[0, j].legend(fontsize=7.5, loc="center left"); axs[1, j].legend(fontsize=7.5, loc="center left")
    fig.suptitle("Where the beams send their power (paper geometry, SI 60 dB; solid = network, dashed = BCD)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUTD, f"fig_power_share{TAG}.png"), dpi=150); plt.close(fig)


def fig_si_leak(R):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    styles = {"NN (float64)": "-", "NN (float32 projection)": ":", "BCD": "--"}
    cmap = {16: "#1b9e77", 32: "#d95f02", 64: "#7570b3", 128: "#e7298a"}
    for N, d in R.items():
        if d["raw"] is None:
            continue
        for k, ls in styles.items():
            for ax, pre in ((axs[0], "leak_noise_"), (axs[1], "leak_si_")):
                v = np.sort(np.maximum(d["raw"][pre + k], -300 if pre == "leak_noise_" else -360))   # exactly zero (-3000 dB) drawn at the left edge
                ax.plot(v, np.arange(1, len(v) + 1) / len(v), ls, color=cmap.get(N, "k"), lw=1.6, label=f"N={N}, {k}")
    axs[0].set_xlim(-305, 10); axs[1].set_xlim(-365, 0)
    axs[0].axvline(0, color="k", lw=1); axs[0].text(-28, 0.45, "noise\nfloor", fontsize=8)
    axs[0].text(-300, 0.93, "≤ −300 dB\n(some exactly 0)", fontsize=7.5)
    axs[0].set_xlabel("Leftover SI after the receive beam, |wᴴH_si p|² [dB relative to noise]"); axs[0].set_ylabel("Fraction of test scenarios (CDF)")
    axs[1].set_xlabel("Leftover SI relative to the SI arriving at the array [dB] (= how much was removed)")
    axs[0].set_title("Every one of the 500 test scenarios per N (SI 60 dB above noise)", fontsize=10)
    axs[1].set_title("Suppression achieved", fontsize=10)
    axs[0].legend(fontsize=7, ncol=1, loc="center left")
    plt.tight_layout(); fig.savefig(os.path.join(OUTD, f"fig_si_leak_per_sample{TAG}.png"), dpi=150); plt.close(fig)


def fig_latency(R, R100=None):
    Ns = list(R.keys())
    b = [R[N]["latency"]["bcd_mean_ms"] for N in Ns]
    s = [R[N]["latency"]["nn_seq_ms"]["total"] for N in Ns]
    f = [R[N]["latency"]["nn_seq_ms"]["forward"] for N in Ns]
    bt = [R[N]["latency"]["nn_batch"]["256"]["per_scenario_ms"] for N in Ns]
    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    q = [R[N]["latency"].get("bcd_rho100_mean_ms") for N in Ns]
    if all(v is not None for v in q):
        ax.plot(Ns, q, "s-", color=C_BCD, lw=1.8, label="BCD at ϱ = 100 (needs many iterations)")
    ax.plot(Ns, b, "s--", color=C_BCD, lw=1.8, alpha=0.6, label="BCD at ϱ = 1 (unoptimised Python)")
    ax.plot(Ns, s, "o-", color=C_NN, lw=1.8, label="Network, one scenario: inputs + network + projection")
    ax.plot(Ns, f, "o:", color=C_NN, lw=1.2, label="   of which the network itself")
    ax.plot(Ns, bt, "^-", color="#1f4e9c", lw=1.8, label="Network, 256 scenarios in one call (time / 256)")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(Ns); ax.set_xticklabels([str(N) for N in Ns])
    ax.set_xlabel("Antennas N = Nt = Nr"); ax.set_ylabel("Time per scenario [ms], one CPU core"); ax.legend(fontsize=8)
    ax.set_title("Latency per scenario: both on the same single CPU core", fontsize=11)
    plt.tight_layout(); fig.savefig(os.path.join(OUTD, f"fig_latency{TAG}.png"), dpi=150); plt.close(fig)


def fig_beams(R, key="100"):
    n = len(R); fig, axs = plt.subplots(2, n, figsize=(4.6 * n, 6.8), squeeze=False, sharex=True)
    th = np.linspace(-90, 90, 1801)
    for j, (N, d) in enumerate(R.items()):
        raw = d["raw"]
        if raw is None or f"pat_{key}_bcd_p" not in raw:
            continue
        B = np.exp(1j * np.pi * np.arange(N)[None, :] * np.sin(np.deg2rad(th))[:, None])
        for i, (nb, nn_, nr) in enumerate((("bcd_p", "nn_p", "p"), ("bcd_w", "nn_w", "w"))):
            ax = axs[i, j]; ref = raw[f"pat_radar_only_{nr}"]; r = np.abs(B.conj() @ ref) ** 2; off = 10 * np.log10(r.max())
            ax.plot(th, 10 * np.log10(r + 1e-12) - off, color="#1f77b4", lw=1, label="Radar-only")
            ax.plot(th, 10 * np.log10(np.abs(B.conj() @ raw[f"pat_{key}_{nb}"]) ** 2 + 1e-12) - off, "--", color=C_BCD, lw=1.5, label="BCD")
            ax.plot(th, 10 * np.log10(np.abs(B.conj() @ raw[f"pat_{key}_{nn_}"]) ** 2 + 1e-12) - off, color=C_NN, lw=1.3, label="Network")
            ax.axvline(45, color="k", ls="--", lw=.8); ax.axvline(-30 if i == 0 else -50, color="tab:red", ls="-.", lw=.8)
            ax.set_ylim(-40, 5); ax.set_title(f"N = {N}: {'TX' if i == 0 else 'RX'} beampattern, ϱ = {key}", fontsize=10)
            if j == 0: ax.set_ylabel("dB rel. to radar-only peak")
            if i == 1: ax.set_xlabel("Azimuth [deg]")
        axs[0, j].legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Beampatterns for one channel (black dashed: target 45°; red dash-dot: downlink user −30° (TX) / uplink user −50° (RX))", fontsize=10.5)
    plt.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(OUTD, f"fig_beampatterns_rho{key}{TAG}.png"), dpi=150); plt.close(fig)


def tables(R):
    L = []
    L.append("## Quality on 500 random test scenarios (scenario C, rho 0.1-100, SI 60 dB)\n")
    L.append("| N | network % of best | BCD % of best | network beats BCD on | mean gap network / BCD (nats) | worst-5% gap network / BCD | BCD iterations (share stopped at the cap) | BCD ms per solve | training time |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for N, d in R.items():
        q = d.get("quality")
        if not q: continue
        L.append(f"| {N} | {q['pct_of_best']['nn']:.2f} | {q['pct_of_best']['bcd']:.2f} | {100*q['nn_beats_bcd']:.0f}% | {q['gap']['nn']:.3f} / {q['gap']['bcd']:.3f} | "
                 f"{q['worst5_gap']['nn']:.2f} / {q['worst5_gap']['bcd']:.2f} | {q['bcd_iters']:.0f} of ≤{d.get('bcd_max_iter', 100)} ({100*q['bcd_at_cap']:.0f}%) | "
                 f"{q.get('bcd_ms_mean', float('nan')):.0f} | {d['train']['seconds']/60:.0f} min |")
    L.append("\n## Leftover SI |w^H Hsi p|^2 for EVERY test scenario (dB relative to the noise; SI arriving at the array is 60 dB above noise)\n")
    L.append("| N | method | min | median | 99th pct | max (worst scenario) | scenarios below noise |")
    L.append("|---|---|---|---|---|---|---|")
    for N, d in R.items():
        q = d.get("quality")
        if not q: continue
        for k, v in q["leak_re_noise_dB"].items():
            mn = "exactly 0" if v["min"] < -1000 else f"{v['min']:.0f}"
            L.append(f"| {N} | {k} | {mn} | {v['median']:.0f} | {v['p99']:.0f} | {v['max']:.0f} | {100*q['leak_frac_below_noise'][k]:.0f}% |")
    L.append("\n## Latency per scenario, one CPU core (ms)\n")
    L.append("| N | BCD rho=1 (iterations) | BCD rho=100 (iterations) | network one-by-one: inputs / network / projection / total | network, batch of 16 | batch of 256 | batch of 1024 | speed-up one-by-one (rho=1 / rho=100) | speed-up batch 256 (rho=1) |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for N, d in R.items():
        l = d["latency"]; s = l["nn_seq_ms"]; b = l["nn_batch"]; b100 = l.get("bcd_rho100_mean_ms", float("nan"))
        L.append(f"| {N} | {l['bcd_mean_ms']:.0f} ({l['bcd_iters_mean']:.0f}) | {b100:.0f} ({l.get('bcd_rho100_iters', float('nan')):.0f}) | "
                 f"{s['features']:.2f} / {s['forward']:.2f} / {s['projection_closed_forms']:.2f} / **{s['total']:.2f}** | "
                 f"{b['16']['per_scenario_ms']:.3f} | {b['256']['per_scenario_ms']:.3f} | {b['1024']['per_scenario_ms']:.3f} | {l['bcd_mean_ms']/s['total']:.0f}x / {b100/s['total']:.0f}x | {l['bcd_mean_ms']/b['256']['per_scenario_ms']:.0f}x |")
    L.append("\n## Sum rate (bit/s/Hz) at the paper geometry, highest SI level, against rho (mean ± 95% CI)\n")
    for N, d in R.items():
        sw = d["sweep"]; si = str(max(d["si_levels"])); keys = list(sw["BCD"].keys())
        L.append(f"**N = {N}** (SI {si} dB, {d['n_mc']} channels; NSP {sw['NSP'][si]['sum_rate']:.2f}, half-duplex {sw['Half-duplex'][si]['sum_rate']:.2f})\n")
        L.append("| rho | " + " | ".join("∞" if k == "inf" else k for k in keys) + " |")
        L.append("|---|" + "---|" * len(keys))
        for m in ("BCD", "NN"):
            L.append(f"| {m} | " + " | ".join(f"{sw[m][k][si]['sum_rate']:.2f}±{sw[m][k][si]['sum_rate_ci95']:.2f}" for k in keys) + " |")
        L.append("")
        L.append("Where the power goes (% of the best possible gain): TX towards target / TX to downlink user\n")
        L.append("| rho | " + " | ".join("∞" if k == "inf" else k for k in keys) + " |")
        L.append("|---|" + "---|" * len(keys))
        for m in ("BCD", "NN"):
            L.append(f"| {m} | " + " | ".join(f"{100*sw[m][k][si]['tx_target']:.0f}/{100*sw[m][k][si]['tx_dl']:.0f}" for k in keys) + " |")
        L.append(f"| BCD power used (% of Pd) | " + " | ".join(f"{100*sw['BCD'][k][si]['power_used']:.0f}" for k in keys) + " |")
        L.append("")
    kc = kink_check(R)
    if kc:
        L.append("\n## Kink check: BCD, rho = 1, N = 16\n")
        L.append("| SI dB | mean over all channels | std of one channel | ±95% CI of a 50-channel mean | means of separate 50-channel blocks |")
        L.append("|---|---|---|---|---|")
        for s, v in kc.items():
            L.append(f"| {s} | {v['mean_all']:.2f} | {v['std']:.2f} | ±{v['ci95_at_50']:.2f} | {', '.join(f'{x:.2f}' for x in v['means_of_four_50_blocks'])} |")
    open(os.path.join(OUTD, f"tables{TAG}.md"), "w", encoding="utf-8").write("\n".join(L))


TAG = ""
if __name__ == "__main__":
    suffix = sys.argv[1] if len(sys.argv) > 1 else ""          # "" = BCD capped at 100 iterations; "_it1000" = converged BCD
    TAG = suffix
    R = load(suffix); R100 = load("") if suffix else None
    print("found N =", list(R.keys()))
    fig_sumrate_vs_rho(R, R100); fig_power_share(R, R100); fig_si_leak(R); fig_latency(R, R100); fig_beams(R, "100"); fig_beams(R, "1"); tables(R)
    if not suffix:
        fig7_vs_si(R)
    print("saved figures and tables in", OUTD)
