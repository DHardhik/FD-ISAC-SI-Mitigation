"""Helpers for the paper geometry (target 45 deg, UL user -50 deg at 10 m, DL user -30 deg at 100 m).
Mostly imported by the other scripts (paper_scene builds the channels). Its own modes (sweep, fig5, ...) redo the
week-17 presentation figures and need the net_v3_*.pt networks from nn_paperfigs.py."""
import os, sys, time, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.image as mpimg
    import nn_online as O
    import nn_paperfigs as P
from bcd_worker2 import bcd_job2, cfg_for
from ii_channels import steering
from vii_baselines import radar_only, comm_only, nsp_design, complete_baseline, hd_rates, half_duplex_sumrate

OUT = os.path.join(HERE, "paper_graphs"); os.makedirs(OUT, exist_ok=True)
PAPER = os.path.join(OUT, "paper_original")
SI_LEVELS = [20, 30, 40, 50, 60]
RHOS = [1, 10, 100, 1000, np.inf]
RHO_NN = {1: 1.0, 10: 10.0, 100: 100.0, 1000: 1000.0, np.inf: 1e4}          # rho = infinity -> 1e4 for the (wide-rho) network
RLAB = {1: "ϱ = 1", 10: "ϱ = 10", 100: "ϱ = 100", 1000: "ϱ = 1000", np.inf: "ϱ = ∞"}
COL = {1: "#d62d78", 10: "#0b5058", 100: "#3a7fc1", 1000: "#1d2b53", np.inf: "#ff5a36"}
MK = {1: "<", 10: "s", 100: ">", 1000: "o", np.inf: "D"}


def numpy_ch(ch, i):
    Hu, Hd, Hr, Hsi = (ch[k][i].numpy() for k in ("Hu", "Hd", "Hr", "Hsi"))
    return dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=float(ch["esi"][i]) ** 2)


def paper_scene(n, si_dB, seed, rho_nn=1.0):
    gen = torch.Generator().manual_seed(seed)
    sc = O.sample_scene(n, "A", gen); sc["rho"] = torch.full((n,), float(rho_nn), dtype=O.DT)
    return sc, O.gen_channels(sc, gen, si_dB=float(si_dB))


def run_bcd2(sc, ch, rho_bcd, base_seed=0):
    n = len(sc["ang"])
    jobs = [(sc["ang"][i].numpy(), sc["dist"][i].numpy(), rho_bcd, ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
             base_seed + i, float(ch["esi"][i]) ** 2) for i in range(n)]
    with _mp.get_context("spawn").Pool(min(16, os.cpu_count() or 1)) as pool:
        res = pool.map(bcd_job2, jobs, chunksize=4)
    return dict(p=np.stack([r[0] for r in res]), w=np.stack([r[1] for r in res]), wu=np.stack([r[2] for r in res]), ud=np.stack([r[3] for r in res]),
                n_iter=np.array([r[4] for r in res]), dt=np.array([r[5] for r in res]))


def score_np(sc, ch, p, w, wu=None, ud=None):
    """Ru, Rd (bits/s/Hz), residual SI (dB re noise), SoI/SI (dB) for numpy designs; wu / ud default to MRT / MMSE"""
    out = []
    for i in range(len(p)):
        cfg = cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy()); c = numpy_ch(ch, i)
        if wu is None:
            wu_i, ud_i = P.mrt_mmse(c["Hu"], c["Hd"], p[i], w[i], cfg.Pu, cfg.sigma2_d)
        else:
            wu_i, ud_i = wu[i], ud[i]
        out.append(P.phys_np(c["Hu"], c["Hd"], c["Hr"], c["Hsi"], p[i], w[i], wu_i, ud_i, cfg.sigma2_u))
    return np.array(out)


def baselines(sc, ch):
    """NSP and half-duplex on the same channels"""
    nsp, hd = [], []
    for i in range(len(sc["ang"])):
        cfg = cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy()); c = numpy_ch(ch, i)
        d = complete_baseline(c, cfg, *nsp_design(c, cfg, 0.5, null_mode="channel")); m = d["metrics"]
        nsp.append((m["Ru"], m["Rd"], m["res_SI_dB"], m["soi_si_dB"]))
        hd.append(half_duplex_sumrate(*hd_rates(c, cfg)[::-1], delta=cfg.delta_hd) if False else None)
        Rdl, Rul = hd_rates(c, cfg); hd[-1] = 0.5 * Rdl + 0.5 * Rul
    return np.array(nsp), np.array(hd)


def nn_designs(sc, ch, nets):
    res = {}
    for name, (net, kind) in nets.items():
        extra = None
        if kind == "pen":
            si_dB = 10 * torch.log10(ch["esi"] ** 2 * O.Pd / O.S2U); extra = (si_dB / 60)[:, None].float()
        p, w = P.design(net, ch, sc, kind, extra)
        res[name] = (p.numpy(), w.numpy())
    return res


def load_all_nets():
    nets = {}
    for name, f, kind in (("NN exact null", "net_v3_exact.pt", "exact"), ("NN penalty mu=1e3", "net_v3_pen_mu1e3.pt", "pen"),
                          ("NN penalty mu=1", "net_v3_pen_mu1.pt", "pen"), ("NN penalty mu=0.01", "net_v3_pen_mu1e-2.pt", "pen")):
        path = os.path.join(HERE, f)
        if os.path.exists(path):
            net, a = P.load_net(path); nets[name] = (net, kind)
    return nets


def sweep(n_mc):
    """Figs 3, 4, 7: for each SI power and rho: residual SI, SoI/SI and sum rate for BCD (stable) and the networks; NSP and half-duplex"""
    nets = load_all_nets(); t0 = time.time()
    data = {"si": SI_LEVELS, "n_mc": n_mc, "methods": {}}
    for si in SI_LEVELS:
        sc0, ch0 = paper_scene(n_mc, si, 1000 + si)
        nsp, hd = baselines(sc0, ch0)
        data["methods"].setdefault("NSP", {})[si] = nsp.tolist(); data["methods"].setdefault("Half-duplex", {})[si] = hd.tolist()
        for rho in RHOS:
            sol = run_bcd2(sc0, ch0, rho, base_seed=7 * si)
            data["methods"].setdefault("BCD stable", {}).setdefault(str(rho), {})[si] = score_np(sc0, ch0, sol["p"], sol["w"], sol["wu"], sol["ud"]).tolist()
            sc = dict(sc0); sc["rho"] = torch.full((n_mc,), RHO_NN[rho], dtype=O.DT)
            for name, (p, w) in nn_designs(sc, ch0, nets).items():
                data["methods"].setdefault(name, {}).setdefault(str(rho), {})[si] = score_np(sc0, ch0, p, w).tolist()
        print(f"  SI {si} dB done ({time.time()-t0:.0f}s)", flush=True)
    json.dump(data, open(os.path.join(OUT, "sweep_data.json"), "w"))
    return data


# ---------------------------------------------------------------- plots
def agg(arr, col):
    a = np.array(arr)[:, col]
    return float(np.mean(a)) if col in (0, 1) else float(np.median(a))


def curves(data, method, col):
    out = {}
    for rho in RHOS:
        d = data["methods"][method][str(rho)]
        out[rho] = [agg(d[str(si)], col) if str(si) in d else agg(d[si], col) for si in SI_LEVELS]
    return out


def sumrate_curves(data, method):
    c0, c1 = curves(data, method, 0), curves(data, method, 1)
    return {r: [a + b for a, b in zip(c0[r], c1[r])] for r in RHOS}


def paper_panel(ax, fname):
    ax.imshow(mpimg.imread(os.path.join(PAPER, fname))); ax.axis("off"); ax.set_title("Paper (original)", fontsize=11, fontweight="bold")


def line_panel(ax, cur, title, ylabel, nsp=None, hd=None, ylim=None):
    for r in RHOS:
        ax.plot(SI_LEVELS, cur[r], marker=MK[r], color=COL[r], label=RLAB[r], lw=1.8, ms=6)
    if nsp is not None: ax.plot(SI_LEVELS, nsp, "^-", color="#6a3d8f", label="NSP method", lw=1.6, ms=6)
    if hd is not None: ax.plot(SI_LEVELS, hd, "d-", color="#c98b66", label="Half-duplex", lw=1.6, ms=6)
    ax.set_xlabel("SI power [dB]"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11, fontweight="bold"); ax.grid(alpha=.3)
    if ylim: ax.set_ylim(*ylim)


def plot_fig(data, fig_no, col, ylabel, paper_file, fname, rate=False, ylim_each=None, note=""):
    names = [m for m in ("BCD stable", "NN exact null", "NN penalty mu=1e3", "NN penalty mu=1", "NN penalty mu=0.01") if m in data["methods"]]
    nsp = [float(np.mean([r[0] + r[1] for r in data["methods"]["NSP"][str(si)]])) for si in SI_LEVELS] if rate else [float(np.median(np.array(data["methods"]["NSP"][str(si)])[:, col])) for si in SI_LEVELS]
    hd = [float(np.mean(data["methods"]["Half-duplex"][str(si)])) for si in SI_LEVELS] if rate else None
    show = [names[0], names[1]] + [m for m in names if m == "NN penalty mu=0.01"]      # BCD, NN exact, penalty NN (the weakest penalty keeps the rho dependence)
    fig, axs = plt.subplots(2, 2, figsize=(14, 10.5)); axs = axs.ravel()
    paper_panel(axs[0], paper_file)
    for ax, m, ttl in zip(axs[1:], show, ("Ours: BCD (paper's method, stable solver)", "Ours: NEURAL NETWORK, exact null", "Ours: NEURAL NETWORK, paper-style penalty mu = 0.01 (no projection)")):
        cur = sumrate_curves(data, m) if rate else curves(data, m, col)
        line_panel(ax, cur, ttl, ylabel, nsp, hd, ylim_each)
    axs[1].legend(fontsize=8, ncol=2, loc="best")
    fig.suptitle(f"Fig. {fig_no}: paper vs. ours (n = {data['n_mc']} channels per point, paper geometry)" + note, fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(OUT, fname), dpi=140); plt.close(fig)
    print("saved", fname)


def fig5(with_pen=True, tag=""):
    """beampatterns, rho = 1, 100, 0.01, 60 dB SI: radar-only, BCD, network (exact null), network (penalty)"""
    nets = load_all_nets()
    th = np.linspace(-100, 100, 1001)
    B = np.stack([steering(t, 16) for t in th])
    rows = [(1.0, "ϱ = 1"), (100.0, "ϱ = 100"), (0.01, "ϱ = 0.01")]
    fig, axs = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    pen_name = "NN penalty mu=0.01"
    sc0, ch0 = paper_scene(1, 60, 4242)
    cfg = cfg_for(sc0["ang"][0].numpy(), sc0["dist"][0].numpy())
    pr, wr = radar_only(cfg)
    tx_r = 10 * np.log10(np.abs(B.conj() @ pr) ** 2 + 1e-12); rx_r = 10 * np.log10(np.abs(B.conj() @ wr) ** 2 + 1e-12)
    for k, (rho, lab) in enumerate(rows):
        sol = run_bcd2(sc0, ch0, rho)
        sc = dict(sc0); sc["rho"] = torch.full((1,), rho, dtype=O.DT)
        des = nn_designs(sc, ch0, nets)
        pat = {"BCD (paper's method)": (sol["p"][0], sol["w"][0])}
        if "NN exact null" in des: pat["NN, exact null"] = (des["NN exact null"][0][0], des["NN exact null"][1][0])
        if with_pen and pen_name in des: pat["NN, paper-style penalty"] = (des[pen_name][0][0], des[pen_name][1][0])
        c = numpy_ch(ch0, 0)
        for col, (ttl, ref, user, side) in enumerate((("TX beampattern |b(θ)ᴴp|²", tx_r, -30, 0), ("RX beampattern |wᴴa(θ)|²", rx_r, -50, 1))):
            ax = axs[k, col]
            off = ref.max()
            ax.plot(th, ref - off, color="tab:blue", lw=1.2, label="Radar-only")
            style = {"BCD (paper's method)": ("tab:green", "--"), "NN, exact null": ("tab:red", "-"), "NN, paper-style penalty": ("tab:orange", "-")}
            for name, (p_, w_) in pat.items():
                v = p_ if side == 0 else w_
                resp = 10 * np.log10(np.abs(B.conj() @ v) ** 2 + 1e-12)
                ax.plot(th, resp - off, color=style[name][0], ls=style[name][1], lw=1.4, label=name)
            ax.axvline(45, color="k", ls="--", lw=.8); ax.axvline(user, color="tab:red", ls="-.", lw=.8)
            ax.set_ylim(-40, 5); ax.grid(alpha=.3); ax.set_title(f"{lab}: {ttl}", fontsize=10)
            if k == 2: ax.set_xlabel("Azimuth [deg]")
            ax.set_ylabel("dB rel. to radar-only peak")
        resid = {n: P.phys_np(c["Hu"], c["Hd"], c["Hr"], c["Hsi"], p_, w_, *P.mrt_mmse(c["Hu"], c["Hd"], p_, w_, cfg.Pu, cfg.sigma2_d)[:1], np.ones(2, complex), cfg.sigma2_u)[2] for n, (p_, w_) in pat.items()}
        print(lab, "residual SI [dB re noise]:", {n: round(v, 1) for n, v in resid.items()}, flush=True)
    axs[0, 0].legend(fontsize=8, loc="lower right"); axs[0, 1].legend(fontsize=8, loc="lower right")
    fig.suptitle("Fig. 5 (ours): beampatterns at the paper's geometry, 60 dB SI. Dashed black = target 45°, dash-dot red = downlink user -30° (TX) / uplink user -50° (RX)", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(OUT, f"Fig5_ours_beampatterns{tag}.png"), dpi=140); plt.close(fig)
    # side by side with the paper
    f2, a2 = plt.subplots(1, 2, figsize=(22, 8), gridspec_kw=dict(width_ratios=[1, 1]))
    a2[0].imshow(mpimg.imread(os.path.join(PAPER, "Fig5_paper.png"))); a2[0].axis("off"); a2[0].set_title("Paper (original), Fig. 5", fontsize=14, fontweight="bold")
    a2[1].imshow(mpimg.imread(os.path.join(OUT, f"Fig5_ours_beampatterns{tag}.png"))); a2[1].axis("off"); a2[1].set_title("Ours: BCD and neural network", fontsize=14, fontweight="bold")
    plt.tight_layout(); f2.savefig(os.path.join(OUT, f"Fig5_COMPARE_paper_vs_ours{tag}.png"), dpi=110); plt.close(f2)
    print("saved Fig5")


if __name__ == "__main__":
    what = sys.argv[1]
    n_mc = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    torch.set_num_threads(6)
    if what == "sweep":
        sweep(n_mc)
    elif what == "fig5":
        fig5()
    elif what == "plots":
        data = json.load(open(os.path.join(OUT, "sweep_data.json")))
        plot_fig(data, 3, 2, "Residual SI [dB re noise]", "Fig3_paper.png", "Fig3_COMPARE_residual_SI.png")
        plot_fig(data, 4, 3, "SoI over SI [dB]", "Fig4_paper.png", "Fig4_COMPARE_SoI_over_SI.png")
        plot_fig(data, 7, None, "Average sum rate [bps/Hz]", "Fig7_paper.png", "Fig7_COMPARE_sum_rate.png", rate=True)
