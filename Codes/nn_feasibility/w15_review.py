"""Fair comparison on the same channels, all scored with the same objective F (Table I of the paper):
  network, BCD (1 start), BCD-MS (best of 5 starts), BCD-warm (BCD started from the network),
  PGA (projected gradient ascent, no network) and NSP.
Part A: paper geometry, SI 60 dB. Part B: 500 random scenarios.
usage: NN_NT=16 python w15_review.py [n_mc=200] [n_test=500]      -> w14_results/review_N{N}.json and _designs.npz"""
import os, sys, math, json, time
os.environ.setdefault("W14_MAXIT", "1000")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":
    import torch
    import nn_online as O
    import paper_figs as PF
    import w14_run as W
    from vii_baselines import nsp_design, complete_baseline
from w15_worker import job as bjob

RHOS = [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, float("inf")]
LN2 = math.log(2)


def score(p, w, ch, rho):
    """same F for every method; returns per-sample numpy arrays. p: (B,N) at full power, w: any scale (projected + normalised here)"""
    p = torch.as_tensor(np.asarray(p), dtype=O.CT); w = torch.as_tensor(np.asarray(w), dtype=O.CT)
    p = p / p.abs().pow(2).sum(-1, keepdim=True).sqrt() * math.sqrt(O.Pd)
    F, wn, d = O.F_value(p, w, ch, rho)
    N = p.shape[1]
    return dict(F=F.numpy(), sr=((d["Ru"] + d["Rd"]) / LN2).numpy(), ru=(d["Ru"] / LN2).numpy(), rd=(d["Rd"] / LN2).numpy(),
                gt=(d["Gt"] / (N * O.Pd)).numpy(), gr=(d["Gr"] / N).numpy())


def nn_design(net, sc, ch):
    with torch.no_grad():
        X, b, vd, uu = O.make_features(ch, sc); p, wr = net(X, b, vd, uu); w, wu, ud = W.post(p, wr, ch)
    return p.numpy(), w.numpy(), wu.numpy(), ud.numpy()


def pool_map(jobs):
    with _mp.get_context("spawn").Pool(os.cpu_count() or 8) as pool:
        return pool.map(bjob, jobs, chunksize=2)


def mk_job(sc, ch, i, rho, seed, mode, init=None):
    return (sc["ang"][i].numpy(), sc["dist"][i].numpy(), float(rho), ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(),
            ch["Hsi"][i].numpy(), int(seed), float(ch["esi"][i]) ** 2, mode, init)


def evaluate(sc, ch, rho_vec, net, base_seed, tag):
    """all methods on one set of channels; rho_vec: (B,) torch (inf allowed). Returns dict method -> score dict (+ designs)"""
    B = len(sc["ang"]); rho_nn = torch.where(torch.isinf(rho_vec), torch.full_like(rho_vec, W.RHO_INF_NN), rho_vec)
    s = dict(sc); s["rho"] = rho_nn
    t0 = time.time(); pn, wn, wun, udn = nn_design(net, s, ch)
    out, des = {}, {"NN": (pn, wn)}
    # BCD jobs: 5 starts + warm start from the network
    modes = [("r0", "random", 0), ("r1", "random", 1000003), ("r2", "random", 2000003), ("radar", "radar", 0), ("comm", "comm", 0), ("warm", "given", 0)]
    jobs = []
    for i in range(B):
        r = float(rho_vec[i])
        for name, mode, off in modes:
            init = dict(p=pn[i], w=wn[i], wu=wun[i], ud=udn[i]) if mode == "given" else None
            jobs.append(mk_job(sc, ch, i, r, base_seed + i + off, mode, init))
    res = pool_map(jobs)
    res = [res[k * len(modes):(k + 1) * len(modes)] for k in range(B)]
    print(f"  [{tag}] BCD {len(jobs)} solves in {time.time()-t0:.0f}s", flush=True)
    sco = {}
    for j, (name, _, _) in enumerate(modes):
        P = np.stack([r[j][0] if r[j] is not None else pn[i] for i, r in enumerate(res)])
        Wm = np.stack([r[j][1] if r[j] is not None else wn[i] for i, r in enumerate(res)])
        ok = np.array([r[j] is not None for r in res])
        sco[name] = dict(score(P, Wm, ch, rho_vec), ok=ok, it=np.array([r[j][2] if r[j] is not None else np.nan for r in res]),
                         t=np.array([r[j][3] if r[j] is not None else np.nan for r in res]),
                         retry=np.array([r[j][4] if r[j] is not None else 9 for r in res]))
        des[name] = (P, Wm)
    out["NN"] = score(pn, wn, ch, rho_vec)
    out["BCD"] = sco["r0"]
    # multi-start: best F of the 5 starts (failed starts excluded)
    Fs = np.stack([np.where(sco[m]["ok"], sco[m]["F"], -np.inf) for m in ("r0", "r1", "r2", "radar", "comm")])
    best = Fs.argmax(0)
    out["BCD-MS"] = {k: np.stack([sco[m][k] for m in ("r0", "r1", "r2", "radar", "comm")])[best, np.arange(B)] for k in ("F", "sr", "ru", "rd", "gt", "gr")}
    out["BCD-MS"]["best_start"] = best
    out["BCD-warm"] = sco["warm"]
    des["BCD-MS"] = (np.stack([des[("r0", "r1", "r2", "radar", "comm")[best[i]]][0][i] for i in range(B)]),
                     np.stack([des[("r0", "r1", "r2", "radar", "comm")[best[i]]][1][i] for i in range(B)]))
    # projected gradient ascent (no network)
    t1 = time.time()
    s2 = dict(sc); s2["rho"] = rho_vec
    Fg, pg, wg = O.ga_reference(ch, s2, O.default_inits(ch, s2, None, n_random=2), steps=600)
    tg = time.time() - t1
    out["PGA"] = score(pg.numpy(), wg.numpy(), ch, rho_vec); out["PGA"]["seconds_batch"] = tg
    des["PGA"] = (pg.numpy(), wg.numpy())
    # NSP
    pN, wN = [], []
    for i in range(B):
        cfg = PF.cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy()); c = PF.numpy_ch(ch, i)
        d = complete_baseline(c, cfg, *nsp_design(c, cfg, 0.5, null_mode="channel")); pN.append(d["p"]); wN.append(d["w"])
    out["NSP"] = score(np.stack(pN), np.stack(wN), ch, rho_vec); des["NSP"] = (np.stack(pN), np.stack(wN))
    return out, des


def summ(x):
    x = np.asarray(x, dtype=float); n = len(x)
    return dict(mean=float(np.mean(x)), ci95=float(1.96 * np.std(x, ddof=1) / math.sqrt(n)))


def summary(out, ref="NN"):
    S = {}
    for m, d in out.items():
        S[m] = {k: summ(d[k]) for k in ("F", "sr", "ru", "rd", "gt", "gr")}
        if "it" in d: S[m]["iters"] = float(np.nanmean(d["it"])); S[m]["failed"] = int((~d["ok"]).sum()); S[m]["retried"] = int(((d["retry"] > 0) & d["ok"]).sum())
        if m != ref:
            S[m]["paired_F_nn_minus"] = summ(out[ref]["F"] - d["F"]); S[m]["paired_sr_nn_minus"] = summ(out[ref]["sr"] - d["sr"])
            S[m]["nn_F_higher"] = float(np.mean(out[ref]["F"] > d["F"] + 1e-9))
    Fbest = np.max(np.stack([out[m]["F"] for m in out if m != "NSP"]), 0)
    for m in out:
        S[m]["F_gap_to_best"] = summ(Fbest - out[m]["F"])
    return S


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    n_mc = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    rhos = RHOS if len(sys.argv) <= 3 else [float(x) for x in sys.argv[3].split(",")]
    N = O.Nt
    O.make_features = W.feats_nogsi
    a = torch.load(os.path.join(HERE, f"net_w14_N{N}.pt"), weights_only=False); net = O.Net(a["D"]); net.load_state_dict(a["state"]); net.eval()
    jpath = os.path.join(W.OUTD, f"review_N{N}.json"); npath = os.path.join(W.OUTD, f"review_N{N}_designs.npz")
    res = dict(N=N, n_mc=n_mc, n_test=n_test, rhos=[str(r) for r in rhos], bcd_max_iter=int(os.environ["W14_MAXIT"]))
    T0 = time.time(); raw = {}
    # ---------------- stage A: paper geometry, SI 60 dB (same channels as w14_run.stage_sweep)
    sc0, ch0 = PF.paper_scene(n_mc, 60, 1060)
    res["A"] = {}
    for rho in rhos:
        key = "inf" if math.isinf(rho) else f"{rho:g}"
        out, des = evaluate(sc0, ch0, torch.full((n_mc,), rho, dtype=O.DT), net, base_seed=7 * 60, tag=f"A rho {key}")
        res["A"][key] = summary(out)
        for m, (P_, W_) in des.items():
            if m in ("NN", "r0", "BCD-MS", "warm", "PGA", "NSP"):
                raw[f"A_{key}_{m}_p"] = P_; raw[f"A_{key}_{m}_w"] = W_
        for m in out:
            raw[f"A_{key}_{m}_F"] = out[m]["F"]; raw[f"A_{key}_{m}_sr"] = out[m]["sr"]
        s = res["A"][key]
        print(f"  rho {key}: F  NN {s['NN']['F']['mean']:.2f}  BCD {s['BCD']['F']['mean']:.2f}  MS {s['BCD-MS']['F']['mean']:.2f}  warm {s['BCD-warm']['F']['mean']:.2f}  PGA {s['PGA']['F']['mean']:.2f} | "
              f"SR NN {s['NN']['sr']['mean']:.2f} BCD {s['BCD']['sr']['mean']:.2f} MS {s['BCD-MS']['sr']['mean']:.2f} PGA {s['PGA']['sr']['mean']:.2f} NSP {s['NSP']['sr']['mean']:.2f} "
              f"({time.time()-T0:.0f}s)", flush=True)
        json.dump(res, open(jpath, "w"), indent=1); np.savez_compressed(npath, **raw)
    # ---------------- stage B: random scenarios (same as w14_run.stage_quality)
    if n_test > 0:
        gen = torch.Generator().manual_seed(424242)
        sc = O.sample_scene(n_test, "C", gen, (0.1, 100.0)); ch = O.gen_channels(sc, gen)
        out, _ = evaluate(sc, ch, sc["rho"].clone(), net, base_seed=1000, tag="B random")
        res["B"] = summary(out)
        rho = sc["rho"].numpy(); res["B_buckets"] = {}
        for lo, hi in ((0.1, 1), (1, 10), (10, 100.01)):
            m = (rho >= lo) & (rho < hi)
            res["B_buckets"][f"{lo:g}-{hi:g}"] = summary({k: {kk: (vv[m] if isinstance(vv, np.ndarray) and vv.shape == (n_test,) else vv) for kk, vv in v.items()}
                                                         for k, v in out.items()})
        for m in out:
            raw[f"B_{m}_F"] = out[m]["F"]; raw[f"B_{m}_sr"] = out[m]["sr"]; raw[f"B_{m}_gt"] = out[m]["gt"]; raw[f"B_{m}_gr"] = out[m]["gr"]
        raw["B_rho"] = rho
        s = res["B"]
        print(f"  random: F NN {s['NN']['F']['mean']:.2f} BCD {s['BCD']['F']['mean']:.2f} MS {s['BCD-MS']['F']['mean']:.2f} warm {s['BCD-warm']['F']['mean']:.2f} PGA {s['PGA']['F']['mean']:.2f}; "
              f"SR NN {s['NN']['sr']['mean']:.2f} BCD {s['BCD']['sr']['mean']:.2f} MS {s['BCD-MS']['sr']['mean']:.2f} PGA {s['PGA']['sr']['mean']:.2f}", flush=True)
    res["total_s"] = time.time() - T0
    json.dump(res, open(jpath, "w"), indent=1); np.savez_compressed(npath, **raw)
    print(f"done in {res['total_s']:.0f}s -> {jpath}", flush=True)
