"""Main experiment for one array size N (environment variable NN_NT): trains the network (or loads net_w14_N{N}.pt),
then measures quality on 500 random scenarios, leftover SI, latency, and sum rate against rho and SI at the paper geometry.

usage:  NN_NT=16 python w14_run.py [STEPS=4000] [N_TEST=500] [N_MC=100] [SI levels, e.g. 20,40,60] [--retrain] [--latency-only]
Set W14_MAXIT=1000 and NN_MAXIT=1000 to let BCD converge (as in the paper).
output: w14_results/N{N}.json, w14_results/N{N}_raw.npz, net_w14_N{N}.pt"""
import os, sys, time, math, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":       # spawned BCD workers must not import torch (Windows DLL issue)
    import torch
    import nn_online as O
    import nn_paperfigs as P
    import paper_figs as PF
    from threadpoolctl import threadpool_limits
    from bcd_worker import bcd_job
    from vii_baselines import radar_only

OUTD = os.path.join(HERE, "w14_results")
MAXIT = int(os.environ.get("W14_MAXIT", "100"))       # BCD iteration cap (set NN_MAXIT to the same value for the latency stage)
SUFFIX = "" if MAXIT == 100 else f"_it{MAXIT}"
RHO_WIDE = (0.01, 1e4)
RHO_GRID = [0.01, 0.03, 0.1, 0.3, 1, 2, 3, 5, 10, 20, 30, 50, 100, 300, 1000, float("inf")]
RHO_INF_NN = 1e4                                       # rho = infinity -> 1e4 for the network (the top of its training range)
COLS = ["Ru", "Rd", "resSI_dB", "soi_si_dB", "tx_target", "tx_dl", "rx_target", "rx_ul", "power_used"]


# ------------------------------------------------------------------ inputs without the N x N SI matrix
def feats_nogsi(ch, scene, extra=None):
    Nt = O.Nt
    b = ch["b"] / math.sqrt(Nt)
    vd = O.aligned_svec(ch["Hd"], b, True)
    uu = O.aligned_svec(ch["Hu"], b, False)
    r = torch.deg2rad(scene["ang"])
    f = [O._ri(ch["Gu"]), O._ri(ch["Gd"]), O._ri(b), O._ri(vd), O._ri(uu), torch.sin(r), torch.cos(r),
         (torch.log(scene["dist"]) - 3.5), torch.log(scene["rho"])[:, None] / 2.3]
    if extra is not None:
        f.append(extra)
    return torch.cat(f, 1).float(), b, vd, uu


def post(p, wraw, ch):
    """SI-null projection + unit norm for w, closed-form uplink precoder wu and downlink combiner ud (torch, batched)"""
    s = (ch["Hsi"] @ p.unsqueeze(-1)).squeeze(-1)
    ss = (s.conj() * s).sum(-1).real
    w = wraw - s * ((s.conj() * wraw).sum(-1) / ss).unsqueeze(-1)
    w = w / w.abs().pow(2).sum(-1, keepdim=True).sqrt()
    g = (ch["Hu"].conj().transpose(1, 2) @ w.unsqueeze(-1)).squeeze(-1)
    wu = math.sqrt(O.Pu) * g / g.abs().pow(2).sum(-1, keepdim=True).sqrt()
    x = (ch["Hd"] @ p.unsqueeze(-1)).squeeze(-1)
    ud = x / (x.abs().pow(2).sum(-1, keepdim=True) + O.S2D)
    return w, wu, ud


def project_f32(p, wraw, Hsi):
    """the same projection done in single precision (complex64), as cheap hardware would"""
    p32, w32, H32 = p.to(torch.complex64), wraw.to(torch.complex64), Hsi.to(torch.complex64)
    s = (H32 @ p32.unsqueeze(-1)).squeeze(-1)
    ss = (s.conj() * s).sum(-1).real
    w = w32 - s * ((s.conj() * w32).sum(-1) / ss).unsqueeze(-1)
    w = w / w.abs().pow(2).sum(-1, keepdim=True).sqrt()
    return w.to(O.CT)


def leak(Hsi, p, w):
    """leftover SI after receive combining, per sample: (dB relative to the noise, dB relative to the SI power before combining)"""
    Hsi, p, w = (np.asarray(x) for x in (Hsi, p, w))
    s = np.einsum("bij,bj->bi", Hsi, p)
    v = np.abs(np.einsum("bi,bi->b", w.conj(), s)) ** 2 / np.sum(np.abs(w) ** 2, 1)
    re_noise = 10 * np.log10(np.maximum(v, 1e-300) / O.S2U)
    re_si = 10 * np.log10(np.maximum(v, 1e-300) / (np.sum(np.abs(s) ** 2, 1)))
    return re_noise, re_si


def pct(x):
    x = np.asarray(x)
    return {k: float(v) for k, v in zip(("min", "p1", "p5", "median", "p95", "p99", "max"), np.percentile(x, [0, 1, 5, 50, 95, 99, 100]))}


# ------------------------------------------------------------------ metrics at the paper geometry
def metrics_np(ch, i, p, w, wu, ud):
    c = PF.numpy_ch(ch, i)
    Ru, Rd, res, soi = P.phys_np(c["Hu"], c["Hd"], c["Hr"], c["Hsi"], p, w, wu, ud, O.S2U)
    b = ch["b"][i].numpy(); N = len(b)
    smax_d = np.linalg.svd(c["Hd"], compute_uv=False)[0] ** 2
    smax_u = np.linalg.svd(c["Hu"], compute_uv=False)[0] ** 2
    wn = np.vdot(w, w).real
    tx_t = abs(np.vdot(b, p)) ** 2 / (N * O.Pd)                       # share of the best possible gain towards the target (1 = all of it)
    tx_d = np.linalg.norm(c["Hd"] @ p) ** 2 / (smax_d * O.Pd)         # share of the best possible power delivered to the downlink user
    rx_t = abs(np.vdot(w, b)) ** 2 / (N * wn)                         # receive beam: share of the best gain towards the target
    rx_u = np.linalg.norm(c["Hu"].conj().T @ w) ** 2 / (smax_u * wn)  # receive beam: share of the best gain towards the uplink user
    return [Ru, Rd, res, soi, tx_t, tx_d, rx_t, rx_u, np.vdot(p, p).real / O.Pd]


def summarise(arr):
    a = np.asarray(arr); n = len(a)
    sr = a[:, 0] + a[:, 1]
    out = {c: float(np.mean(a[:, k])) for k, c in enumerate(COLS)}
    out["resSI_dB"] = float(np.median(a[:, 2])); out["soi_si_dB"] = float(np.median(a[:, 3]))
    out["sum_rate"] = float(sr.mean()); out["sum_rate_ci95"] = float(1.96 * sr.std(ddof=1) / math.sqrt(n)); out["sum_rate_std"] = float(sr.std(ddof=1))
    out["n"] = n
    return out


# ------------------------------------------------------------------ stages
def _pin(mask):
    """Windows: restrict this process to the cores in mask (this laptop: cores 0-3 are performance cores, 4-7 efficiency cores)"""
    try:
        import ctypes
        k = ctypes.windll.kernel32; k.SetProcessAffinityMask(k.GetCurrentProcess(), mask); time.sleep(0.2)
        return True
    except Exception:
        return False


def stage_latency(net, n_bcd=20, n_seq=100):
    pinned = _pin(0x1)                                  # both methods on the same single performance core
    threadpool_limits(1); torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(2024)
    sc = O.sample_scene(1024, "C", gen); ch = O.gen_channels(sc, gen)           # rho = 1
    # BCD, one core, in this process (rho = 1; the iteration cap is MAXIT)
    from w14_bcd_worker import safe_job
    bt, bit = [], []
    for i in range(n_bcd):
        r = safe_job((sc["ang"][i].numpy(), sc["dist"][i].numpy(), 1.0, ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
                      5000 + i, float(ch["esi"][i]) ** 2))
        if r is not None:
            bt.append(r[5]); bit.append(r[4])
    bt100, bit100 = [], []                                                      # rho = 100 needs many more iterations
    for i in range(max(5, n_bcd // 2)):
        r = safe_job((sc["ang"][i].numpy(), sc["dist"][i].numpy(), 100.0, ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
                      5000 + i, float(ch["esi"][i]) ** 2))
        if r is not None:
            bt100.append(r[5]); bit100.append(r[4])
    # network: 3 passes (the laptop's clock speed varies); each pass times n_seq scenarios one at a time (inputs, forward pass,
    # projection + closed forms) and batches of B scenarios in one call; the median over the passes is reported
    singles = [(O._take(sc, slice(i, i + 1)), O._take(ch, slice(i, i + 1))) for i in range(n_seq + 10)]
    passes, bpasses = [], []
    with torch.no_grad():
        for _ in range(3):
            tf, tn, tp = [], [], []
            for k, (s1, c1) in enumerate(singles):
                t0 = time.perf_counter(); X, b, vd, uu = O.make_features(c1, s1)
                t1 = time.perf_counter(); p, wr = net(X, b, vd, uu)
                t2 = time.perf_counter(); post(p, wr, c1)
                t3 = time.perf_counter()
                if k >= 10:                                                     # first 10 = warm-up
                    tf.append(t1 - t0); tn.append(t2 - t1); tp.append(t3 - t2)
            passes.append([np.median(tf), np.median(tn), np.median(tp), np.median(np.array(tf) + np.array(tn) + np.array(tp))])
            bb = {}
            for B in (1, 16, 64, 256, 1024):
                sB, cB = O._take(sc, slice(0, B)), O._take(ch, slice(0, B))
                ts = []
                for r in range(7):
                    t0 = time.perf_counter(); X, b, vd, uu = O.make_features(cB, sB); p, wr = net(X, b, vd, uu); post(p, wr, cB); ts.append(time.perf_counter() - t0)
                bb[B] = float(np.median(ts[2:]))
            bpasses.append(bb)
    torch.set_num_threads(8); threadpool_limits(8); _pin(0xFF)
    m = np.median(np.array(passes), 0) * 1e3
    batch = {B: dict(total_ms=float(np.median([bp[B] for bp in bpasses]) * 1e3), per_scenario_ms=float(np.median([bp[B] for bp in bpasses]) / B * 1e3)) for B in bpasses[0]}
    return dict(bcd_ms=pct(np.array(bt) * 1e3), bcd_mean_ms=float(np.mean(bt) * 1e3), bcd_iters_mean=float(np.mean(bit)), bcd_at_cap=float(np.mean(np.array(bit) >= MAXIT)),
                bcd_rho100_mean_ms=float(np.mean(bt100) * 1e3), bcd_rho100_iters=float(np.mean(bit100)), bcd_rho100_at_cap=float(np.mean(np.array(bit100) >= MAXIT)),
                pinned_to_core0=pinned, bcd_max_iter=MAXIT, nn_seq_ms=dict(features=float(m[0]), forward=float(m[1]), projection_closed_forms=float(m[2]), total=float(m[3])),
                nn_seq_total_each_pass_ms=[float(x[3] * 1e3) for x in passes], nn_batch=batch, n_params=int(sum(x.numel() for x in net.parameters())))


def make_testset_safe(n, seed, rho_range):
    """as O.make_testset, but BCD failures are retried from other random starts; scenarios where all starts fail are dropped (and counted)"""
    gen = torch.Generator().manual_seed(seed)
    sc = O.sample_scene(n, "C", gen, rho_range); ch = O.gen_channels(sc, gen)
    from w14_bcd_worker import safe_job
    jobs = [(sc["ang"][i].numpy(), sc["dist"][i].numpy(), float(sc["rho"][i]), ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(),
             ch["Hsi"][i].numpy(), 1000 + i, float(ch["esi"][i]) ** 2) for i in range(n)]
    with _mp.get_context("spawn").Pool(min(16, os.cpu_count() or 1)) as pool:
        res = pool.map(safe_job, jobs, chunksize=4)
    keep = torch.tensor([r is not None for r in res])
    sc, ch = O._take(sc, keep), O._take(ch, keep)
    good = [r for r in res if r is not None]
    sol = dict(p=np.stack([r[0] for r in good]), w=np.stack([r[1] for r in good]), wu=np.stack([r[2] for r in good]), ud=np.stack([r[3] for r in good]),
               n_iter=np.array([r[4] for r in good]), dt=np.array([r[5] for r in good]))
    return dict(scene=sc, ch=ch, bcd=sol, F_bcd=O.score_bcd(sc, ch, sol), dropped=int((~keep).sum()), retried=int(sum(r[6] > 0 for r in good)))


def stage_quality(net, n_test):
    t0 = time.time()
    ts = make_testset_safe(n_test, 424242, (0.1, 100.0))
    print(f"  BCD retried {ts['retried']}, dropped {ts['dropped']} of {n_test}", flush=True)
    print(f"  test set + BCD: {time.time()-t0:.0f}s, BCD {ts['bcd']['n_iter'].mean():.1f} iterations, at cap {np.mean(ts['bcd']['n_iter']>=MAXIT)*100:.0f}%", flush=True)
    Fga, pga, wga = O.ga_reference(ts["ch"], ts["scene"], O.default_inits(ts["ch"], ts["scene"], ts["bcd"]), steps=600)
    Fga = Fga.numpy()
    with torch.no_grad():
        X, b, vd, uu = O.make_features(ts["ch"], ts["scene"]); p, wr = net(X, b, vd, uu)
        Fn, w, pc = O.F_value(p, wr, ts["ch"], ts["scene"]["rho"]); Fn = Fn.numpy()
        w32 = project_f32(p, wr, ts["ch"]["Hsi"])
    Fb = ts["F_bcd"]; Fs = np.maximum(Fga, Fn)                                    # best found
    rho = ts["scene"]["rho"].numpy()
    buckets = {}
    for lo, hi in ((0.1, 1), (1, 10), (10, 100.01)):
        m = (rho >= lo) & (rho < hi)
        buckets[f"{lo:g}-{hi:g}"] = dict(n=int(m.sum()), gap_nn=float((Fs - Fn)[m].mean()), gap_bcd=float((Fs - Fb)[m].mean()))
    Hsi = ts["ch"]["Hsi"].numpy()
    L = {"NN (float64)": leak(Hsi, p.numpy(), w.numpy()), "NN (float32 projection)": leak(Hsi, p.numpy(), w32.numpy()),
         "BCD": leak(Hsi, ts["bcd"]["p"], ts["bcd"]["w"]), "Reference F*": leak(Hsi, pga.numpy(), wga.numpy())}
    res = dict(n_test=n_test, bcd_retried=ts["retried"], bcd_dropped=ts["dropped"], F=dict(bcd=float(Fb.mean()), nn=float(Fn.mean()), best=float(Fs.mean())),
               pct_of_best=dict(bcd=float(100 * Fb.mean() / Fs.mean()), nn=float(100 * Fn.mean() / Fs.mean())),
               gap=dict(bcd=float((Fs - Fb).mean()), nn=float((Fs - Fn).mean())),
               worst5_gap=dict(bcd=float(np.percentile(Fs - Fb, 95)), nn=float(np.percentile(Fs - Fn, 95))),
               nn_beats_bcd=float((Fn > Fb).mean()), nn_above_ga=float((Fn > Fga + 1e-9).mean()), buckets=buckets,
               bcd_iters=float(ts["bcd"]["n_iter"].mean()), bcd_at_cap=float(np.mean(ts["bcd"]["n_iter"] >= MAXIT)),
               bcd_ms_mean=float(ts["bcd"]["dt"].mean() * 1e3),
               leak_re_noise_dB={k: pct(v[0]) for k, v in L.items()}, leak_re_si_dB={k: pct(v[1]) for k, v in L.items()},
               leak_frac_below_noise={k: float(np.mean(v[0] < 0)) for k, v in L.items()},
               leak_frac_below_m100dB={k: float(np.mean(v[0] < -100)) for k, v in L.items()})
    raw = {f"leak_noise_{k}": v[0] for k, v in L.items()}
    raw.update({f"leak_si_{k}": v[1] for k, v in L.items()}); raw.update(F_nn=Fn, F_bcd=Fb, F_ga=Fga, rho=rho)
    return res, raw


def run_bcd_safe(sc, ch, rho, base_seed):
    """BCD on every channel (parallel); failed solves are retried from other random starts; still-failed ones are reported and left out"""
    from w14_bcd_worker import safe_job
    n = len(sc["ang"])
    jobs = [(sc["ang"][i].numpy(), sc["dist"][i].numpy(), rho, ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
             base_seed + i, float(ch["esi"][i]) ** 2) for i in range(n)]
    with _mp.get_context("spawn").Pool(min(16, os.cpu_count() or 1)) as pool:
        res = pool.map(safe_job, jobs, chunksize=4)
    ok = np.array([r is not None for r in res])
    good = [r for r in res if r is not None]
    return dict(ok=ok, p=[r[0] for r in good], w=[r[1] for r in good], wu=[r[2] for r in good], ud=[r[3] for r in good],
                n_iter=np.array([r[4] for r in good]), retried=int(sum(r[6] > 0 for r in good)), failed=int((~ok).sum()))


def stage_sweep(net, n_mc, si_levels):
    out, raw, pats = {}, {}, {}
    t0 = time.time()
    for si in si_levels:
        sc0, ch0 = PF.paper_scene(n_mc, si, 1000 + si)
        nsp, hd = PF.baselines(sc0, ch0)
        out.setdefault("NSP", {})[str(si)] = dict(sum_rate=float(np.mean(nsp[:, 0] + nsp[:, 1])), resSI_dB=float(np.median(nsp[:, 2])))
        out.setdefault("Half-duplex", {})[str(si)] = dict(sum_rate=float(np.mean(hd)))
        for rho in RHO_GRID:
            sol = run_bcd_safe(sc0, ch0, rho, base_seed=7 * si)
            idx = np.flatnonzero(sol["ok"])
            mb = [metrics_np(ch0, i, sol["p"][k], sol["w"][k], sol["wu"][k], sol["ud"][k]) for k, i in enumerate(idx)]
            sc = dict(sc0); sc["rho"] = torch.full((n_mc,), RHO_INF_NN if math.isinf(rho) else float(rho), dtype=O.DT)
            with torch.no_grad():
                X, b, vd, uu = O.make_features(ch0, sc); p, wr = net(X, b, vd, uu); w, wu, ud = post(p, wr, ch0)
            pn, wn_, wun, udn = (t.numpy() for t in (p, w, wu, ud))
            mn = [metrics_np(ch0, i, pn[i], wn_[i], wun[i], udn[i]) for i in range(n_mc)]
            key = "inf" if math.isinf(rho) else f"{rho:g}"
            out.setdefault("BCD", {}).setdefault(key, {})[str(si)] = dict(summarise(mb), iters=float(sol["n_iter"].mean()), retried=sol["retried"], failed=sol["failed"])
            if sol["failed"] or sol["retried"]:
                print(f"    rho {key}, SI {si}: BCD retried {sol['retried']}, failed {sol['failed']} of {n_mc}", flush=True)
            out.setdefault("NN", {}).setdefault(key, {})[str(si)] = summarise(mn)
            raw[f"BCD_{key}_{si}"] = np.array(mb); raw[f"NN_{key}_{si}"] = np.array(mn)
            if si == max(si_levels):
                pats[key] = dict(bcd_p=sol["p"][0], bcd_w=sol["w"][0], nn_p=pn[idx[0]], nn_w=wn_[idx[0]])     # same channel for both
        print(f"  sweep SI {si} dB done ({time.time()-t0:.0f}s)", flush=True)
    cfg = PF.cfg_for(sc0["ang"][0].numpy(), sc0["dist"][0].numpy())
    pr, wr_ = radar_only(cfg)
    pats["radar_only"] = dict(p=pr, w=wr_)
    return out, raw, pats


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    n_mc = int(sys.argv[3]) if len(sys.argv) > 3 else 100
    si_levels = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [20, 40, 60]
    N = O.Nt
    os.makedirs(OUTD, exist_ok=True)
    O.make_features = feats_nogsi                    # every caller (training, evaluation, P.design) now uses the inputs without G_si
    torch.set_num_threads(8)
    res = dict(N=N, steps=steps, rho_train=RHO_WIDE, n_mc=n_mc, si_levels=si_levels, rho_grid=[str(r) for r in RHO_GRID])
    jpath, npath = os.path.join(OUTD, f"N{N}{SUFFIX}.json"), os.path.join(OUTD, f"N{N}{SUFFIX}_raw.npz")
    res["bcd_max_iter"] = MAXIT
    def save(raw=None):
        json.dump(res, open(jpath, "w"), indent=1)
    T0 = time.time()
    netpath = os.path.join(HERE, f"net_w14_N{N}.pt")
    if os.path.exists(netpath) and "--retrain" not in sys.argv:
        a = torch.load(netpath, weights_only=False); net = O.Net(a["D"]); net.load_state_dict(a["state"]); net.eval(); res["train"] = a["train"]
        print(f"[N={N}] loaded {netpath}", flush=True)
    else:
        print(f"[N={N}] training {steps} steps, rho {RHO_WIDE}", flush=True)
        gv = torch.Generator().manual_seed(777)
        sv = O.sample_scene(500, "C", gv, RHO_WIDE); val = dict(scene=sv, ch=O.gen_channels(sv, gv))
        t0 = time.time()
        net, hist = O.train_online("C", steps, rho_range=RHO_WIDE, seed=0, val=val, eval_every=250)
        net.eval()
        res["train"] = dict(seconds=time.time() - t0, hist=hist)
        torch.save(dict(state=net.state_dict(), D=O.make_features(val["ch"], val["scene"])[0].shape[1], train=res["train"]), netpath)
    if "--latency-only" in sys.argv:                 # re-time on an idle machine, keep every other result
        old = json.load(open(jpath)); old["latency"] = stage_latency(net); json.dump(old, open(jpath, "w"), indent=1)
        l = old["latency"]
        print(f"[N={N}] latency: BCD {l['bcd_mean_ms']:.0f} ms, network {l['nn_seq_ms']['total']:.2f} ms one-by-one, {l['nn_batch'][256]['per_scenario_ms']:.3f} ms in a batch of 256", flush=True)
        sys.exit(0)
    save()
    print(f"[N={N}] latency", flush=True)
    res["latency"] = stage_latency(net); save()
    print(f"[N={N}] latency: BCD {res['latency']['bcd_mean_ms']:.0f} ms, network {res['latency']['nn_seq_ms']['total']:.2f} ms one-by-one, "
          f"{res['latency']['nn_batch'][256]['per_scenario_ms']:.3f} ms per scenario in a batch of 256", flush=True)
    print(f"[N={N}] quality on {n_test} test scenarios", flush=True)
    q, rawq = stage_quality(net, n_test); res["quality"] = q; save()
    print(f"[N={N}] network {q['pct_of_best']['nn']:.2f}% of best, BCD {q['pct_of_best']['bcd']:.2f}%, network beats BCD on {100*q['nn_beats_bcd']:.0f}%", flush=True)
    print(f"[N={N}] leak re noise (median / max): " + ", ".join(f"{k} {v['median']:.0f}/{v['max']:.0f} dB" for k, v in q["leak_re_noise_dB"].items()), flush=True)
    print(f"[N={N}] paper-geometry sweep: {len(RHO_GRID)} rho x SI {si_levels} x {n_mc} channels", flush=True)
    sw, raws, pats = stage_sweep(net, n_mc, si_levels); res["sweep"] = sw; save()
    np.savez_compressed(npath, **rawq, **raws, **{f"pat_{k}_{kk}": vv for k, v in pats.items() for kk, vv in v.items()})
    res["total_s"] = time.time() - T0; save()
    print(f"[N={N}] done in {res['total_s']:.0f}s -> {jpath}", flush=True)
