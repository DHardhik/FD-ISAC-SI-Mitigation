"""Target detection over many channels: is the strongest cell of the range-velocity map at the true target
(7.5 m, within one Doppler bin of 20 m/s)? Needs review_N16_designs.npz from w15_review.py.
usage: NN_NT=16 python w15_detect.py [n=100]      -> w14_results/detect_N16.json"""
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
    from vii_baselines import nsp_design, complete_baseline, radar_only
from w15_worker import det_job, job as bjob


def detected(r, v):
    return (abs(r - 7.5) < 1e-6) and (abs(abs(v) - 20.0) <= 2.39)


def run_maps(sc, ch, designs, n, seed0):
    """designs: dict name -> (P, W) arrays (n, N). Returns dict name -> (rate, r_hats, v_hats)"""
    jobs, keys = [], []
    for name, (P, Wm) in designs.items():
        for i in range(n):
            jobs.append((sc["ang"][i].numpy(), sc["dist"][i].numpy(), ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
                         float(ch["esi"][i]) ** 2, np.asarray(P[i]), np.asarray(Wm[i]), seed0 + i))
            keys.append(name)
    with _mp.get_context("spawn").Pool(os.cpu_count() or 8) as pool:
        res = pool.map(det_job, jobs, chunksize=4)
    out = {}
    for name in designs:
        rv = [r for r, k in zip(res, keys) if k == name]
        hits = [detected(r, v) for r, v in rv]
        out[name] = dict(rate=float(np.mean(hits)), n=len(hits), at_zero=float(np.mean([r < 1e-6 for r, _ in rv])),
                         r=[r for r, _ in rv], v=[v for _, v in rv])
    return out


def radar_only_designs(sc, ch, n):
    P, Wm = [], []
    for i in range(n):
        cfg = PF.cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy()); p, w = radar_only(cfg); P.append(p); Wm.append(w)
    return np.stack(P), np.stack(Wm)


def nsp_designs(sc, ch, n):
    P, Wm = [], []
    for i in range(n):
        cfg = PF.cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy()); c = PF.numpy_ch(ch, i)
        d = complete_baseline(c, cfg, *nsp_design(c, cfg, 0.5, null_mode="channel")); P.append(d["p"]); Wm.append(d["w"])
    return np.stack(P), np.stack(Wm)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    N = O.Nt
    O.make_features = W.feats_nogsi
    a = torch.load(os.path.join(HERE, f"net_w14_N{N}.pt"), weights_only=False); net = O.Net(a["D"]); net.load_state_dict(a["state"]); net.eval()
    D = np.load(os.path.join(W.OUTD, f"review_N{N}_designs.npz"))
    res = dict(N=N, n=n, rule="peak in the target range bin (7.5 m) and within 2.39 m/s of 20 m/s", part1={}, part2={})
    T0 = time.time()
    sc0, ch0 = PF.paper_scene(200, 60, 1060)
    ro = radar_only_designs(sc0, ch0, n); nsp = nsp_designs(sc0, ch0, n)
    r = run_maps(sc0, ch0, {"Radar-only": ro, "NSP": nsp}, n, 9000)
    res["part1"]["fixed"] = {k: {kk: vv for kk, vv in v.items() if kk in ("rate", "n", "at_zero")} for k, v in r.items()}
    print(f"  radar-only {r['Radar-only']['rate']:.2f}, NSP {r['NSP']['rate']:.2f} ({time.time()-T0:.0f}s)", flush=True)
    for key in ("0.1", "1", "10", "100"):
        des = {m: (D[f"A_{key}_{mk}_p"][:n], D[f"A_{key}_{mk}_w"][:n]) for m, mk in (("NN", "NN"), ("BCD", "r0"), ("BCD-MS", "BCD-MS"), ("PGA", "PGA"))}
        r = run_maps(sc0, ch0, des, n, 9000)
        res["part1"][key] = {k: {kk: vv for kk, vv in v.items() if kk in ("rate", "n", "at_zero")} for k, v in r.items()}
        print(f"  rho {key}: " + ", ".join(f"{k} {v['rate']:.2f}" for k, v in r.items()) + f" ({time.time()-T0:.0f}s)", flush=True)
        json.dump(res, open(os.path.join(W.OUTD, f"detect_N{N}.json"), "w"), indent=1)
    # part 2: rho = 1 at other SI levels
    for si in (20, 40, 60):
        sc, ch = PF.paper_scene(200, si, 1000 + si)
        s = dict(sc); s["rho"] = torch.ones(200, dtype=O.DT)
        with torch.no_grad():
            X, b, vd, uu = O.make_features(ch, s); p, wr = net(X, b, vd, uu); w, _, _ = W.post(p, wr, ch)
        jobs = [(sc["ang"][i].numpy(), sc["dist"][i].numpy(), 1.0, ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
                 7 * si + i, float(ch["esi"][i]) ** 2, "random", None) for i in range(n)]
        with _mp.get_context("spawn").Pool(os.cpu_count() or 8) as pool:
            bres = pool.map(bjob, jobs, chunksize=2)
        Pb = np.stack([x[0] if x is not None else p[i].numpy() for i, x in enumerate(bres)]); Wb = np.stack([x[1] if x is not None else w[i].numpy() for i, x in enumerate(bres)])
        des = {"NN": (p.numpy()[:n], w.numpy()[:n]), "BCD": (Pb, Wb), "NSP": nsp_designs(sc, ch, n), "Radar-only": radar_only_designs(sc, ch, n)}
        r = run_maps(sc, ch, des, n, 9500)
        res["part2"][str(si)] = {k: {kk: vv for kk, vv in v.items() if kk in ("rate", "n", "at_zero")} for k, v in r.items()}
        res["part2"][str(si)]["bcd_failed"] = int(sum(x is None for x in bres))
        print(f"  SI {si}: " + ", ".join(f"{k} {v['rate']:.2f}" for k, v in r.items()) + f" ({time.time()-T0:.0f}s)", flush=True)
        json.dump(res, open(os.path.join(W.OUTD, f"detect_N{N}.json"), "w"), indent=1)
    print(f"done in {time.time()-T0:.0f}s", flush=True)
