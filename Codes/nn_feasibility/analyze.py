"""Extra checks of a run_pilot.py result: how tight the reference is, BCD with more starts, and tests outside the
training range.  usage: python analyze.py TAG      (needs artifacts_TAG.pt from run_pilot.py)"""
import sys, os, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":      # spawned BCD workers must not import torch
    import torch
    import nn_online as O
from iii_metrics import rate_ul, rate_dl, beampattern_gains
from iv_updates import update_ud
from v_algorithm import solve_fd_isac, alphas_from_varrho


def load(tag):
    a = torch.load(os.path.join(HERE, f"artifacts_{tag}.pt"), weights_only=False)
    net = O.Net(a["D"], skeleton=a["skeleton"]); net.load_state_dict(a["net"]); net.eval()
    return net, a


def sub(d, idx):
    return {k: v[idx] for k, v in d.items()}


def net_out(net, ch, sc):
    with torch.no_grad():
        X, b, vd, uu = O.make_features(ch, sc); p, wr = net(X, b, vd, uu)
        F, w, _ = O.F_value(p, wr, ch, sc["rho"])
    return F.numpy(), p, wr, w


def sample_scene_ood(B, gen, ang_max, du, dd, rho_range):
    out = []; need = B
    while need > 0:
        a = (torch.rand(4 * need, 3, generator=gen, dtype=O.DT) * 2 - 1) * ang_max
        ok = (a.abs() >= 8).all(1)
        d = (a[:, :, None] - a[:, None, :]).abs() + 1e3 * torch.eye(3, dtype=O.DT)[None]
        ok &= (d.amin((1, 2)) >= 12); a = a[ok][:need]; out.append(a); need -= len(a)
    ang = torch.cat(out)
    du_ = du[0] + (du[1] - du[0]) * torch.rand(B, generator=gen, dtype=O.DT); dd_ = dd[0] + (dd[1] - dd[0]) * torch.rand(B, generator=gen, dtype=O.DT)
    lo, hi = math.log(rho_range[0]), math.log(rho_range[1])
    rho = torch.exp(lo + (hi - lo) * torch.rand(B, generator=gen, dtype=O.DT))
    return dict(ang=ang, dist=torch.stack([du_, dd_], 1), rho=rho)


def summarize(name, Fn, Fb, Fs, rho):
    return dict(name=name, n=int(len(Fn)), F_nn=float(Fn.mean()), F_bcd=float(Fb.mean()), F_ref=float(Fs.mean()), pct_nn=float(100 * Fn.mean() / Fs.mean()),
                pct_bcd=float(100 * Fb.mean() / Fs.mean()), gap_nn=float((Fs - Fn).mean()), gap_bcd=float((Fs - Fb).mean()),
                worst5_nn=float(np.percentile(Fs - Fn, 95)), worst5_bcd=float(np.percentile(Fs - Fb, 95)), nn_beats_bcd=float((Fn > Fb).mean()),
                median_rel_gap_nn=float(np.median((Fs - Fn) / Fs)), median_rel_gap_bcd=float(np.median((Fs - Fb) / Fs)))


if __name__ == "__main__":
    tag = sys.argv[1]
    torch.set_num_threads(8)
    net, a = load(tag); ts = a["ts"]; Fn, Fga = a["F_nn"], a["F_ga"]; N = len(Fn)
    res = {}
    n_sub = min(200, N); idx = torch.arange(n_sub)
    sc, ch = sub(ts["scene"], idx), sub(ts["ch"], idx)
    print(f"[{tag}] {N} test samples; main result: network {Fn.mean():.3f}, reference {Fga.mean():.3f}, BCD {ts['F_bcd'].mean():.3f}", flush=True)

    # 1. reference tightness
    t0 = time.time()
    _, pn, wn, _ = net_out(net, ch, sc)
    inits = O.default_inits(ch, sc, sub(ts["bcd"], idx.numpy()) if False else {k: v[:n_sub] for k, v in ts["bcd"].items()}, n_random=6, gen=torch.Generator().manual_seed(99))
    inits.append((pn.detach(), wn.detach()))                       # a start from the network's own answer
    F2, _, _ = O.ga_reference(ch, sc, inits, steps=2000, lr=0.02); F2 = F2.numpy()
    Fnet_polish, _, _ = O.ga_reference(ch, sc, [(pn.detach(), wn.detach())], steps=800, lr=0.005); Fnet_polish = Fnet_polish.numpy()
    res["reference"] = dict(F_ref_old=float(Fga[:n_sub].mean()), F_ref_longer=float(F2.mean()), gain_from_longer=float((F2 - Fga[:n_sub]).mean()),
                            frac_network_above_old_ref=float((Fn[:n_sub] > Fga[:n_sub] + 1e-9).mean()),
                            net_after_polish=float(Fnet_polish.mean()), net_before_polish=float(Fn[:n_sub].mean()), secs=time.time() - t0)
    print("1. reference tightness:", json.dumps(res["reference"]), flush=True)
    Fstar = np.maximum(F2, Fga[:n_sub])

    # 2. BCD fairness
    t0 = time.time(); best = np.full(n_sub, -1e9)
    for s in range(5):
        sol = O.run_bcd(sc, ch, seeds=np.arange(n_sub) + 50000 + 997 * s)
        best = np.maximum(best, O.score_bcd(sc, ch, sol))
    res["bcd_fairness"] = dict(bcd_one_start=float(ts["F_bcd"][:n_sub].mean()), bcd_best_of_5=float(best.mean()), ref=float(Fstar.mean()),
                               pct_one=float(100 * ts["F_bcd"][:n_sub].mean() / Fstar.mean()), pct_best5=float(100 * best.mean() / Fstar.mean()), secs=time.time() - t0)
    print("2. BCD fairness:", json.dumps(res["bcd_fairness"]), flush=True)

    # 3. independent numpy re-computation of the network's F
    errs = []
    for i in range(min(100, n_sub)):
        cfg = O.cfg_for(sc["ang"][i].numpy(), sc["dist"][i].numpy())
        Hu, Hd, Hr, Hsi = (ch[k][i].numpy() for k in ("Hu", "Hd", "Hr", "Hsi")); p = pn[i].detach().numpy()
        w0 = wn[i].detach().numpy(); s_ = Hsi @ p; w = w0 - s_ * (np.vdot(s_, w0) / np.vdot(s_, s_).real); w /= np.linalg.norm(w)
        g = Hu.conj().T @ w; wu = np.sqrt(cfg.Pu) * g / np.linalg.norm(g); ud = update_ud(p, Hd, cfg.sigma2_d)
        Ru = rate_ul(w, p, wu, Hu, Hr + Hsi, cfg.sigma2_u); Rd = rate_dl(ud, p, Hd, cfg.sigma2_d); Gt, Gr = beampattern_gains(p, w, cfg.target[0], cfg.Nt, cfg.Nr)
        errs.append(abs(math.log(2) * (Ru + Rd) + (O.KAP / cfg.Nt * Gt / cfg.Pd + O.KAP / cfg.Nr * Gr) / float(sc["rho"][i]) - Fn[i]))
    res["numpy_check_max_abs_err"] = float(max(errs)); print("3. numpy re-computation, max |F_torch - F_numpy| =", max(errs), flush=True)

    # 4. out-of-distribution tests (BCD and the reference are recomputed for each)
    ood = {"rho 0.01-0.1 (below trained range)": dict(ang_max=70, du=(5, 20), dd=(50, 150), rho=(0.01, 0.1)),
           "rho 100-1000 (above trained range)": dict(ang_max=70, du=(5, 20), dd=(50, 150), rho=(100, 1000)),
           "angles up to 85 deg": dict(ang_max=85, du=(5, 20), dd=(50, 150), rho=(0.1, 100)),
           "distances 2-40 m / 20-300 m": dict(ang_max=70, du=(2, 40), dd=(20, 300), rho=(0.1, 100))}
    res["ood"] = []
    for name, c in ood.items():
        t0 = time.time(); g = torch.Generator().manual_seed(31337)
        sc2 = sample_scene_ood(300, g, c["ang_max"], c["du"], c["dd"], c["rho"]); ch2 = O.gen_channels(sc2, g)
        sol = O.run_bcd(sc2, ch2); Fb = O.score_bcd(sc2, ch2, sol)
        Fnn, _, _, _ = net_out(net, ch2, sc2)
        Fs, _, _ = O.ga_reference(ch2, sc2, O.default_inits(ch2, sc2, sol), steps=600); Fs = Fs.numpy()
        r = summarize(name, Fnn, Fb, Fs, sc2["rho"].numpy()); r["secs"] = time.time() - t0; res["ood"].append(r)
        print(f"4. OOD {name}: network {r['pct_nn']:.1f}% of reference, BCD {r['pct_bcd']:.1f}%; worst-5% gap network {r['worst5_nn']:.2f} / BCD {r['worst5_bcd']:.2f}; "
              f"network beats BCD on {100 * r['nn_beats_bcd']:.0f}%", flush=True)
    json.dump(res, open(os.path.join(HERE, f"analysis_{tag}.json"), "w"), indent=1)
