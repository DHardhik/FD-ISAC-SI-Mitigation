"""Runs one BCD solve for w15_review.py and w15_detect.py, from a chosen start:
  'random' (seeded), 'radar' (radar-only design), 'comm' (communication-only design) or 'given' (e.g. the network's output).
Also computes a range-velocity map for the detection test. Kept free of PyTorch for fast worker start-up."""
import os, time
import numpy as np
from i_config import Cfg
from v_algorithm import solve_fd_isac, alphas_from_varrho
from vii_baselines import radar_only, comm_only, complete_baseline

NT = int(os.environ.get("NN_NT", "16"))
MAXIT = int(os.environ.get("W14_MAXIT", "1000"))


def det_job(args):
    """range-velocity map of one design on one channel (as Fig. 8 of [1]); returns (r_hat, v_hat, peak power over the second-strongest
    cell outside the target's neighbourhood is not needed here)"""
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    from vi_sensing import simulate_rx_stream, range_doppler_map, estimate_peak
    ang, dist, Hu, Hd, Hr, Hsi, eta_si, p, w, seed = args
    cfg = Cfg(Nt=NT, Nr=NT, target=(float(ang[0]), 7.5, 20.0), ul_user=(float(ang[1]), float(dist[0]), 0.0), dl_user=(float(ang[2]), float(dist[1]), 0.0))
    ch = dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=eta_si)
    w = w / np.linalg.norm(w); p = p / np.linalg.norm(p) * np.sqrt(cfg.Pd)
    g = Hu.conj().T @ w; wu = np.sqrt(cfg.Pu) * g / np.linalg.norm(g)
    s, sd = simulate_rx_stream(ch, w, p, wu, cfg, rng=np.random.default_rng(int(seed)))
    Pm, r_ax, v_ax = range_doppler_map(s, sd, cfg, n_range=10)
    r_hat, v_hat, _ = estimate_peak(Pm, r_ax, v_ax)
    return float(r_hat), float(v_hat)


def job(args):
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(1)
    except Exception:
        pass
    ang, dist, rho, Hu, Hd, Hr, Hsi, seed, eta_si, mode, init = args
    cfg = Cfg(Nt=NT, Nr=NT, max_iter=MAXIT, target=(float(ang[0]), 7.5, 20.0), ul_user=(float(ang[1]), float(dist[0]), 0.0),
              dl_user=(float(ang[2]), float(dist[1]), 0.0))
    ch = dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=eta_si)
    a = alphas_from_varrho(float(rho), cfg, "v3", ch)
    st = None
    if mode in ("radar", "comm"):
        d = complete_baseline(ch, cfg, *(radar_only(cfg) if mode == "radar" else comm_only(cfg)))
        st = dict(p=d["p"], w=d["w"], wu=d["wu"], ud=d["ud"])
    elif mode == "given":
        st = init
    for k in range(4):
        t0 = time.perf_counter()
        try:
            with np.errstate(all="ignore"):
                o = solve_fd_isac(ch, cfg, a=a, init=st if k == 0 else None, rng=np.random.default_rng(int(seed) + 100003 * k))
            if np.all(np.isfinite(o["p"])) and np.all(np.isfinite(o["w"])):
                return o["p"], o["w"], o["n_iter"], time.perf_counter() - t0, k
        except Exception:
            pass
    return None
