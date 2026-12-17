"""Checks how much BCD's iteration cap (100 vs 500) changes its answer at rho = 1 and 100.
usage: NN_NT=128 python w14_bcd_cap.py [N_CH=24]      -> w14_results/bcd_cap_N{N}.json"""
import os, sys, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
from i_config import Cfg
from v_algorithm import solve_fd_isac, alphas_from_varrho
NT = int(os.environ.get("NN_NT", "16"))


def job(a):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    ang, dist, rho, Hu, Hd, Hr, Hsi, seed, eta_si, cap = a
    cfg = Cfg(Nt=NT, Nr=NT, max_iter=cap, target=(float(ang[0]), 7.5, 20.0), ul_user=(float(ang[1]), float(dist[0]), 0.0), dl_user=(float(ang[2]), float(dist[1]), 0.0))
    ch = dict(Hu=Hu, Hd=Hd, Hr=Hr, Hsi=Hsi, H=Hr + Hsi, eta_si=eta_si)
    for k in range(4):
        try:
            with np.errstate(all="ignore"):
                t0 = time.perf_counter()
                o = solve_fd_isac(ch, cfg, a=alphas_from_varrho(float(rho), cfg, "v3", ch), rng=np.random.default_rng(seed + 100003 * k))
            if np.all(np.isfinite(o["p"])) and np.all(np.isfinite(o["w"])):
                return o["p"], o["w"], o["wu"], o["ud"], o["n_iter"], time.perf_counter() - t0
        except Exception:
            pass
    return None


if __name__ == "__main__":
    import torch
    import paper_figs as PF, w14_run as W
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    sc, ch = PF.paper_scene(100, 60, 1060)            # the same channels as the sweep at SI 60 dB; first n used
    out = {}
    for rho in (1.0, 100.0):
        for cap in (100, 500):
            jobs = [(sc["ang"][i].numpy(), sc["dist"][i].numpy(), rho, ch["Hu"][i].numpy(), ch["Hd"][i].numpy(), ch["Hr"][i].numpy(), ch["Hsi"][i].numpy(),
                     7 * 60 + i, float(ch["esi"][i]) ** 2, cap) for i in range(n)]
            with _mp.get_context("spawn").Pool(8) as pool:
                res = pool.map(job, jobs)
            m = np.array([W.metrics_np(ch, i, r[0], r[1], r[2], r[3]) for i, r in enumerate(res) if r is not None])
            its = np.array([r[4] for r in res if r is not None]); dt = np.array([r[5] for r in res if r is not None])
            F = math.log(2) * (m[:, 0] + m[:, 1]) + 16 * (m[:, 4] + m[:, 6]) / rho
            out[f"rho{rho:g}_cap{cap}"] = dict(n=len(m), sum_rate=float((m[:, 0] + m[:, 1]).mean()), tx_target=float(m[:, 4].mean()), tx_dl=float(m[:, 5].mean()),
                                               rx_target=float(m[:, 6].mean()), F=float(F.mean()), iters=float(its.mean()), at_cap=float((its >= cap).mean()), ms=float(dt.mean() * 1e3))
            print(f"N={NT} rho={rho:g} cap={cap}: " + ", ".join(f"{k} {v:.3f}" for k, v in out[f'rho{rho:g}_cap{cap}'].items()), flush=True)
    json.dump(out, open(os.path.join(HERE, "w14_results", f"bcd_cap_N{NT}.json"), "w"), indent=1)
