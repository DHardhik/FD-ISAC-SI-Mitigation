"""Imperfect-CSI test at N = 16: designs use estimated channels and are scored on the true ones.
Needs artifacts_C_6000_0.pt from run_pilot.py.  usage: python run_csi.py [STEPS]      -> csi_results.json"""
import sys, os, json, math, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":
    import torch
    import nn_online as O

NEG = float("-inf")
SI_SWEEP = [(-30.0, NEG), (-30.0, -80.0), (-30.0, -70.0), (-30.0, -60.0), (-30.0, -50.0), (-30.0, -40.0)]     # (nmse_c dB, nmse_si dB)
C_SWEEP = [(NEG, -70.0), (-40.0, -70.0), (-20.0, -70.0), (-10.0, -70.0)]                                       # (-30, -70) is in SI_SWEEP


def sub(d, n):
    return {k: v[:n] for k, v in d.items()}


def fmt(x):
    return "perfect" if x == NEG else f"{x:g} dB"


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    torch.set_num_threads(8)
    n = 500
    a = torch.load(os.path.join(HERE, "artifacts_C_6000_0.pt"), weights_only=False)
    clean = O.Net(a["D"], skeleton=a["skeleton"]); clean.load_state_dict(a["net"]); clean.eval()
    ts = a["ts"]; sc, cht = sub(ts["scene"], n), sub(ts["ch"], n)
    if "esi" not in cht:                                         # test set saved before the field existed
        cht["esi"] = torch.full((n,), math.sqrt(O.C0.eta_si(60.0)), dtype=O.DT)
    F_or = a["F_ga"][:n]; rho_range = (0.1, 100.0)
    val = O.make_csi_set("C", 500, 777, rho_range, (-45.0, -10.0), (-90.0, -40.0))
    t0 = time.time(); f_rob = os.path.join(HERE, "csi_robust.pt")
    if os.path.exists(f_rob):                                    # reuse the trained robust network
        D = O.make_features(val["chh"], val["scene"], val["extra"])[0].shape[1]
        rob = O.Net(D, 512, 3, True, True); rob.load_state_dict(torch.load(f_rob)); rob.eval(); hist = []; print("loaded trained robust network", flush=True)
    else:
        rob, hist = O.train_online_csi("C", steps, rho_range=rho_range, seed=0, val=val, eval_every=max(500, steps // 12))
        rob.eval(); torch.save(rob.state_dict(), f_rob); print(f"robust network trained in {time.time()-t0:.0f}s", flush=True)

    rows = []
    for gi, (c, s) in enumerate(SI_SWEEP + C_SWEEP):
        g = torch.Generator().manual_seed(5000 + gi)
        chh = O.estimate(cht, c, s, g); t1 = time.time()
        sol = O.run_bcd(sc, chh)
        Fb, Rub = O.score_bcd_csi(sc, chh, cht, sol)
        _, pga, wga = O.ga_reference(chh, sc, O.default_inits(chh, sc, sol), steps=600)
        with torch.no_grad():
            Fga, _, pga_ = O.F_value_csi(pga, wga, chh, cht, sc["rho"])
            Xc, b, vd, uu = O.make_features(chh, sc); p, wr = clean(Xc, b, vd, uu); Fc, _, pcs = O.F_value_csi(p, wr, chh, cht, sc["rho"])
            ex = O.csi_extra(torch.full((n,), -100.0 if c == NEG else c, dtype=O.DT), torch.full((n,), -100.0 if s == NEG else s, dtype=O.DT))
            Xr, b, vd, uu = O.make_features(chh, sc, ex); p2, wr2 = rob(Xr, b, vd, uu); Fr, _, pcr = O.F_value_csi(p2, wr2, chh, cht, sc["rho"])
            used_power = float((p2.abs().pow(2).sum(-1) / O.Pd).mean())
        sir = lambda pc_: float(10 * math.log10(max(pc_["si_res"].mean().item() / O.S2U, 1e-30)))
        row = dict(nmse_user=fmt(c), nmse_si=fmt(s),
                   pct_oracle=dict(bcd=100 * Fb.mean() / F_or.mean(), ga=100 * float(Fga.mean()) / F_or.mean(), nn_clean=100 * float(Fc.mean()) / F_or.mean(),
                                   nn_robust=100 * float(Fr.mean()) / F_or.mean()),
                   F=dict(oracle=float(F_or.mean()), bcd=float(Fb.mean()), ga=float(Fga.mean()), nn_clean=float(Fc.mean()), nn_robust=float(Fr.mean())),
                   uplink_bits_nn=dict(clean=float(pcs["Ru"].mean() / math.log(2)), robust=float(pcr["Ru"].mean() / math.log(2)), bcd=float(Rub.mean())),
                   residual_SI_dB_re_noise=dict(clean=sir(pcs), robust=sir(pcr)), robust_power_used=used_power, secs=time.time() - t1)
        rows.append(row)
        p_ = row["pct_oracle"]
        print(f"user {fmt(c):>9} | SI {fmt(s):>9} | % of oracle F*: BCD {p_['bcd']:6.1f} | GA(est) {p_['ga']:6.1f} | NN clean {p_['nn_clean']:6.1f} | NN robust {p_['nn_robust']:6.1f} "
              f"| NN-robust power {used_power:.2f} | residual SI {row['residual_SI_dB_re_noise']['clean']:6.1f} dB (clean net)", flush=True)
    json.dump(dict(rows=rows, train_hist=hist, steps=steps, n=n), open(os.path.join(HERE, "csi_results.json"), "w"), indent=1)
