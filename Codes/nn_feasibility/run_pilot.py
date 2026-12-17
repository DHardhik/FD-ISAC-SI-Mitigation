"""Earlier main run (before w14_run.py): trains the network and compares it with BCD on random scenarios.
usage: python run_pilot.py SCEN STEPS [SEED] [N_TEST]      e.g. python run_pilot.py C 6000 0 1000  -> artifacts_C_6000_0.pt"""
import sys, os, json, time, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "Main_Codes")); sys.path.insert(0, HERE)
import numpy as np
import multiprocessing as _mp
if _mp.current_process().name == "MainProcess":      # spawned BCD workers must not import torch
    import torch
    import nn_online as O


def bucket_report(name, F, Fstar, rho):
    out = {}
    for lo, hi in ((0.1, 1), (1, 10), (10, 100.01)):
        m = (rho >= lo) & (rho < hi)
        out[f"{lo:g}-{hi:g}"] = dict(n=int(m.sum()), F=float(F[m].mean()), gap=float((Fstar - F)[m].mean()))
    return out


if __name__ == "__main__":
    scen, steps = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    n_test = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    opts = sys.argv[5:]
    pool = int(opts[opts.index("--pool") + 1]) if "--pool" in opts else None
    skel = "--noskel" not in opts
    dropg = "--dropgsi" in opts
    tag = (f"N{O.Nt}_" if O.Nt != 16 else "") + f"{scen}_{steps}_{seed}" + (f"_pool{pool}" if pool else "") + ("" if skel else "_noskel") + ("_dropgsi" if dropg else "")
    rho_range = (0.1, 100.0)
    torch.set_num_threads(8)
    t0 = time.time()
    gv = torch.Generator().manual_seed(777)
    sv = O.sample_scene(500, scen, gv, rho_range); val = dict(scene=sv, ch=O.gen_channels(sv, gv))
    ts = O.make_testset(scen, n_test, seed=424242, rho_range=rho_range)
    print(f"[{scen}] test set: {n_test} samples, BCD {ts['bcd']['dt'].mean()*1e3:.0f} ms/solve, {ts['bcd']['n_iter'].mean():.1f} iterations ({time.time()-t0:.0f}s)", flush=True)
    # reference: multi-start gradient ascent (BCD's answer is one of the starts, so F* >= F_bcd as scored with exact null)
    t1 = time.time()
    Fga, pga, wga = O.ga_reference(ts["ch"], ts["scene"], O.default_inits(ts["ch"], ts["scene"], ts["bcd"]), steps=600)
    Fga = Fga.numpy(); rho = ts["scene"]["rho"].numpy(); Fb = ts["F_bcd"]
    print(f"[{scen}] reference F* (multi-start gradient ascent): mean {Fga.mean():.3f} vs BCD {Fb.mean():.3f}  ({time.time()-t1:.0f}s)", flush=True)
    # network
    net, hist = O.train_online(scen, steps, rho_range=rho_range, seed=seed, val=val, eval_every=max(500, steps // 12), pool_size=pool, skeleton=skel, drop_gsi=dropg)
    ev = O.evaluate(net, ts); Fn = ev["F"]
    x1 = O.make_features(ts["ch"], ts["scene"]); t2 = time.perf_counter()
    with torch.no_grad():
        for i in range(200):
            net(x1[0][i:i + 1], x1[1][i:i + 1], x1[2][i:i + 1], x1[3][i:i + 1])
    infer_ms = (time.perf_counter() - t2) / 200 * 1e3
    gap_n, gap_b = Fga - Fn, Fga - Fb
    res = dict(scen=scen, steps=steps, seed=seed, n_test=n_test,
               F=dict(bcd=float(Fb.mean()), ga=float(Fga.mean()), nn=float(Fn.mean())),
               gap_to_ga=dict(bcd=float(gap_b.mean()), nn=float(gap_n.mean())),
               pct_of_ga=dict(bcd=float(100 * Fb.mean() / Fga.mean()), nn=float(100 * Fn.mean() / Fga.mean())),
               worst5_gap=dict(bcd=float(np.percentile(gap_b, 95)), nn=float(np.percentile(gap_n, 95))),
               nn_beats_bcd_frac=float((Fn > Fb).mean()),
               buckets=dict(bcd=bucket_report("bcd", Fb, Fga, rho), nn=bucket_report("nn", Fn, Fga, rho)),
               timing_ms=dict(bcd=float(ts["bcd"]["dt"].mean() * 1e3), nn_single=infer_ms, nn_batch_per_sample=ev["batch_s"] / n_test * 1e3),
               history=hist, total_s=time.time() - t0)
    res["tag"] = tag; res["frac_nn_above_ga"] = float((Fn > Fga + 1e-9).mean())
    json.dump(res, open(os.path.join(HERE, f"pilot_{tag}.json"), "w"), indent=1)
    torch.save(dict(net=net.state_dict(), D=x1[0].shape[1], skeleton=skel, ts=ts, F_ga=Fga, p_ga=pga, w_ga=wga, F_nn=Fn), os.path.join(HERE, f"artifacts_{tag}.pt"))
    print("\n=== RESULT ===")
    print(f"F:  BCD {Fb.mean():.3f} | network {Fn.mean():.3f} | reference F* {Fga.mean():.3f}")
    print(f"network is at {res['pct_of_ga']['nn']:.1f}% of F*, BCD at {res['pct_of_ga']['bcd']:.1f}% of F*; network beats BCD on {100*res['nn_beats_bcd_frac']:.0f}% of samples")
    print(f"gap to F* (nats): mean network {gap_n.mean():.3f} / BCD {gap_b.mean():.3f}; worst 5%: network {res['worst5_gap']['nn']:.2f} / BCD {res['worst5_gap']['bcd']:.2f}")
    print("per rho bucket (gap to F*):", {k: (round(res['buckets']['nn'][k]['gap'], 2), round(res['buckets']['bcd'][k]['gap'], 2)) for k in res['buckets']['nn']}, "[network, BCD]")
    print(f"speed: BCD {res['timing_ms']['bcd']:.0f} ms | network {infer_ms:.2f} ms single, {res['timing_ms']['nn_batch_per_sample']:.3f} ms batched   (total run {res['total_s']:.0f}s)")
