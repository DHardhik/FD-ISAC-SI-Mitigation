"""Sum rate against SI power (20-60 dB) at the paper geometry, BCD run to convergence.
usage: NN_NT=16 python w14_si_sweep.py [n_mc]      -> w14_results/si_sweep_N{N}.json"""
import os, sys, json, time
os.environ["W14_MAXIT"] = "1000"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w14_run as W

if __name__ == "__main__":
    import torch
    import nn_online as O
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    N = O.Nt
    n_mc = int(sys.argv[1]) if len(sys.argv) > 1 else {16: 200, 32: 100, 64: 100, 128: 50}[N]
    W.RHO_GRID = [1, 10, 100, 1000, float("inf")]
    O.make_features = W.feats_nogsi
    torch.set_num_threads(8)
    a = torch.load(os.path.join(HERE, f"net_w14_N{N}.pt"), weights_only=False)
    net = O.Net(a["D"]); net.load_state_dict(a["state"]); net.eval()
    t0 = time.time()
    sw, raws, _ = W.stage_sweep(net, n_mc, [20, 30, 40, 50, 60])
    out = dict(N=N, n_mc=n_mc, bcd_max_iter=W.MAXIT, si_levels=[20, 30, 40, 50, 60], sweep=sw, seconds=time.time() - t0)
    json.dump(out, open(os.path.join(W.OUTD, f"si_sweep_N{N}.json"), "w"), indent=1)
    print(f"[N={N}] done in {out['seconds']:.0f}s", flush=True)
