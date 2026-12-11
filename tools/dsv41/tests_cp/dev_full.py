"""64-rank device: the dsv41cp engine (real path) on the CPU-reference prompts (refout/full/*_t0.pt: exact tail),
as SGLang-like keyed chunk calls (16384-token chunks, then the last call); logits / first token vs the reference.
    DSV41CP_STUB=0 torchrun --nproc-per-node 64 tests_cp/dev_full.py --names fr,code,qa,r301,r1501,agx20k"""
import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
os.environ["DSV41CP_STUB"] = "0"
ap = argparse.ArgumentParser()
ap.add_argument("--names", default="fr,code,qa,r301,r1501,agx20k")
ap.add_argument("--ref-dir", default=os.path.join(os.environ.get("DSV41_TESTDATA", ""), "refout/full"))
ap.add_argument("--repeat", type=int, default=2)
ap.add_argument("--tail", default="0", help="reference tail variant: 0 = exact, 128 = bounded replay (refout/full/*_t128.pt)")
a = ap.parse_args()
from dsv41pf.dist import Dist  # noqa: E402

D = Dist()
torch = D.torch
try:
    import numpy as np

    from dsv41cp import layout as L
    from dsv41cp.engine import PrefillEngineCP

    eng = PrefillEngineCP(dist=D, n_layers=40, log=D.log)
    eng.build_stores(int(os.environ.get("STORE_TOKENS", str(1 << 22))))
    rng = np.random.default_rng(3)
    for nm in a.names.split(","):
        ref = torch.load(os.path.join(a.ref_dir, f"{nm}_t{a.tail}.pt"))
        ids = [int(x) for x in ref["ids"]]
        P = len(ids)
        pages = -(-P // L.GRANULE)
        table = (rng.permutation(eng.pages - 1)[:pages] + 1).astype(np.int32)  # pool pages (page 0 reserved)
        seam = [int(x) for x in os.environ.get("SEAM_K", "").split(",") if x]  # A1 check: prefix calls to S = P - k (512 floor), then the final [S, P)
        for it in range(len(seam) if seam else a.repeat):
            D.barrier()
            t0 = time.time()
            S = 0
            Sf = (P - seam[it]) // L.GRANULE * L.GRANULE if seam else None
            while True:
                n = min(16384, P - S) if Sf is None else (min(16384, Sf - S) if S < Sf else P - S)
                last = S + n >= P
                out = eng.prefill_step(ids[S:S + n], None, table, S, last, key=f"{nm}{it}", ids_full=ids[:S + n])
                if last:
                    break
                S += n
            D.barrier()
            if D.rank == 0:
                lg, rl = out["logits"].float(), ref["logits"].float()
                _l, _r = lg.reshape(-1).double(), rl.reshape(-1).double()  # gate addendum: near-one-hot-robust metrics
                _t5 = len(set(_l.topk(5).indices.tolist()) & set(_r.topk(5).indices.tolist()))
                _pr, _lpr, _lpb = torch.softmax(_r, 0), torch.log_softmax(_r, 0), torch.log_softmax(_l, 0)
                _kl = float((_pr * (_lpr - _lpb)).sum())
                _i100 = _r.topk(100).indices
                _c100 = float(torch.nn.functional.cosine_similarity(_l[_i100], _r[_i100], 0))
                print(f"   {nm} GATE2 top5 {_t5}/5 KL(ref||build) {_kl:.3e} ref_top1_p {float(_pr.max()):.4f} "
                      f"top100_cos {_c100:.6f}", flush=True)
                cos = torch.nn.functional.cosine_similarity(lg.double(), rl.double(), 0)
                cr = eng.small_regions(f"{nm}{it}")["carry_r2"].cpu()
                if nm in os.environ.get("DEVFULL_WDUMP", "").split(","):  # rank 0 window rows for the L0-19 entry analysis
                    try:
                        _sm = eng.small_regions(f"{nm}{it}")
                        _d = {"P": P, "logits": lg.cpu(), **{k: _sm[k].float().cpu() for k in ("win_head", "win_tail", "dspark_win") if k in _sm}}
                        torch.save(_d, os.path.join(os.environ.get("DEVFULL_WDIR", "/tmp"), f"wdump_{nm}_{it}.pt"))
                        print(f"   {nm} WDUMP saved keys {sorted(_d)}", flush=True)
                    except Exception as _e:  # never fail the gate for the dump
                        print(f"   {nm} WDUMP failed: {_e!r}", flush=True)
                cex = bool((cr == ref["carry_r2"].float()).all())
                ccos = float(torch.nn.functional.cosine_similarity(cr.flatten().double(),
                                                                   ref["carry_r2"].float().flatten().double(), 0))
                print(f"   {nm} carry_r2 vs ref: exact {cex} cos {ccos:.6f} (P odd: {P % 2 == 1})", flush=True)
                sm = eng.small_regions(f"{nm}{it}")  # rows i <-> positions max(0, P - 128) + i (the push's convention)
                p0, n = max(0, P - 128), min(P, 128)
                for key, rk, l0 in (("win_tail", "win", 20), ("dspark_win", "dspark_win", 0)):
                    if rk not in ref:
                        continue
                    got = sm[key].float().cpu()[:, :n]
                    want = torch.stack([ref[rk][l0 + j][torch.arange(p0, P) % 136] for j in range(got.shape[0])]).float()
                    pc = torch.nn.functional.cosine_similarity(got, want, -1)  # [layers, n]
                    print(f"   {nm} {key} vs ref (P {P}, {n} positions x {got.shape[0]} layers): cos min {float(pc.min()):.4f} "
                          f"mean {float(pc.mean()):.4f}; positions with cos < 0.9: {int((pc < 0.9).any(0).sum())}", flush=True)
                    bad = (pc < 0.9).nonzero().tolist()
                    if bad and os.environ.get("SMALL_DETAIL") == "1":
                        nrm = lambda x: float(x.norm())  # noqa: E731
                        print(f"   {nm} {key} low (layer, position, cos, |got|, |ref|): " + "; ".join(
                            f"({l0 + l}, {p0 + i}, {float(pc[l, i]):.2f}, {nrm(got[l, i]):.2f}, {nrm(want[l, i]):.2f})"
                            for l, i in bad[:40]), flush=True)
                print(f"== {nm} P={P} iter {it}{f' seam S={Sf}' if seam else ''}: {time.time() - t0:.2f}s first {out['first_token']} ref "
                      f"{ref['first_token']} logits cos {float(cos):.6f} timing {out['timing']}", flush=True)
            eng.release(f"{nm}{it}")
    D.barrier()
    D.log("DEV_FULL_DONE")
except Exception:
    traceback.print_exc(); sys.stdout.flush(); os._exit(1)
os._exit(0)
