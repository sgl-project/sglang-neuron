"""b2_cmp.py <A dir> <B dir> [name]: bitwise compare of dev_full WDUMPs (all tensors). Exit 1 on any difference."""
import glob, os, sys, torch
A, B = sys.argv[1], sys.argv[2]
names = [sys.argv[3]] if len(sys.argv) > 3 else [os.path.basename(f)[6:].rsplit("_", 1)[0] for f in sorted(glob.glob(f"{A}/wdump_*.pt"))]
bad = 0
for nm in names:
    fa, fb = f"{A}/wdump_{nm}_0.pt", f"{B}/wdump_{nm}_0.pt"
    if not os.path.exists(fb): print(f"B2CMP {nm} MISSING"); bad += 1; continue
    x, y = torch.load(fa, weights_only=False), torch.load(fb, weights_only=False)
    d = [k for k in x if torch.is_tensor(x[k]) and not torch.equal(x[k], y[k])]
    print(f"B2CMP {nm} {'BITWISE' if not d else 'DIFF ' + ','.join(d)}", flush=True); bad += bool(d)
sys.exit(1 if bad else 0)
