#!/bin/bash
# fetch_nkilib.sh <target dir>: the public NKI kernel library (github.com/aws-neuron/nki-library, Apache-2.0) at the
# commit this branch is validated against, with this branch's patch applied (nkilib_dsv41.patch, next to this
# script: the DSv4.1 decode's changes to the library's MoE gate/up projection - weight prefetch, W8A8 activations,
# staged post-processing; one file). Nothing of the library is copied into this repository: the checkout is put on
# PYTHONPATH (NKILIB_SRC = <target dir>/src/nkilib_src in pd.env).
#   NKILIB_OK <path> <commit> patched   the checkout is the pinned commit + exactly the patch (checksum verified)
#   NKILIB_FAILED <reason>, exit 1      anything else; the checkout must not be used
# Read-only network access to GitHub. A target that already is the pinned commit + the patch is left as it is; a
# pinned checkout is patched in place; a checkout with any other local change under src/nkilib_src is refused.
PIN=7c9c5314a94c4e78c706d62c0237f6bfbcd8df3e   # main, 2026-11-30 (adds models/glm53_trn2/giga_kernel)
# the patched file and its sha256 after the patch
PF=src/nkilib_src/nkilib/experimental/kimi_k3/situ_moe_kernel/core/moe/moe_tkg/mlp_tkg_gate_up_projection.py
PSUM=9c6d7dba59a295a90ac6a77d313d7592ee86692cf8f19d077c3c6590449e405f
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PATCH=$HERE/nkilib_dsv41.patch
fail() { echo "NKILIB_FAILED $*"; exit 1; }
T=${1:?target directory}
[ -s "$PATCH" ] || fail "no patch file $PATCH"
if [ -d "$T/.git" ]; then
  have=$(git -C "$T" rev-parse HEAD 2>/dev/null)
  [ "$have" = "$PIN" ] || { git -C "$T" fetch -q origin && git -C "$T" checkout -q --detach $PIN; } || fail "cannot move $T to $PIN"
else
  git clone -q https://github.com/aws-neuron/nki-library "$T" && git -C "$T" checkout -q --detach $PIN || fail "clone"
fi
[ "$(git -C "$T" rev-parse HEAD)" = "$PIN" ] || fail "$T is not at $PIN"
sum() { sha256sum "$T/$PF" 2>/dev/null | cut -d' ' -f1; }
changed=$(git -C "$T" status --porcelain -- src/nkilib_src | awk '{print $2}')
if [ -z "$changed" ]; then
  git -C "$T" apply --check "$PATCH" || fail "the patch does not apply to $PIN"
  git -C "$T" apply "$PATCH" || fail "applying the patch"
elif [ "$changed" != "$PF" ]; then
  fail "$T has local changes other than the patch: $(echo $changed | head -c 300)"
fi
[ "$(sum)" = "$PSUM" ] || fail "$PF is not the patched file (sha256 $(sum), expected $PSUM)"
[ "$(git -C "$T" status --porcelain -- src/nkilib_src | awk '{print $2}')" = "$PF" ] || fail "unexpected changes in $T"
echo "NKILIB_OK $T/src/nkilib_src $PIN patched"
