#!/bin/bash
# install_clean.sh <source> <target dir> (on a node or the dev box): install this checkout's CODE into a fresh
# directory, next to (never over) an existing deployment, and verify it.
#   <source>      a git checkout of the branch (its HEAD is exported: tracked files only), or a bundle made by
#                 make_bundle.sh
#   <target dir>  must not exist or be empty; the checkout becomes <target dir>/sglang-neuron
# Then: every DSv4.1 file is checked against tools/dsv41/verify/MANIFEST.md5, the tree is scanned for data / binary
# files (none belong to it), tools/dsv41/pd/pd.env is created from the example with DSV41_REPO set, and the next
# steps are printed. Nothing is fetched or sent anywhere; weights, stores, the token map and compile caches are
# node-local and are NOT part of this (README "Prerequisites").
set -e
SRC=${1:?source: a git checkout or a make_bundle.sh bundle}; T=${2:?target directory}
[ -e "$T" ] && [ -n "$(ls -A "$T" 2>/dev/null)" ] && { echo "INSTALL_FAILED $T exists and is not empty"; exit 1; }
mkdir -p "$T"; T=$(cd "$T" && pwd); R=$T/sglang-neuron
if [ -d "$SRC" ]; then
  git -C "$SRC" rev-parse --git-dir > /dev/null 2>&1 || { echo "INSTALL_FAILED $SRC is not a git checkout"; exit 1; }
  git -C "$SRC" archive --format=tar --prefix=sglang-neuron/ HEAD | tar xf - -C "$T"
  REV=$(git -C "$SRC" rev-parse --short HEAD)
else
  tar xzf "$SRC" -C "$T"; REV=bundle:$(md5sum "$SRC" | cut -c1-8)
fi
[ -f $R/tools/dsv41/verify/MANIFEST.md5 ] || { echo "INSTALL_FAILED no manifest in $R"; exit 1; }
(cd $R && md5sum -c --quiet tools/dsv41/verify/MANIFEST.md5) || { echo "INSTALL_FAILED manifest mismatch"; exit 1; }
n=$(grep -c . $R/tools/dsv41/verify/MANIFEST.md5)
bad=$(cd $R && find sglang_neuron/models/dsv41 tools/dsv41 -type f \( -name '*.pt' -o -name '*.npy' -o -name '*.npz' -o -name '*.safetensors' \
  -o -name '*.bin' -o -name '*.neff' -o -name '*.pkl' -o -name '*.tgz' -o -name '*.log' -o -name '*.bak*' -o -size +1M \))
[ -z "$bad" ] || { echo "INSTALL_FAILED data / large files in the tree: $bad"; exit 1; }
M=$R/sglang_neuron/models/dsv41
E=$R/tools/dsv41/pd/pd.env
sed "s|^DSV41_REPO=.*|DSV41_REPO=$R|" $R/tools/dsv41/pd/pd.env.example > $E
echo "INSTALL_OK $R rev $REV: $n manifest files verified"
echo "  dsv41cp $(cd $M && find dsv41cp -name '*.py' | sort | xargs cat | md5sum | cut -c1-8) dsv41pf $(cd $M && find dsv41pf -name '*.py' | sort | xargs cat | md5sum | cut -c1-8)" \
     "dsv41gk $(cd $M && find dsv41gk -name '*.py' | sort | xargs cat | md5sum | cut -c1-8) dsv41serve $(cd $M && find dsv41serve -name '*.py' | sort | xargs cat | md5sum | cut -c1-8)"
cat <<NEXT
next:
  1. edit $E: replace every "<...>" placeholder a script you run needs and check the paths (the scripts have no
     built-in paths and refuse a missing or placeholder setting)
  2. host check:   python3 $R/tools/dsv41/verify/host_check.py
  3. dev box:      $R/tools/dsv41/tests_cp/gate_devbox.sh   (REF_WDIR=<the release build's dumps>)
  4. PD pair:      install to the SAME path on both nodes, then $R/tools/dsv41/pd/fresh_pd.sh <tag> from the driver
  (tools/dsv41/README.md, "Verifying a clean checkout")
NEXT
