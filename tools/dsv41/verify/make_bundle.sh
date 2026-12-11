#!/bin/bash
# make_bundle.sh [out.tgz] [rev=HEAD] (in a git checkout): the code-only bundle of this checkout for a node without git
# access: `git archive` of the revision (tracked files only: no weights, stores, caches, logs or local pd.env). Move it
# to the node by whatever channel the site uses; install it there with install_clean.sh.
HERE=$(cd "$(dirname "$0")" && pwd); cd $HERE/../../.. || exit 1
OUT=${1:-/tmp/sglang-neuron-dsv41.tgz}; REV=${2:-HEAD}
git archive --format=tar.gz --prefix=sglang-neuron/ -o $OUT $REV || exit 1
echo "bundle $OUT $(du -h $OUT | cut -f1) rev $(git rev-parse --short $REV) md5 $(md5sum $OUT | cut -c1-32)"
