#!/bin/bash
# make_manifest.sh (in a git checkout): rewrite MANIFEST.md5 = md5 of every tracked file of the DSv4.1 drop
# (sglang_neuron/models/dsv41, tools/dsv41 and the platform files the drop changed), paths relative to the checkout
# root. Run it after staging (git add) and before the commit; the manifest does not list itself.
HERE=$(cd "$(dirname "$0")" && pwd); cd $HERE/../../.. || exit 1
PLATFORM="sglang_neuron/disaggregation/balancer.py sglang_neuron/env_registry.py sglang_neuron/general_plugin.py
sglang_neuron/mem_cache/host_pool.py sglang_neuron/models/catalog.py sglang_neuron/sglang_patches/dsa_platform_adjustments.py
sglang_neuron/sglang_patches/kernel_kv_handoff.py sglang_neuron/sglang_patches/upstream_pins.json"
{ git ls-files sglang_neuron/models/dsv41 tools/dsv41; echo $PLATFORM | tr ' ' '\n'; } | grep -v '^tools/dsv41/verify/MANIFEST.md5$' | sort -u | xargs md5sum > tools/dsv41/verify/MANIFEST.md5
echo "manifest: $(grep -c . tools/dsv41/verify/MANIFEST.md5) files"
