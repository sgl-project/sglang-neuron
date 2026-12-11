# node_env.sh (sourced on a node): the environment of one PD role of DeepSeek-V4.1-Flash, from this checkout.
#   source tools/dsv41/pd/node_env.sh <prefill|decode> || exit 1
# Site paths come from pd.env (load_env.sh: exported, checked); a missing or placeholder setting is an error, there
# are no built-in paths. DSV41_EXTRA_PYTHONPATH: appended (e.g. an import-only overlay a machine lacks in its venv).
# The model packages (dsv41gk, dsv41cp, dsv41pf, dsv41serve) are top-level packages under sglang_neuron/models/dsv41:
# that directory goes first on PYTHONPATH. Both roles take the kernel library from the public nki-library checkout at
# its pinned commit + this branch's patch (NKILIB_SRC, tools/dsv41/third_party/fetch_nkilib.sh), ahead of whatever
# nkilib the SDK's venv bundles: one library version for both roles and for every SDK.
_role=${1:?prefill or decode}
_here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$_here/load_env.sh" || return 1
export DSV41_REPO=${DSV41_REPO:-$(cd "$_here/../../.." && pwd)}
pd_require DSV41_REPO NEURON_ENV SGLANG_SRC MODEL_DIR DSV41_STORE DSV41_HF_INFERENCE DSV41_REF || return 1
pd_require NKILIB_SRC || return 1
[ -f "$NKILIB_SRC/nkilib/__init__.py" ] || { echo "PD_ENV_FAILED: NKILIB_SRC=$NKILIB_SRC is not a nki-library src/nkilib_src (tools/dsv41/third_party/fetch_nkilib.sh)" >&2; return 1; }
if [ "$_role" = prefill ]; then pd_require PF_ROOT || return 1; else pd_require DEC_ROOT || return 1; fi
[ -d "$DSV41_REPO/sglang_neuron/models/dsv41" ] || { echo "PD_ENV_FAILED: DSV41_REPO=$DSV41_REPO has no sglang_neuron/models/dsv41" >&2; return 1; }
[ -f "$NEURON_ENV" ] || { echo "PD_ENV_FAILED: NEURON_ENV=$NEURON_ENV not found" >&2; return 1; }
DSV41_MODELS=$DSV41_REPO/sglang_neuron/models/dsv41
source $NEURON_ENV
export HOME=${HOME:-/root}
# the engines resolve every location from these (models/dsv41/*/paths.py: no built-in paths, unset = error)
export MODEL_DIR DSV41_MODEL=$MODEL_DIR DSV41_STORE DSV41_HF_INFERENCE DSV41_REF
if [ "$_role" = prefill ]; then
  export PYTHONPATH=$DSV41_MODELS:$DSV41_REPO:$NKILIB_SRC:$SGLANG_SRC${DSV41_EXTRA_PYTHONPATH:+:$DSV41_EXTRA_PYTHONPATH}
  export TMPDIR=$PF_ROOT/tmp
else
  export PYTHONPATH=$DSV41_MODELS:$DSV41_REPO:$NKILIB_SRC:$SGLANG_SRC${DSV41_EXTRA_PYTHONPATH:+:$DSV41_EXTRA_PYTHONPATH}
  # dsv41gk.loaders puts DSV41_SRC first on sys.path: it must be this checkout, not an older deployment's src/
  export DSV41_SRC=$DSV41_MODELS
  export TMPDIR=$DEC_ROOT/tmp
fi
export NKI_ENABLE_TRACE_CACHE=0 NEURON_RT_IO_RING_CACHE_SIZE=4
