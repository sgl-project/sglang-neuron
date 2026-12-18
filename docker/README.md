# SGLang-Neuron container image

One Dockerfile builds two images from the same commit:

```
  Neuron SDK 2.34.1 container (by digest)
  + SGLang at the pinned commit, its runtime dependencies, torchvision (CPU)
  + SGLang Diffusion's packages (docker/diffusion-requirements.txt)
  + Mooncake's transfer engine 0.3.14, non-CUDA build (docker/import-requirements.txt)
  + sglang_neuron
  + NIXL 1.5.0 with patches/nixl
  + the repository's public part in /opt/sglang-neuron           -> public  (the image that serves)
  + the repository's checkout in /opt/sglang-neuron/src          -> qa      (public's layers, unchanged, plus these)
```

`public` holds no other file of the repository checkout in any layer, so it needs no stripping or flattening: under
/opt/sglang-neuron the gate allows only the repository's public part (README.md, LICENSE, pyproject.toml, docs/,
examples/, sglang_neuron/, the NIXL patches with their README, and tools/glm52/build_latent_store.py, the GLM-5.2 1M
example's weight-store builder; never docker/ or scripts/). The build check proves it the commit's files, and
the build check and the gate prove its sglang_neuron/ the installed package. `qa` is built from `public` and only adds,
so QA runs against exactly the layers that serve.

Neuron publishes the serving image in the Amazon ECR Public Gallery as
[pytorch-inference-sglang-neuron](https://gallery.ecr.aws/neuron/pytorch-inference-sglang-neuron):

```
docker pull public.ecr.aws/neuron/pytorch-inference-sglang-neuron:0.2.0-neuronx-py314-sdk2.34.1-ubuntu26.04
```

That image is the plugin's 0.2.0 release, part of Neuron 2.34.1, one tag for x86_64 and aarch64; this checkout builds
on Neuron SDK 2.34.1. To run an image, see the [container guide](../docs/guides/container.md). The rest of this page
builds the images yourself from a checkout, on the host that runs them (or another Linux host of the same
architecture). The build host needs:

- Linux on x86_64, with GNU coreutils (`build.sh` stops at once without them) and bash 4.2 or later: `build.sh` builds
  for the Docker daemon's own platform, never under emulation, and on the release container only for x86_64 (on
  aarch64, run the published image above, or build on a validation stack of your own, `--stack` below);
- Docker Engine 23.0 or later (its `docker build` is buildx), with either image store: the classic one (overlay2) or
  containerd; the daemon may be local or reached through `DOCKER_HOST`;
- Python 3.11 or later (`build.sh` reads the release pin with `tomllib`) and git;
- about 60 GB free under Docker's root (`build.sh` warns below that) and network access during the build
  ([Build](#build)).

```
git clone <this repository> && cd <checkout> && git checkout <commit>
docker/build.sh            # build both and gate them
```

The images are `sglang-neuron:<tag>` (public) and `sglang-neuron:<tag>-qa`; `build.sh` prints both when it ends, and
writes its logs, the gate's reports (`audit/`) and `versions.json` to `build/image-<tag>-<time>/` in the checkout
(ignored by git). The [container runbook](../docs/guides/container-runbook.md) goes from there to a
serving model (one node, and GPT-OSS-120B or GLM-5.2 in prefill/decode) and a QA run.

## Build

```
docker/build.sh            # build both and gate them
```

`build.sh` exports `HEAD` with `git archive`, so local edits never reach an image, and names the images
`sglang-neuron:<tag>` and `sglang-neuron:<tag>-qa` in the local Docker image store; it pushes nothing. The
Dockerfile's `public` stage runs `docker/check_image.py`, which fails the build unless SGLang and the plugin are
installed packages at the pinned commits, the plugin's torch and torch-neuronx pins hold, and the NIXL the image
imports is the patched build. `docker/verify_images.sh` then reads every layer of both images
(`tools/audit_release_image.sh`): `qa` is `public` plus additions only, no layer of `public` holds the checkout, none of
its own layers holds a build leftover, the image's own content (the plugin, the NIXL notice, any file no package owns)
holds no key or token and, with `--names <file>`, no listed name (one regular expression a line). A key or token in a
published Python package's files (test keys), or a listed name in any package's files (authors' names), is reported
for review rather than failed. The build directory gets the logs, the gate's reports and, written last, `versions.json`:
the commit, the gated images' ids and the versions inside. A build that fails writes no `versions.json`.

| option | |
|---|---|
| `--tag <tag>` | the public image's tag (default `v<version>-<commit>-dev`, `v<version>-<commit>-<stack directory's name>` with `--stack`, or `v<version>-<commit>` with `--release`); the QA image's is `<tag>-qa` |
| `--release` | a release build: needs `--names` and a clean working tree |
| `--names <file>` | the internal-name patterns; optional, required with `--release` (without it the gate says it did not check) |
| `--torch-neuronx <wheel>` | install that torch-neuronx wheel in place of the container's ([below](#moving-to-another-torch-neuronx-build)) |
| `--no-cache` | rebuild every stage instead of reusing Docker's build cache |
| `--out <dir>` | the build directory, which must not exist (default `build/image-<tag>-<time>/` in the checkout) |
| `--stack <dir>` | build on a validation stack instead of the release container: a set of Neuron parts that is not a release, described by a directory of the commit (its `stack.toml`, the Dockerfile of its base image, its `locks/`). `build.sh` checks the whole stack before building, builds its base, then `public` and `qa` on it, and gates them against its `stack.toml`. Refused with `--release`: the images are for validation only. A stack whose `stack.toml` names a `[torch-neuronx]` wheel takes it with `--torch-neuronx`, and its gate accepts no other build |
| `--stack-debs <dir>` | the debs a stack's base installs (the ones its `stack.toml` gives a `sha256`), with a `SHA256SUMS` that lists exactly those; the base's build checks them |

To run the images on other hosts, build them there, copy them (`docker save sglang-neuron:<tag> | ssh <host>
docker load`), or push them to a registry of your own with `docker tag` and `docker push`: `versions.json` names the
ids the gate passed. For a release build (`--release --names <file>`), keep the build directory with the release
record: `versions.json` names the commit and the patterns file's sha256, and `audit/` holds the gate's reports.

### Other builders

`build.sh` is one way to drive the Dockerfile. A builder of its own takes the same inputs, with `--target public` and
`--target qa` (or, where it takes no `--target`, `--build-arg IMAGE=public`; without it, `qa`):

| input | a builder passes | `build.sh` passes |
|---|---|---|
| the checkout | the build context; or, where the build context is not the checkout or loses file modes, `--build-context checkout-archive=<dir> --build-arg SRC=archive`, with `<dir>/checkout.tar` from `git -c tar.umask=0022 archive --format=tar -o <dir>/checkout.tar HEAD` | the build context, a `git archive` of `HEAD` |
| a torch-neuronx wheel (optional) | `--build-context torch-neuronx=<dir>`, `<dir>` holding the one wheel | an empty directory, or the wheel of `--torch-neuronx` |
| the image's labels | `--build-arg SGLANG_NEURON_COMMIT=<commit> --build-arg BUILD_DATE=<date>` | `git rev-parse HEAD` and the build's UTC time |
| a validation stack `<dir>` (relative to the checkout) | first its base, from `<dir>/Dockerfile` with `<dir>` as its build context (or `--build-context manifest=<dir>`), `--build-arg BASE=<stack.toml's [image], in its registry>`, `--build-context debs=<debs dir>` and `--build-arg STACK_SHA256=<stack.toml's sha256>`; then `--build-arg BASE=<that base> --build-arg SDK_PIN=<dir>/stack.toml --build-arg NEURON_SDK=<stack.toml's [stack] name> --build-context locks=<dir>/locks`, and the wheel its `[torch-neuronx]` names as the torch-neuronx context | the same, the debs of `--stack-debs` |

Gate a builder's images as `build.sh` does: `docker/verify_images.sh [--names <file>] [--pin <dir>/stack.toml] <qa>
<public> <base> [<out_dir>]`, with the release pin's `[image]` or the stack's base as `<base>`. The gate refuses a
`qa` that does not reuse `public`'s layers, so a builder that runs them as separate jobs builds `qa` after `public`,
with `public`'s layers as its cache.

The build needs network access: the registry of the base image, which `build.sh` pulls by digest (the release pin's
`[image]` on public.ecr.aws, about 27 GB, pulled anonymously, or with `--stack` the stack's), PyPI, GitHub, PyTorch's
CPU wheel index, NIXL's build dependencies (wrapdb.mesonbuild.com, SourceForge) and, with `--stack`,
efa-installer.amazonaws.com and the base's apt sources. The images themselves need none. On public.ecr.aws an
authorization error means a stale stored login: `docker logout public.ecr.aws`. A stack may name its base by
repository and digest only (`torch-neuronx@sha256:...`); `STACK_REGISTRY=<registry>` then gives the registry it is
pulled from. A stack's base in a private ECR registry needs a login first:

```bash
aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <registry>
```

`patches/nixl/README.md` describes building NIXL alone with no network (`NIXL_REPO`, `NIXL_PACKAGECACHE`).

Every Python dependency the images install, and every tool their wheels are built with, is pinned by version and
sha256 (`docker/requirements-lock.txt`, `docker/torchvision-lock.txt`, `docker/qa-requirements-lock.txt`,
`docker/wheel-build-lock.txt`), so a build resolves nothing. SGLang's own
dependency list is its GPU stack (a CUDA torch, FlashInfer, its CUDA kernels), so the image installs SGLang without
dependencies and locks the list SGLang gives for platforms with their own torch
(`tools/sglang_runtime_requirements.py`), the packages SGLang imports without naming them
(`docker/import-requirements.txt`: triton, and Mooncake's transfer engine for SGLang's Mooncake PD backend) and SGLang Diffusion's packages (`docker/diffusion-requirements.txt`), so the
public image serves SGLang Diffusion's models too; the QA lock adds the QA image's requirements
(`docker/qa-requirements.txt`). The locks are generated, never edited:

```
docker/lock_requirements.sh                           # after moving SGLang's commit or a requirement: the rest stays
docker/lock_requirements.sh --upgrade-package <name>  # move one package (repeatable) to its newest release
docker/lock_requirements.sh --upgrade                 # move every package
docker/lock_requirements.sh --stack <dir>             # a validation stack's locks, on a host of its arch
```

It runs in the base image (with `--stack`, the image the stack's `stack.toml` names, and writes `<dir>/locks/` at the
versions `docker/`'s locks name) and keeps every locked version unless told otherwise: a package moved with
`--upgrade-package` moves as far as the other locked versions allow, so name each dependency that must move with it.
It refuses to replace a package of the base image other than the ones it names with a reason (`BASE_CHANGES` in
`docker/lock_requirements.py`: tokenizers and huggingface-hub, which SGLang's pin needs). Review the diff, then rebuild
and re-test.

## Run

```
docker run --init --ipc=host --cap-add SYS_NICE \
    $(for d in /dev/neuron*; do printf -- '--device %s ' "$d"; done) \
    -v <models>:/models -p 127.0.0.1:30000:30000 \
    sglang-neuron:<tag> python3 -m sglang.launch_server --model-path /models/<model> --host 0.0.0.0 --port 30000 ...
```

- Pass every Neuron device the server uses (the loop above passes all of the host's), as the Neuron container
  documentation describes.
- `--host 0.0.0.0` makes the server reachable from outside its container, and `-p 127.0.0.1:30000:30000` publishes
  it on the host's loopback only (`curl http://127.0.0.1:30000/health`). Publish it on another address only for
  clients that need it.
- `--ipc=host` (or a large `--shm-size`): SGLang's processes exchange tensors through `/dev/shm`, and Docker's
  default is 64 MB.
- A disaggregated (prefill/decode) or multi-node deployment also needs the EFA devices (`--device
  /dev/infiniband/uverbs<N>` for each, with `--cap-add IPC_LOCK --ulimit memlock=-1`) and a network the peers reach each
  other on, usually `--network host`. With `--network host` the container uses the host's network, so `-p` does not
  apply and `--host 0.0.0.0` listens on every interface of the host: give `--host` the address the peers and the
  balancer reach the server on.
- `--init` reaps the server's worker processes, and `docker stop` sends SIGTERM to the server itself (the image has
  no wrapper script in between). Give it time to stop every rank: `docker stop -t 120` (a multi-rank server can take
  longer than the 10 s after which Docker kills it by default), or `--stop-timeout 120` on `docker run`.
- The image sets no Docker health check (the base image's checks a port SGLang does not serve). Probe
  `GET /health` on the server's port instead.
- Prefill and decode servers of a disaggregated deployment must both run this image: the KV transfer uses the patched
  NIXL, whose handshake an unpatched NIXL does not accept. Clients reach the pair through the image's load balancer,
  which sends each request to both halves:
  `python3 -m sglang_neuron.disaggregation.balancer --prefill http://<prefill>:30000 --decode http://<decode>:30000`
  (each model's recipe in `docs/model-recipes/` gives its servers' flags). It needs no Neuron device, so it can run
  in its own container of the image, on any host that reaches both servers:
  `docker run --rm --network host sglang-neuron:<tag> python3 -m sglang_neuron.disaggregation.balancer --prefill ...
  --decode ...`.
  It listens on 127.0.0.1:8000; give it `--host <address>` (and `--port`) for clients on other hosts, and expose it
  only where they need it.
- Mount models and data anywhere but `/workspace` (see Known limitations).
- Keep the compile caches on a persistent mount, or every new container compiles from scratch:
  `-v <cache dir>:/cache -e TORCH_NEURONX_NEFF_CACHE_DIR=/cache/neff -e
  TORCH_NEURONX_HLO_CACHE_DIR=/cache/hlo -e NKI_COMPILE_CACHE_URL=/cache/nki` (the programs, their graphs and the NKI
  kernels). Mount it at the same path every time (the cache path is part of what is compiled, so a cache moved
  elsewhere recompiles), and use one directory per image version. A launch refuses a program or graph cache built
  from other NKI kernel sources or another kernel library version than its own; a cache from another version with the
  same kernels is accepted (torch-neuronx's own cache key covers the rest of what a program is built from).
- The host needs the Neuron driver Neuron SDK 2.34.1 lists (`aws-neuronx-dkms` 2.32.6.0 or later) and, for multi-node
  serving, EFA.
- `docker inspect -f '{{json .Config.Labels}}' sglang-neuron:<tag>` shows what an image was built from: the plugin
  revision, the Neuron SDK and the SGLang commit.

## Known limitations

- **On a host without Neuron devices** (to read `--help`, say), set `TORCH_DEVICE_BACKEND_AUTOLOAD=0
  NEURON_PLATFORM_TARGET_OVERRIDE=trn3 NEURON_LOGICAL_NC_CONFIG=2`: the container's torch-neuronx loads with torch and
  needs a device otherwise.
- **Do not mount a volume at `/workspace`.** The Neuron SDK container this image is built on installs
  torch-neuronx (and torchao-neuron and torchtitan-neuron) in editable mode from `/workspace/torch_neuronx` (and
  `/workspace/torchao_neuron`, `/workspace/torchtitan_neuron`). A volume mounted at `/workspace`, such as `docker run -v $PWD:/workspace ...`, hides
  them, and `import torch_neuronx` then fails with `ModuleNotFoundError`. Mount models, data and work directories
  elsewhere, e.g. `/models` or `/data`. Do not start Python from `/workspace` either: there, `import torch_neuronx`
  finds the checkout directory first and gives an empty namespace package. For torch-neuronx both go away when the
  image installs a torch-neuronx wheel (below); torchao-neuron and torchtitan-neuron stay editable there, and SGLang
  does not use them.

- **Give the container `CAP_SYS_NICE`** (`--cap-add SYS_NICE`) under Docker's default seccomp profile. The base's
  libnuma (2.0.19) asks the kernel for the NUMA policy in a way that profile blocks without it, and then reports NUMA as
  unavailable, so NIXL cannot map its network rails to NUMA nodes.
- **SGLang's `/v1/responses` endpoint is off.** SGLang's runtime set for platforms with their own torch, which the
  image installs, pins `openai==2.6.1` (its GPU requirements ask for 2.8.0), whose types predate the Responses API
  code it ships, so the server logs that it disabled the endpoint at startup. `/v1/chat/completions` and
  `/v1/completions` are unaffected.
- **Do not `pip install`, upgrade or reinstall `nixl` or `nixl-cu13`.** The image's NIXL is the patched build
  (`/usr/share/doc/sglang-neuron/nixl/`); a PyPI wheel replaces it and the disaggregated servers then fail. For the
  same reason, `pip check` reports `nixl 1.5.0 requires nixl-cu12`: NIXL's meta package names both of its CUDA builds,
  and the image holds `nixl-cu13`, the one the meta package imports here.
- **`pip check` lists about 30 `sglang ...` lines**, such as `requires flashinfer-python` and `has requirement
  torch==2.14.1`: SGLang's own requirements are its GPU stack, so the image installs SGLang without them and installs
  its runtime set for other platforms instead (`docker/check_image.py` checks that set at every build).

## Moving to another torch-neuronx build

The image uses the container's own torch-neuronx, the release's build of the 2.14.3.1 line. To build
on a torch-neuronx wheel instead:

```
docker/build.sh --torch-neuronx <path>/torch_neuronx-<version>-cp314-*.whl
```

The `public` stage then uninstalls the container's editable torch-neuronx and installs the wheel (without
dependencies) in site-packages, and `versions.json` records the wheel's name and sha256. `docker/check_image.py` fails
the build if the wheel's requirements are not met or the plugin's torch-neuronx source pins
(`sglang_neuron/backend/torch_pins.py`, `executor_cache.py`, `direct_submit.py`) do not hold on it; update the pins
only after re-validating the new build on Neuron hardware.

## QA

`sglang-neuron:<tag>-qa` is the public image plus the commit's checkout at `/opt/sglang-neuron/src` and the QA
dependencies (`docker/qa-requirements.txt`: pytest and its plugins, lm-eval with its OpenAI-compatible client,
torchmetrics and accelerate). The build proves the checkout's `sglang_neuron/` byte-identical to the installed package.
A server started in the QA image imports the installed package, so do not put the checkout on `PYTHONPATH`: the server
would then run the checkout and compile at its path instead of the shipped one.
