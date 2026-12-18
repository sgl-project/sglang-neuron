#!/usr/bin/env bash
# docker/build.sh: build the SGLang-Neuron public and QA images on this host from one commit of this repository, and
# gate them. It pushes nothing: the images stay in the local Docker image store.
#
#   docker/build.sh [--tag <tag>] [--release --names <file>] [--torch-neuronx <wheel>] [--no-cache] [--out <dir>]
#                   [--stack <dir> [--stack-debs <dir>]]
#
#   --tag <tag>                   name the images sglang-neuron:<tag> and sglang-neuron:<tag>-qa. Default
#                                 v<version>-<commit> for --release, v<version>-<commit>-<stack> with --stack,
#                                 v<version>-<commit>-dev otherwise
#   --release                     a release build: needs --names and a clean working tree
#   --names <file>                the internal-name patterns, one regular expression a line (# comments), outside the
#                                 repository: the gate fails on a listed name in our own content. Optional (the
#                                 gate then says it did not check), required with --release
#   --torch-neuronx <wheel>       install this torch_neuronx-*.whl in place of the Neuron SDK container's own build
#   --no-cache                    build every stage again instead of reusing Docker's build cache
#   --out <dir>                   where the logs, the gate's reports and versions.json go; must not exist (default
#                                 build/image-<tag>-<time>/ in the checkout)
#   --stack <dir>                 build on a validation stack, a set of Neuron parts that is not a release, in place
#                                 of the release container: a directory of the commit with the stack's manifest
#                                 (stack.toml), the Dockerfile of its base image and its locks (locks/). Never with
#                                 --release
#   --stack-debs <dir>            the debs the stack's base installs (the ones its stack.toml gives a sha256), with a
#                                 SHA256SUMS that lists exactly those; the base's build checks them
#   STACK_REGISTRY=<registry>     the registry of a stack's base image when its stack.toml names the image by repository
#                                 and digest only
#
# A build, for the Docker daemon's own platform (linux/amd64 on an x86_64 host, linux/arm64 on aarch64), natively:
# 1. a clean export of HEAD (`git archive`), so the images hold the commit's files only, never local edits or
#    untracked files;
# 2. `docker build --target public`, the image users run, then `--target qa`, the same layers plus the
#    repository's checkout and the QA dependencies (docker/Dockerfile; its build-time check is docker/check_image.py).
#    The release pin (or the stack's manifest) must be for the daemon's platform. With --stack, the stack is checked
#    before anything is built, then its base is built, installing exactly the debs its stack.toml names, and tagged
#    sglang-neuron-stack:<stack>-<hash of its stack.toml and Dockerfile>; public and qa are built on that base with the
#    stack's locks and checked against its stack.toml;
# 3. docker/verify_images.sh, from the same export (the commit's own gate): the QA image is the public image plus
#    additions only, the checkout's sglang_neuron/ is the shipped one byte for byte, no layer of the public image holds
#    the checkout, none of its own layers a build leftover, the Neuron SDK is the release pin's (or the stack's), and,
#    with --names, none of our own content a listed name;
# 4. versions.json in the build directory, written last: the commit, the images the gate passed (by id), the versions
#    the release notes quote, and how the build was made. A build that fails anywhere leaves none.
# Exit status 0 when every step passes.
set -euo pipefail

die() { echo "[build] $*" >&2; exit 1; }
# the usage block of the header: from the first command line to the blank comment line after the options
usage() { sed -n '/^#   docker\/build.sh/,/^# A build/p' "$0" | sed '$d; s/^# \{0,1\}//'; exit "${1:-0}"; }
readonly TAG_RE='^[A-Za-z0-9_][A-Za-z0-9_.-]{0,124}$'  # leaves room for -qa in docker's 128 characters
readonly REPO=sglang-neuron

# the build and its gate are written for GNU coreutils (realpath -e and -m, sha256sum) and bash 4.2: on macOS or a BSD,
# where realpath has no -e and date no -d, say so here rather than "no such file" for --names or a failure mid-build
if ! { realpath -e / && date -u -d @0; } >/dev/null 2>&1 || (( BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] < 402 )); then
    die "needs a Linux host with GNU coreutils and bash 4.2 or later (docker/README.md lists the rest)"
fi

TAG="" RELEASE=0 NAMES="" TORCH_NEURONX="" NO_CACHE=0 OUT="" STACK="" STACK_DEBS=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --release) RELEASE=1; shift ;;
        --no-cache) NO_CACHE=1; shift ;;
        --tag|--names|--torch-neuronx|--out|--stack|--stack-debs)
            [[ $# -ge 2 && -n $2 && $2 != --* ]] || die "$1 needs a value"
            case $1 in
                --tag) TAG=$2 ;; --out) OUT=$2 ;;
                --names) NAMES=$(realpath -e "$2") || die "--names $2: no such file" ;;
                --torch-neuronx) TORCH_NEURONX=$(realpath -e "$2") || die "--torch-neuronx $2: no such file" ;;
                --stack|--stack-debs)
                    [[ -d $2 ]] || die "$1 $2: no such directory"
                    if [[ $1 == --stack ]]; then STACK=$(realpath -e "$2"); else STACK_DEBS=$(realpath -e "$2"); fi ;;
            esac
            shift 2 ;;
        -h|--help) usage ;;
        *) echo "[build] unknown argument $1" >&2; usage 2 >&2 ;;
    esac
done
# a validation stack is not a release: no release is ever built on one
if (( RELEASE )) && [[ -n ${STACK} ]]; then
    die "a validation stack is never a release: --release builds on the release pin's container only"
fi
[[ -n ${STACK} || -z ${STACK_DEBS} ]] || die "--stack-debs goes with --stack"
command -v docker >/dev/null || die "needs docker"
docker info >/dev/null 2>&1 || die "cannot reach the docker daemon (docker info fails)"
# the images are built and run for the daemon's own platform, never emulated: NIXL is a C++ build, and the gate runs
# the images
arch=$(docker info -f '{{.Architecture}}' 2>/dev/null) || true
case ${arch} in
    x86_64) PLATFORM=linux/amd64 ;;
    aarch64) PLATFORM=linux/arm64 ;;
    *) die "the Docker daemon runs on ${arch:-an unnamed architecture}: the images build on x86_64 or aarch64" ;;
esac
readonly PLATFORM
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null) \
    || die "build.sh builds from a git checkout of this repository"
COMMIT=$(git -C "${ROOT}" rev-parse HEAD)
readonly ROOT COMMIT
# the stack's path in the commit, whose export the build reads it from
if [[ -n ${STACK} ]]; then
    [[ ${STACK} == "${ROOT}"/* ]] || die "--stack ${STACK} is not a directory of this checkout"
    STACK=${STACK#"${ROOT}/"}
fi
readonly STACK STACK_DEBS
python3 -c 'import tomllib' 2>/dev/null || die "needs Python 3.11 or later on the build host (tomllib)"
# the build passes --build-context, which only buildx's `docker build` (Docker Engine 23.0 on) takes: before 23.0,
# `docker buildx version` passes and `docker build` is still the legacy builder, which rejects the flag. The help is
# read whole, not piped to grep -q, whose early exit could fail the pipeline (pipefail) on docker's SIGPIPE, and with
# DOCKER_BUILDKIT=1 as the build runs: with DOCKER_BUILDKIT=0 in the environment, any Docker shows the legacy help
[[ $(DOCKER_BUILDKIT=1 docker build --help 2>&1) == *--build-context* ]] \
    || die "needs Docker Engine 23.0 or later (docker build is buildx)"
VERSION=$(git -C "${ROOT}" show "${COMMIT}:pyproject.toml" \
    | python3 -c 'import sys, tomllib; print(tomllib.loads(sys.stdin.read())["project"]["version"])')
readonly VERSION
if (( RELEASE )); then
    TAG=${TAG:-v${VERSION}-${COMMIT:0:8}}
    [[ -n ${NAMES} ]] || die "--release needs --names <file>: a release is checked for internal names"
elif [[ -n ${STACK} ]]; then
    TAG=${TAG:-v${VERSION}-${COMMIT:0:8}-${STACK##*/}}
else
    TAG=${TAG:-v${VERSION}-${COMMIT:0:8}-dev}
fi
readonly TAG
[[ ${TAG} =~ ${TAG_RE} ]] || die "--tag ${TAG} is not a valid image tag ([A-Za-z0-9_][A-Za-z0-9_.-]*, at most 125)"
if [[ -n ${TORCH_NEURONX} && ! ${TORCH_NEURONX##*/} =~ ^torch_neuronx-.*\.whl$ ]]; then
    die "--torch-neuronx takes a torch_neuronx-*.whl, not ${TORCH_NEURONX##*/}"
fi
CLEAN=True
if [[ -n $(git -C "${ROOT}" status --porcelain) ]]; then
    CLEAN=False
    # the images are HEAD's either way; a released image must also be a commit nobody has to guess at
    (( RELEASE == 0 )) || die "the working tree has changes: commit them (or stash them) before --release"
    echo "[build] the working tree has changes; the images are built from HEAD ${COMMIT:0:8} only" >&2
fi
readonly PUBLIC="${REPO}:${TAG}" QA="${REPO}:${TAG}-qa"

# one directory per run, so a rebuild of the same commit keeps its own logs and reports
# one clock reading: the label's date (2026-11-11T21:30:00Z) and, without its - and :, the directory's
# (20261111T213000Z)
BUILD_DATE=$(date -u +%Y-%m-%dT%H:%M:%SZ)
readonly BUILD_DATE
OUT=$(realpath -m "${OUT:-${ROOT}/build/image-${TAG}-${BUILD_DATE//[-:]/}}")
readonly OUT
[[ ! -e ${OUT} ]] || die "${OUT} exists; give another --out"
mkdir -p "${OUT}"
# two builds of one tag would retag each other's images between their build and their gate
if command -v flock >/dev/null; then
    exec 9>"${TMPDIR:-/tmp}/sglang-neuron-build.$(printf %s "${PUBLIC}" | sha256sum | cut -c1-16).lock"
    flock -n 9 || die "another build of ${PUBLIC} is running"
fi
# the build context, and the torch-neuronx one: that one wheel when given, else empty (the container's own build)
CONTEXT=$(mktemp -d) TORCH_NEURONX_CONTEXT=$(mktemp -d)
readonly CONTEXT TORCH_NEURONX_CONTEXT
trap 'rm -rf "${CONTEXT}" "${TORCH_NEURONX_CONTEXT}"' EXIT
# tar.umask 0022: git archive writes 0664 / 0775 by default (tar.umask 0002), which a root tar (CI, docker-in-docker)
# and a umask-0002 user (Amazon Linux's ec2-user) keep, and the public image's documentation must be 0644 / 0755
git -C "${ROOT}" -c tar.umask=0022 archive "${COMMIT}" | tar -x -C "${CONTEXT}"
# --names is read here, with the gate's own reader, rather than only by the gate after the hour-long build: a directory,
# a pattern that is no regular expression, or a file with no pattern (which would pass as "names checked") stops here
if [[ -n ${NAMES} ]]; then
    count=$(python3 - "${CONTEXT}/tools" "${NAMES}" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from audit_release_image import read_names
try:
    print(len(read_names(sys.argv[2])))
except (OSError, ValueError) as error:
    sys.exit(f"[build] {error}")
PY
    ) || die "--names ${NAMES} is not a patterns file the gate can use"
    echo "[build] --names: ${count} patterns" >&2
fi
# The release pin, or with --stack the stack's stack.toml, read with the image check's own loader
# (sglang_neuron/release/neuron_sdk.py), so a manifest or stack the build would fail on stops it before an hour of
# building. Prints the image the build pulls.
if [[ -n ${STACK} && ! ( -f ${CONTEXT}/${STACK}/stack.toml && -f ${CONTEXT}/${STACK}/Dockerfile ) ]]; then
    die "--stack ${STACK}: the commit has no stack.toml or no Dockerfile there (the images are HEAD's)"
fi
FROM_IMAGE=$(python3 - "${CONTEXT}" "${PLATFORM}" "${STACK}" "${STACK_DEBS}" "${TORCH_NEURONX}" "${RELEASE}" <<'PY'
import hashlib, re, sys, tomllib
from pathlib import Path

context, platform, stack, debs, wheel, release_build = Path(sys.argv[1]), *sys.argv[2:]
sys.path.insert(0, str(context))
from sglang_neuron.release import neuron_sdk


def load(path: str):
    try:
        return neuron_sdk.load(str(context / path))
    except (KeyError, TypeError, ValueError) as error:  # a TOML syntax error is a ValueError too
        sys.exit(f"[build] {path} is no manifest the image check can read: {type(error).__name__}: {error}")


def by_digest(sdk) -> str:
    return sdk.image_reference.rsplit(":", 1)[0] + "@" + sdk.image_digest


def dockerfile_base(path: str):
    found = re.search(r"^ARG BASE=(\S+)$", (context / path).read_text(), re.M)
    return found and found.group(1)


def sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unrecorded(table: dict, path: str = ""):
    """The dotted keys of the manifest's empty values, the ones still to be read from their artifacts."""
    for key, value in table.items():
        key = key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else f'"{key}"'
        if isinstance(value, dict):
            yield from unrecorded(value, f"{path}{key}.")
        elif value == "":
            yield path + key


release = load("sglang_neuron/release/neuron_sdk.toml")
unpublished = [part.name for part in (*release.wheels.values(), *release.debs.values(), release.driver) if not part.url]
# the values the release publishes with its files (a file's sha256, the container's digest), empty until it has
pending = list(unrecorded(tomllib.loads((context / "sglang_neuron/release/neuron_sdk.toml").read_text())))
if release_build == "1" and (unpublished or pending or not release.notes):
    what = [f"{', '.join(unpublished)} without a published file"] if unpublished else []
    what += [f"no value yet for {', '.join(pending)}"] if pending else []
    what += [] if release.notes else ["no release notes"]
    sys.exit(f"[build] --release: neuron_sdk.toml's {release.release} is not published ({'; '.join(what)}): "
             "pin the published release")
if not stack:
    base = dockerfile_base("docker/Dockerfile")
    if base != by_digest(release):
        sys.exit(f"[build] Dockerfile BASE {base} is not neuron_sdk.toml's {by_digest(release)}")
    if f"linux/{release.arch}" != platform:
        sys.exit(f"[build] the release pin is for linux/{release.arch}, and this Docker daemon builds {platform}: "
                 f"build on a linux/{release.arch} host, or on a validation stack for {platform} (--stack <dir>)")
    print(base)
    sys.exit()

sdk = load(f"{stack}/stack.toml")
if sdk.is_release:
    sys.exit(f"[build] --stack {stack}: its stack.toml is a release's manifest ([release]), not a validation stack's")
problems = []
if f"linux/{sdk.arch}" != platform:
    problems.append(f"the stack is for linux/{sdk.arch}, and this Docker daemon builds {platform}: build it on a "
                    f"linux/{sdk.arch} host")
manifest = tomllib.loads((context / stack / "stack.toml").read_text())
missing = list(unrecorded(manifest))
if missing:
    problems.append(f"stack.toml is a draft, these values are not recorded yet: {', '.join(missing)}")
base = dockerfile_base(f"{stack}/Dockerfile")
if base != by_digest(sdk):
    problems.append(f"its Dockerfile's BASE {base} is not stack.toml's {by_digest(sdk)}")
locks = [lock.name for lock in sorted((context / "docker").glob("*-lock.txt"))
         if not (context / stack / "locks" / lock.name).is_file()]
if locks:
    problems.append(f"it has no locks/{', locks/'.join(locks)}: write them in its base, on a linux/{sdk.arch} host, "
                    f"with docker/lock_requirements.sh --stack {stack}")
installs = [deb.name for deb in sdk.debs.values() if deb.sha256]
if installs and not debs:
    problems.append(f"its base installs {', '.join(installs)}: give their debs with --stack-debs <dir> (and their "
                    "SHA256SUMS)")
elif debs and not installs:
    problems.append("its base installs no deb: --stack-debs gives it nothing to install")
elif debs:
    sums = Path(debs, "SHA256SUMS")
    if not sums.is_file():
        problems.append(f"--stack-debs {debs} has no SHA256SUMS")
    elif ({f[0] for f in map(str.split, sums.read_text().splitlines()) if len(f) == 2 and f[1].endswith(".deb")}
          != {deb.sha256 for deb in sdk.debs.values() if deb.sha256}):
        problems.append(f"--stack-debs {debs}: its SHA256SUMS lists other debs than the ones stack.toml gives a sha256")
torch_neuronx = manifest.get("torch-neuronx", {})
if "sha256" in torch_neuronx and not wheel:
    problems.append(f"it serves the torch-neuronx wheel {torch_neuronx.get('wheel') or 'it names'}: give it with "
                    "--torch-neuronx <wheel>")
elif "sha256" in torch_neuronx and torch_neuronx["sha256"] and sha256(wheel) != torch_neuronx["sha256"]:
    problems.append(f"--torch-neuronx {wheel} is not the stack's wheel (sha256 {torch_neuronx['sha256']})")
elif "sha256" not in torch_neuronx and wheel:
    problems.append("it names no torch-neuronx wheel (it serves its base's own): --torch-neuronx has no place")
if problems:
    sys.exit("\n".join(f"[build] --stack {stack}: {problem}" for problem in problems))
print(by_digest(sdk))
PY
) || die "nothing was built (above)"
# a stack may name its base by repository and digest only, its registry given at build time
if [[ -n ${STACK} && ${FROM_IMAGE%%@*} != */* ]]; then
    [[ -n ${STACK_REGISTRY:-} ]] || die "${STACK}/stack.toml names its base image without a registry (${FROM_IMAGE}):" \
        "set STACK_REGISTRY=<registry> to the registry that holds it"
    FROM_IMAGE=${STACK_REGISTRY%/}/${FROM_IMAGE}
fi
# a stack's base is tagged by its two inputs, its manifest and its Dockerfile (BuildKit's FROM resolves a tag, not an
# image id), and labelled with the manifest's sha256
BASE=${FROM_IMAGE} STACK_SHA256="" STACK_NAME=""
if [[ -n ${STACK} ]]; then
    STACK_SHA256=$(sha256sum "${CONTEXT}/${STACK}/stack.toml" | cut -c1-64)
    inputs=$(cd "${CONTEXT}/${STACK}" && sha256sum stack.toml Dockerfile | sha256sum | cut -c1-12)
    BASE=${REPO}-stack:${STACK##*/}-${inputs}
    STACK_NAME=$(python3 -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["stack"]["name"])' \
        "${CONTEXT}/${STACK}/stack.toml")
fi
readonly BASE FROM_IMAGE STACK_SHA256 STACK_NAME
[[ -z ${TORCH_NEURONX} ]] || cp "${TORCH_NEURONX}" "${TORCH_NEURONX_CONTEXT}/"
# the base into the local image store (BuildKit's FROM pull does not put it there, and the gate reads it from there)
if ! docker image inspect "${FROM_IMAGE}" >/dev/null 2>&1; then
    echo "[build] pulling the base image ${FROM_IMAGE}" >&2
    docker pull --platform "${PLATFORM}" "${FROM_IMAGE}" >&2 \
        || die "cannot pull the base image ${FROM_IMAGE} (network, or no valid login to ${FROM_IMAGE%%/*};" \
               "on public.ecr.aws a stale one: docker logout public.ecr.aws)"
fi
free_gb=$(df -Pk "$(docker info -f '{{.DockerRootDir}}')" 2>/dev/null | awk 'NR == 2 {print int($4 / 1048576)}') || true
[[ -z ${free_gb} || ${free_gb} -ge 60 ]] \
    || echo "[build] warning: ${free_gb} GB free under Docker's root; a build from no cache needs about 60" >&2

# a stack's base first, from its Dockerfile in the export, with the debs as a second context; public and qa then take
# it as BASE, the stack's locks in place of docker/'s, its manifest as the one their check holds them to, and its name
# as their Neuron SDK label
stack_args=()
if [[ -n ${STACK} ]]; then
    echo "[build] the ${STACK##*/} stack's base -> ${BASE}" >&2
    cache=(); (( NO_CACHE )) && cache=(--no-cache)
    debs=(); [[ -z ${STACK_DEBS} ]] || debs=(--build-context debs="${STACK_DEBS}")
    DOCKER_BUILDKIT=1 docker build --platform "${PLATFORM}" -f "${CONTEXT}/${STACK}/Dockerfile" \
        ${cache[@]+"${cache[@]}"} --build-arg BASE="${FROM_IMAGE}" --build-arg STACK_SHA256="${STACK_SHA256}" \
        ${debs[@]+"${debs[@]}"} -t "${BASE}" \
        "${CONTEXT}/${STACK}" 2>&1 | tee "${OUT}/build-stack.log"
    docker image inspect -f '{{.Id}}' "${BASE}" > "${OUT}/stack.id"
    stack_args=(--build-arg BASE="${BASE}" --build-arg SDK_PIN="${STACK}/stack.toml"
                --build-arg NEURON_SDK="${STACK_NAME}" --build-context locks="${CONTEXT}/${STACK}/locks")
fi
# public first, then qa from the cache public just filled: --no-cache applies to the first build only (and a stack's
# base), or qa would rebuild public's stages into other layers and fail the gate's "qa is public plus additions"
for target in public qa; do
    image=${PUBLIC}; [[ ${target} == qa ]] && image=${QA}
    echo "[build] ${target} -> ${image}" >&2
    cache=(); [[ ${target} == public ]] && (( NO_CACHE )) && cache=(--no-cache)
    DOCKER_BUILDKIT=1 docker build --platform "${PLATFORM}" -f "${CONTEXT}/docker/Dockerfile" --target "${target}" \
        ${cache[@]+"${cache[@]}"} --build-arg SGLANG_NEURON_COMMIT="${COMMIT}" --build-arg BUILD_DATE="${BUILD_DATE}" \
        --build-context torch-neuronx="${TORCH_NEURONX_CONTEXT}" ${stack_args[@]+"${stack_args[@]}"} -t "${image}" \
        "${CONTEXT}" 2>&1 | tee "${OUT}/build-${target}.log"
    # the id the image store gives the image (not --iidfile's, the config digest: Docker's containerd image store ids
    # an image by its manifest or index digest, and `docker run` there resolves only that); the lock above keeps any
    # other build of this tag out between the build and this read
    docker image inspect -f '{{.Id}}' "${image}" > "${OUT}/${target}.id"
done
PUBLIC_ID=$(<"${OUT}/public.id") QA_ID=$(<"${OUT}/qa.id")
readonly PUBLIC_ID QA_ID

names=(); [[ -z ${NAMES} ]] || names=(--names "${NAMES}")
pin=(); [[ -z ${STACK} ]] || pin=(--pin "${CONTEXT}/${STACK}/stack.toml")
"${CONTEXT}/docker/verify_images.sh" ${names[@]+"${names[@]}"} ${pin[@]+"${pin[@]}"} "${QA}" "${PUBLIC}" "${BASE}" \
    "${OUT}/audit" 2>&1 | tee "${OUT}/verify.log"
# the gate read the images by tag: they must still be the ones this run built, a stack's base included (another
# commit's build of the same stack builds the same tag)
built=("${PUBLIC} ${PUBLIC_ID}" "${QA} ${QA_ID}")
[[ -z ${STACK} ]] || built+=("${BASE} $(<"${OUT}/stack.id")")
for pair in "${built[@]}"; do
    [[ $(docker image inspect -f '{{.Id}}' "${pair% *}") == "${pair#* }" ]] \
        || die "${pair% *} was retagged during the gate"
done

# the versions the release notes quote, read from the public image itself
docker run --rm --platform "${PLATFORM}" --network none --entrypoint python3 "${PUBLIC_ID}" -c '
import importlib.metadata as m, json
names = ["sglang", "sglang-neuron", "torch", "torch-neuronx", "neuronx-cc", "nki", "nixl", "nixl-cu13",
         "transformers", "tokenizers", "huggingface-hub", "xgrammar", "torchvision"]
print(json.dumps({n: m.version(n) for n in names}, indent=1))' > "${OUT}/packages.json"
python3 - "${OUT}" "${COMMIT}" "${BASE}" "${TAG}" "${PUBLIC_ID}" "${QA_ID}" "${TORCH_NEURONX}" "${NAMES}" \
    "${RELEASE}" "${CLEAN}" "${BUILD_DATE}" "${PLATFORM}" "${STACK}" "${STACK_SHA256}" "${FROM_IMAGE}" <<'PY'
import hashlib, json, os, sys
(out, commit, base, tag, public_id, qa_id, torch_neuronx, names, release, clean, date, platform, stack, stack_sha256,
 from_image) = sys.argv[1:]
sha256 = lambda path: hashlib.sha256(open(path, "rb").read()).hexdigest()
versions = {"sglang_neuron_commit": commit, "release": release == "1", "worktree_clean": clean == "True",
            "built": date, "platform": platform, "base": base,
            "public": {"image": f"sglang-neuron:{tag}", "id": public_id},
            "qa": {"image": f"sglang-neuron:{tag}-qa", "id": qa_id},
            "gate": "passed", "names_checked": {"patterns_sha256": sha256(names)} if names else False,
            "packages": json.load(open(f"{out}/packages.json")),
            "torch_neuronx_wheel": {"file": os.path.basename(torch_neuronx), "sha256": sha256(torch_neuronx)}
            if torch_neuronx else "the Neuron SDK container's own",
            "stack": {"manifest": f"{stack}/stack.toml", "sha256": stack_sha256, "from": from_image,
                      "id": open(f"{out}/stack.id").read().strip()} if stack else False}
json.dump(versions, open(f"{out}/versions.json", "w"), indent=1)
print(json.dumps(versions, indent=1))
PY

echo "[build] done: ${PUBLIC} and ${QA} (${OUT})" >&2
