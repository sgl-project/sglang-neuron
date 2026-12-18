# SPDX-License-Identifier: Apache-2.0
"""The Neuron SDK release the plugin is validated on: every part of it with the hashes that identify it, and the
packages the hardware gates ran beside it (``deviations``, reported, not enforced). The package ships one pin an
architecture (PIN_FILES: ``neuron_sdk.toml`` for amd64, ``neuron_sdk_arm64.toml`` for arm64), as a release builds some
of its parts per architecture: Neuron SDK 2.34.1's neuronx-cc and torch-neuronx come from one source in a build of
their own on each. :func:`pin` is this machine's.

A launch checks versions only, cheaply: a model with its own launch rules calls :func:`runtime_problems` for the
runtime and collectives libraries its schedulers would load (a library's version is the suffix of the file its soname
resolves to), and checks its compiler and nki against :func:`pin`. ``tools/neuron_release.py check`` hashes every
installed file once per environment.

The same schema describes a validation stack: a set of parts that is not a release, in a manifest kept
outside the package and never packaged. Its ``[stack]`` table
takes the place of ``[release]``, so a stack can never pass for a release (:attr:`Pin.is_release`); it is checked part
by part as strictly as the release (``tools/neuron_release.py check --pin <manifest>``), and no launch reads it. A pin
names the architecture its files are for (``arch``), which that check compares with the machine's and docker/build.sh
with its Docker daemon's. A part says where it comes from (_ORIGINS): its published file, its source, or neither for a
part of the pin's image."""

from __future__ import annotations

import csv
import dataclasses
import functools
import hashlib
import os
import platform
import re
import tomllib
from typing import Iterable, Mapping, Optional

_PIN_DIR = os.path.dirname(os.path.abspath(__file__))
# the packaged release pins, by the Debian architecture their files are for
PIN_FILES = {"amd64": os.path.join(_PIN_DIR, "neuron_sdk.toml"),
             "arm64": os.path.join(_PIN_DIR, "neuron_sdk_arm64.toml")}
# platform.machine() -> the Debian architecture a pin names its files by
DEBIAN_ARCH = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}
# where the runtime and collectives packages install their libraries, which the image's ld.so.conf does not always list
DEFAULT_LIBRARY_DIR = "/opt/aws/neuron/lib"
# the dist-info files pip writes or rewrites at install time, which no wheel carries as they are installed
_INSTALL_TIME_FILES = frozenset({"INSTALLER", "REQUESTED", "direct_url.json", "RECORD"})
# the marks of a build no release ships, in a Debian or a wheel version: a debug build (-debug), a pre-release
# package's placeholder version (2.x.x.x), a development wheel (.dev, a0+)
UNRELEASED_VERSION = re.compile(r"-debug|\.x\b|\.dev|a0\+")
# the fields a part may say where it comes from by: url and sha256 (a published file); source, with the sha256 of the
# file it is installed from where there is one; or none (a part of the pin's [image])
_ORIGINS = (frozenset({"url", "sha256"}), frozenset({"source"}), frozenset({"source", "sha256"}), frozenset())


@dataclasses.dataclass(frozen=True)
class Wheel:
    name: str
    # the import name, whose __version__ torch-neuronx and the toolchain classes read
    module: str
    version: str
    # content_digest of the files the wheel installs into site-packages
    content: str
    # where the wheel comes from (_ORIGINS, origin())
    url: Optional[str] = None
    sha256: Optional[str] = None
    source: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class Deb:
    name: str
    # the Debian version, ``<upstream>-<build>``
    version: str
    # the soname a process loads the package's library by, None for a package with no library a launch loads
    library: Optional[str]
    # path in the package -> sha256, of the libraries and programs the offline check hashes
    files: Mapping[str, str]
    # where the package comes from (_ORIGINS, origin())
    url: Optional[str] = None
    sha256: Optional[str] = None
    source: Optional[str] = None
    # the command a launch runs from the package (neuron-ls), None for a package with none
    program: Optional[str] = None

    @property
    def upstream_version(self) -> str:
        """The version without the build suffix, the one the package's library file names carry."""
        return self.version.split("-", 1)[0]


@dataclasses.dataclass(frozen=True)
class Deviation:
    name: str
    version: str
    reason: str
    # the release's own build of the package, where it has one
    release: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class Pin:
    # the release's name, or the validation stack's
    release: str
    # True for a release ([release]), False for a validation stack ([stack])
    is_release: bool
    # the architecture the pin's files are for, as Debian names it (amd64, arm64)
    arch: str
    # the release notes, where the release has published them
    notes: Optional[str]
    image_reference: str
    image_digest: str
    # the Dockerfile the image is built from, where it is published
    dockerfile: Optional[str]
    wheels: Mapping[str, Wheel]
    debs: Mapping[str, Deb]
    driver: Deb
    deviations: Mapping[str, Deviation]
    # the torch-neuronx release line (``2.14.3.1``) a launch takes, whichever build of it is installed
    torch_neuronx_line: str
    # the build of that line the plugin's torch-neuronx source pins were read from (backend/torch_pins.py)
    torch_neuronx_build: str
    # the torch build (``2.14.0+cpu``) and its git revision, which the plugin's in-process wraps are written against
    torch_version: str
    torch_git_version: str

    @property
    def runtime_debs(self) -> tuple:
        """The packages whose library a launch's schedulers load (Deb.library set), in the pin's order."""
        return tuple(deb for deb in self.debs.values() if deb.library)

    @property
    def pin_name(self) -> str:
        """The pin as a problem names it: ``Neuron SDK 2.34.1, the pinned release``, or ``the <name> validation
        stack``."""
        if self.is_release:
            return f"{self.release}, the pinned release"
        return f"the {self.release} validation stack"


def origin(part) -> str:
    """Where a Wheel or Deb comes from: its URL, its source, or the pin's image for a part that names neither."""
    return part.url or part.source or "the pin's [image]"


def _entry(cls, path: str, table: str, name: str, fields: Mapping, **defaults):
    """The ``cls`` named ``name`` with ``fields`` (over ``defaults``), as the pin at ``path`` names it in ``[table]``;
    a ValueError names the table for fields that are not ``cls``'s."""
    try:
        return cls(name=name, **{**defaults, **fields})
    except TypeError as error:
        raise ValueError(f"{path}: [{table}]: {error}") from None


def _field(path: str, data: Mapping, *keys: str):
    """``data[keys[0]][keys[1]]...`` of the pin at ``path``; a ValueError names the table that lacks a key, or the key
    that is no table."""
    value = data
    for depth, key in enumerate(keys):
        if not isinstance(value, Mapping):
            raise ValueError(f"{path}: {'.'.join(keys[:depth])} is not a table but {value!r}")
        try:
            value = value[key]
        except KeyError:
            table = f"[{'.'.join(keys[:depth])}]" if depth else "the pin"
            raise ValueError(f"{path}: {table} has no {key!r}") from None
    return value


def _parts(path: str, data: Mapping, key: str, required: bool = True) -> Mapping:
    """The table ``key`` of the pin at ``path`` (empty for one it does not have, unless ``required``): a table of
    tables, one per part, or a ValueError naming what is not."""
    value = _field(path, data, key) if required else data.get(key, {})
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: {key} is not a table but {value!r}")
    for name, fields in value.items():
        if not isinstance(fields, Mapping):
            raise ValueError(f"{path}: {key}.{name} is not a table but {fields!r}")
    return value


def _part(cls, path: str, table: str, name: str, fields: Mapping, **defaults):
    """_entry for a Wheel or Deb, which must also say where it comes from by one of _ORIGINS."""
    named = frozenset(fields) & {"url", "sha256", "source"}
    if named not in _ORIGINS:
        raise ValueError(f"{path}: [{table}] names {' and '.join(sorted(named))}: a part names url and sha256, or "
                         "source with or without sha256, or neither")
    return _entry(cls, path, table, name, fields, **defaults)


def machine_arch(machine: Optional[str] = None) -> str:
    """The architecture of this machine (``machine``, platform.machine() by default) as Debian names it, or the
    machine's own name for one DEBIAN_ARCH does not list."""
    machine = machine or platform.machine()
    return DEBIAN_ARCH.get(machine, machine)


def pin_file(machine: Optional[str] = None) -> str:
    """The packaged release pin of this machine's architecture (machine_arch), or a ValueError naming the architecture
    when the package ships none for it."""
    arch = machine_arch(machine)
    if arch not in PIN_FILES:
        raise ValueError(f"the package ships no Neuron SDK release pin for {arch}, only for {' and '.join(PIN_FILES)}")
    return PIN_FILES[arch]


def load(path: Optional[str] = None) -> Pin:
    """The pin in the TOML file at ``path`` (this machine's packaged release pin when None, pin_file): a release's
    ([release]) or a validation stack's ([stack]), never both. A file that is no such pin raises a ValueError that names
    the file and what is wrong with it."""
    path = path or pin_file()
    with open(path, "rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as error:
            raise ValueError(f"{path}: {error}") from None
    kinds = [kind for kind in ("release", "stack") if kind in data]
    if len(kinds) != 1:
        raise ValueError(f"{path}: a pin names a [release] or a [stack], and this one has "
                         f"{' and '.join(f'[{k}]' for k in kinds) or 'neither'}")
    field = functools.partial(_field, path, data)
    header, driver = data[kinds[0]], field("driver")
    return Pin(
        release=field(kinds[0], "name"),
        is_release=kinds == ["release"],
        arch=field("arch"),
        notes=header.get("notes"),
        image_reference=field("image", "reference"),
        image_digest=field("image", "digest"),
        dockerfile=field("image").get("dockerfile"),
        wheels={name: _part(Wheel, path, f"wheels.{name}", name, fields)
                for name, fields in _parts(path, data, "wheels").items()},
        debs={name: _part(Deb, path, f"debs.{name}", name, fields, files={}, library=None)
              for name, fields in _parts(path, data, "debs").items()},
        driver=_part(Deb, path, "driver", field("driver", "package"),
                     {key: value for key, value in driver.items() if key != "package"}, files={}, library=None),
        deviations={name: _entry(Deviation, path, f"deviations.{name}", name, fields)
                    for name, fields in _parts(path, data, "deviations", required=False).items()},
        torch_neuronx_line=field("torch-neuronx", "line"),
        torch_neuronx_build=field("torch-neuronx", "build"),
        torch_version=field("torch", "version"),
        torch_git_version=field("torch", "git_version"),
    )


@functools.cache
def pin() -> Pin:
    """This machine's packaged release pin (pin_file), read once."""
    return load(pin_file())


def library_dirs(environ: Mapping[str, str]) -> list:
    """The directories a scheduler started with ``environ`` searches for a Neuron library, in order: LD_LIBRARY_PATH's
    (empty entries dropped, as the dynamic loader's are the current directory, which no launch means), then the
    packages' own install directory."""
    dirs = [d for d in environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if d]
    return dirs + ([DEFAULT_LIBRARY_DIR] if DEFAULT_LIBRARY_DIR not in dirs else [])


def resolve_library(soname: str, environ: Mapping[str, str]) -> Optional[str]:
    """The real path of the file ``soname`` resolves to in the first of library_dirs that holds it, None when none
    does."""
    for directory in library_dirs(environ):
        candidate = os.path.join(directory, soname)
        if os.path.exists(candidate):
            return os.path.realpath(candidate)
    return None


def library_version(path: str, soname: str) -> Optional[str]:
    """The version a library file's name carries after its soname's stem: ``2.36.47.0`` for ``libnrt.so.2.36.47.0``
    under ``libnrt.so.1``, and the soname's own ``1`` for a copy named the soname, which says no build; None for a file
    whose name does not start with the stem."""
    stem = soname.split(".so", 1)[0] + ".so."
    name = os.path.basename(path)
    return name[len(stem):] if name.startswith(stem) else None


def library_problem(deb: Deb, environ: Mapping[str, str], sdk: Pin) -> Optional[str]:
    """None when ``deb``'s library resolves, under ``environ``, to the pinned version, else the problem: what it found,
    and the package of ``sdk`` to install."""
    path = resolve_library(deb.library, environ)
    found = None if path is None else library_version(path, deb.library)
    if found == deb.upstream_version:
        return None
    where = (f"no {deb.library} in {os.pathsep.join(library_dirs(environ))}" if path is None
             else f"{deb.library} resolves to {path}")
    return (f"{where}, not the {deb.name} {deb.version} of {sdk.pin_name}; install it ({origin(deb)}) or put its "
            "lib directory first on LD_LIBRARY_PATH")


def runtime_problems(environ: Mapping[str, str], sdk: Optional[Pin] = None) -> list:
    """[] when every runtime library of the pin (Pin.runtime_debs) resolves, under ``environ``, to the pinned version,
    else one problem per library that does not (library_problem)."""
    sdk = sdk or pin()
    return [problem for deb in sdk.runtime_debs if (problem := library_problem(deb, environ, sdk))]


def torch_neuronx_problems(sdk: Optional[Pin] = None, paths: Optional[list] = None) -> list:
    """[] when the torch-neuronx this process imports (the first installed among ``paths``, sys.path when None) is a
    build of the pinned release's line, else the one problem naming it: the graphs are traced and compiled through it,
    and every number the release states was measured on that line. A stack takes only its own build
    (Pin.torch_neuronx_build), as its base may carry another build of the line that the plugin's source pins do not
    match. Read from the package's metadata, without importing it, which would claim the NeuronCores."""
    import importlib.metadata as metadata

    sdk = sdk or pin()
    where = {} if paths is None else {"path": paths}
    found = next(iter(metadata.distributions(name="torch-neuronx", **where)), None)
    have = "no torch-neuronx is installed" if found is None else f"torch-neuronx {found.version} is installed"
    if not sdk.is_release:
        if found is not None and found.version == sdk.torch_neuronx_build:
            return []
        return [f"{have}, not the torch-neuronx {sdk.torch_neuronx_build} of {sdk.pin_name}; install the wheel "
                "its manifest's [torch-neuronx] names"]
    if found is not None and found.version.startswith(sdk.torch_neuronx_line + "."):
        return []
    return [f"{have}, not a build of the torch-neuronx {sdk.torch_neuronx_line} line of {sdk.pin_name}; install "
            f"torch-neuronx {sdk.torch_neuronx_line}"]


def wheel_entries(rows: Iterable[list], dist_info: str) -> list:
    """The ``(path, hash)`` RECORD entries of a distribution that its wheel installs into site-packages unchanged:
    every hashed entry but the files pip writes at install time (_INSTALL_TIME_FILES), compiled bytecode, the
    scripts pip rewrites into bin/ (paths out of site-packages, ``../``) and a wheel's ``.data`` directories."""
    entries = []
    for row in rows:
        if len(row) < 2 or not row[1]:
            continue
        path, digest = row[0], row[1]
        top, _, rest = path.partition("/")
        if path.startswith("../") or top.endswith(".data") or "__pycache__" in path.split("/"):
            continue
        if top == dist_info and rest in _INSTALL_TIME_FILES:
            continue
        entries.append((path, digest))
    return sorted(entries)


def content_digest(rows: Iterable[list], dist_info: str) -> str:
    """sha256 of wheel_entries, one ``path,hash`` line each: the same for a wheel's RECORD and for the RECORD pip
    writes when it installs the wheel."""
    lines = "".join(f"{path},{digest}\n" for path, digest in wheel_entries(rows, dist_info))
    return hashlib.sha256(lines.encode()).hexdigest()


def record_rows(text: str) -> list:
    """The rows of a RECORD file's text."""
    return list(csv.reader(text.splitlines()))
