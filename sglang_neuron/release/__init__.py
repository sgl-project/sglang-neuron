# SPDX-License-Identifier: Apache-2.0
"""The Neuron SDK release the plugin is validated on: its pins (neuron_sdk.toml for amd64, neuron_sdk_arm64.toml for
arm64), the launch's version checks against them (neuron_sdk), the installed-files check (check) and the compiler
toolchain's digest (toolchain).
``tools/neuron_release.py`` runs the offline checks."""
