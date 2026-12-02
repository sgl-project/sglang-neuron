# SPDX-License-Identifier: Apache-2.0
"""Ergo's Transformers config class: an Ergo config.json ships no configuration code, and SGLang reads the checkpoint
config through AutoConfig (launch.prepare_process registers it). Module level so that SGLang can pickle the config
into its scheduler processes."""
from transformers import PretrainedConfig

MODEL_TYPE = "ergo"


class ErgoConfig(PretrainedConfig):
    """An Ergo config.json's fields as attributes."""
    model_type = MODEL_TYPE
