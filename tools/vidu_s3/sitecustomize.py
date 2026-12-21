# SPDX-License-Identifier: Apache-2.0
"""Put this directory on PYTHONPATH to run SGLang's Vidu S3 on the CPU platform (the reference run).

The Neuron plugin applies ``vidu_s3.patches`` itself; the CPU platform loads no plugin, so every process
(the workers included) installs them here, right after SGLang's Vidu S3 pipeline module is imported.
"""

import importlib.abc
import importlib.util
import sys

_TRIGGER = "sglang.multimodal_gen.runtime.pipelines.vidu_s3"


class _AfterImport(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name != _TRIGGER:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        loader = spec.loader
        exec_module = loader.exec_module

        def run(module):
            exec_module(module)
            from sglang_neuron.diffusion.models.vidu_s3 import patches, pro_bf16

            patches.install()
            pro_bf16.install()
            # The same meshes as on Neuron (e.g. 32 ranks, TP8 x Ulysses4), so the reference matches them.
            from sglang.multimodal_gen.configs.pipeline_configs.vidu_s3 import ViduS3PipelineConfig

            from sglang_neuron.diffusion.models.vidu_s3 import mesh

            upstream = ViduS3PipelineConfig.validate_server_args
            ViduS3PipelineConfig.validate_server_args = lambda self, args: mesh.validate(
                args, lambda a: upstream(self, a))

        loader.exec_module = run
        return spec


sys.meta_path.insert(0, _AfterImport())
