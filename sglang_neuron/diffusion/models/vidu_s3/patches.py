# SPDX-License-Identifier: Apache-2.0
"""Let SGLang's Vidu S3 modules (#55987) run off CUDA, and fit the NeuronCores.

- torch RoPE in place of the Triton kernels;
- a refiner that accepts any device;
- the video VAE's tile CUDA graphs skipped off CUDA (``TileEncodeGraphs.usable`` asks CUDA first, which a CPU torch
  build cannot answer);
- the refiner's per-frame noise drawn on the host (torch-neuronx has no seeded device generator);
- the Avatar audio encoders (DAC, wav2vec2) kept on the host: SGLang encodes audio chunks in worker threads, which do
  not inherit inference mode, and slicing a Neuron inference tensor there raises;
- T5Gemma folded over the TP group rather than the whole replica (its 8 KV heads do not split over 16 or 32 ranks;
  each TP group encodes the prompt for itself);
- the Mini DiTs loaded in BF16 with their attention sharded over the TP group (``tp_attention``);
- the decoded video streamed to the MP4 encoder through the host (``host_video_encoder``): SGLang's is CUDA-only,
  and off CUDA it fails at its first frames and makes every rank decode the video a second time;
- the video VAE's encoder sharded over the Ulysses group, as on SGLang's four GPUs, not over every rank;
- a request's Avatar audio features uploaded to the device once, not per chunk;
- the Ulysses exchange as equal-split all_to_alls (``sequence_exchange``), which torch-neuronx lowers in a graph;
- the Editing source decoded once per host and resized by all ranks together (``shared_media``).

``install`` is idempotent and runs before the pipeline loads its components, in every worker: the Neuron
pipeline calls it, and so does the CPU reference run's ``sitecustomize``.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import textwrap

from sglang_neuron.sglang_patches import source_guard

_ROPE_MODULE = "sglang.kernels.ops.attention.vidu_s3_rope"
_REFINER_MODULE = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.refiner"
#: ViduS3DenseRefiner.__init__ at fba287ba.
_REFINER_INIT_MD5 = "0bf2a94ce03c7b217cca340f8cada4e3"
_REFINER_CUDA_CHECK = (
    '    if self.device.type != "cuda":\n'
    '        raise ValueError("Refiner requires a CUDA device")\n'
)
#: Its sequence-parallel exchange is all-to-all over the CP group, which the Neuron process group runs too.
_REFINER_NCCL_CHECK = (
    "    elif dist.get_backend(cp_group) != dist.Backend.NCCL:\n"
    '        raise ValueError("Refiner requires an NCCL CP group")\n'
)
_VAE_MODULE = "sglang.multimodal_gen.runtime.models.vaes.vidu_s3"
#: TileEncodeGraphs.usable at fba287ba.
_VAE_USABLE_MD5 = "dcc20ba837f13914c0547cf132fab092"
_LOADER_MODULE = "sglang.multimodal_gen.runtime.loader.component_loaders.vidu_s3_loader"
#: ViduS3TransformerLoader.load_customized at fba287ba.
_LOADER_MD5 = "c3c3036911277edc4615d02b7dc8960e"
#: The attention layouts ``tp_attention`` slices, at fba287ba: DenseAttention.__init__, RefinerAttention.__init__.
_ATTENTION_INIT_MD5 = {
    "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini": ("DenseAttention", "8571c88f5da3c9cdd9b77de7ae11448a"),
    _REFINER_MODULE: ("RefinerAttention", "aecf88ed4a94414a3de11e2e0b37e5ab"),
}
#: ViduS3DenseRefiner.infer at fba287ba.
_REFINER_INFER_MD5 = "24685ebda2c64536c2d6fdad5f6dcaae"
_REFINER_NOISE = (
    ("generator = torch.Generator(device=self.device).manual_seed(noise_seed)",
     'generator = torch.Generator(device="cpu").manual_seed(noise_seed)'),
    ("device=self.device,", 'device="cpu",'),
    ("frame.copy_(0.5 * frame + 0.5 * noise)", "frame.copy_(0.5 * frame + 0.5 * noise.to(frame.device))"),
)
#: ViduS3AudioLoader.load_customized at fba287ba.
_AUDIO_LOADER_MD5 = "d414b260be375de8afb8f1afa97764b5"
_AUDIO_ON_HOST = (
    ("server_args.explicit_residency_mode(component_name) is None", "True"),
    ('get_local_torch_device() if self._native_load_manages_placement else "cpu"', '"cpu"'),
)
#: ViduS3TextLoader.load_customized at fba287ba.
_TEXT_LOADER_MD5 = "fbd02d9abb1ce32d8898ff7dffb03522"
#: ViduS3VAELoader.load_customized at fba287ba.
_VAE_LOADER_MD5 = "6e579010fb2a155742ab338fe861de57"
_VAE_GROUP = "get_decode_parallel_group_coordinator().device_group,"
_VAE_GROUP_SP = ("(get_sp_group() if get_sp_group().world_size > 1 else get_decode_parallel_group_coordinator())"
                 ".device_group,")
_VAE_MODULE_FULL = "sglang.multimodal_gen.runtime.models.vaes.vidu_s3"
#: ViduS3VideoCodec.decode_chunk at fba287ba.
_VAE_DECODE_MD5 = "d65d352edab91d95da3731f3df57f1e8"
_VAE_DECODE_GROUP = (
    ("rank, size = dist.get_rank(self.group), dist.get_world_size(self.group)",
     "rank, size = dist.get_rank(self.decode_group), dist.get_world_size(self.decode_group)"),
    ("dist.all_gather(parts, padded, group=self.group)", "dist.all_gather(parts, padded, group=self.decode_group)"),
)
_TEXT_FOLD = "model.shard_projections(get_replica_group())"
_TEXT_FOLD_TP = "model.shard_projections(get_tp_group() if get_tp_group().world_size > 1 else get_replica_group())"
_installed = False


def install() -> None:
    global _installed
    if _installed:
        return
    _install_torch_rope()
    _install_refiner_any_device()
    _install_vae_tile_graphs_cuda_only()
    _install_bf16_tp_attention()
    _install_text_encoder_tp_fold()
    _install_refiner_host_noise()
    _install_audio_encoders_on_host()
    _install_vae_encode_over_ulysses_group()
    _install_audio_upload_once()
    from sglang_neuron.diffusion.models.vidu_s3 import host_video_encoder, sequence_exchange, shared_media

    host_video_encoder.install()
    sequence_exchange.install()
    shared_media.install()
    _installed = True


def _install_torch_rope() -> None:
    from sglang_neuron.diffusion.models.vidu_s3 import torch_ops

    rope = importlib.import_module(_ROPE_MODULE)
    for op in (torch_ops.video_rotary, torch_ops.temporal_rotary, torch_ops.apply_rotary):
        setattr(rope, op.__name__, op)
    torch_ops.install()


def _install_refiner_any_device() -> None:
    """Drop the refiner's CUDA-only device and NCCL checks; the rest of its __init__ is device-agnostic."""
    module = importlib.import_module(_REFINER_MODULE)
    cls = module.ViduS3DenseRefiner
    init = cls.__init__
    source_guard.check(init, _REFINER_INIT_MD5, f"{_REFINER_MODULE}.ViduS3DenseRefiner.__init__", __name__)
    source = textwrap.dedent(inspect.getsource(init))
    # Compiled at module level, a zero-argument super() has no __class__ cell.
    for old, new in ((_REFINER_CUDA_CHECK, ""), (_REFINER_NCCL_CHECK, ""),
                     ("super().__init__()", "super(ViduS3DenseRefiner, self).__init__()")):
        if source.count(old) != 1:
            raise RuntimeError(f"ViduS3DenseRefiner.__init__: {old.strip()!r} occurs {source.count(old)} times")
        source = source.replace(old, new)
    namespace: dict = {}
    exec(compile(source, inspect.getsourcefile(init), "exec"), vars(sys.modules[_REFINER_MODULE]), namespace)
    cls.__init__ = namespace["__init__"]


def _install_vae_tile_graphs_cuda_only() -> None:
    """Ask whether every tensor is on CUDA before asking CUDA whether it is capturing a graph."""
    cls = importlib.import_module(_VAE_MODULE).TileEncodeGraphs
    usable = cls.usable
    source_guard.check(usable, _VAE_USABLE_MD5, f"{_VAE_MODULE}.TileEncodeGraphs.usable", __name__)

    def cuda_only_usable(self, tensors):
        return all(t.is_cuda for t in tensors) and usable(self, tensors)

    cls.usable = cuda_only_usable


def _install_bf16_tp_attention() -> None:
    """Load the Mini backbone and the refiner in BF16 (the INT8 GEMMs are CUDA kernels), attention sharded over TP."""
    from sglang_neuron.diffusion.models.vidu_s3 import tp_attention

    for module_name, (qualname, md5) in _ATTENTION_INIT_MD5.items():
        cls = getattr(importlib.import_module(module_name), qualname)
        source_guard.check(cls.__init__, md5, f"{module_name}.{qualname}.__init__", __name__)
    cls = importlib.import_module(_LOADER_MODULE).ViduS3TransformerLoader
    load_customized = cls.load_customized
    source_guard.check(load_customized, _LOADER_MD5, f"{_LOADER_MODULE}.ViduS3TransformerLoader.load_customized",
                       __name__)

    def neuron_load_customized(self, component_model_path, server_args, component_name):
        import torch

        from sglang.multimodal_gen.runtime.distributed import get_tp_group
        from sglang.multimodal_gen.runtime.models.dits.vidu_s3.layers import dequantize_int8_linears

        model = load_customized(self, component_model_path, server_args, component_name)
        if server_args.model_variant.endswith("-mini"):
            # On the host: SGLang moves the returned model to the device.
            dequantize_int8_linears(model, torch.bfloat16)
            tp = get_tp_group()
            if tp.world_size > 1:
                tp_attention.shard(model, tp)
            from sglang_neuron.diffusion.models.vidu_s3 import flash_attention, graphs

            if graphs.installed():
                flash_attention.use(model)
        return model

    cls.load_customized = neuron_load_customized


_MINI_MODULE = "sglang.multimodal_gen.runtime.models.dits.vidu_s3.mini"
#: ViduS3DenseBackbone.prepare_audio at fba287ba.
_PREPARE_AUDIO_MD5 = "c53442a43ee76d7f4008ed226f652197"


def _install_audio_upload_once() -> None:
    """Upload a request's Avatar audio features once, not each chunk's slice of them.

    The audio encoders run on the host (``_install_audio_encoders_on_host``), and ``prepare_audio`` copies each chunk's
    DAC and Wav2Vec slices to the device: two uploads a chunk, each of which drains the device queue (183 ms a chunk
    at TP8 x Ulysses4, the bulk of the backbone's eager time). This uploads the whole ``[T, C]`` features once per
    request, cast to the backbone dtype on the host as the slices were, and slices them on the device.
    """
    import torch

    cls = importlib.import_module(_MINI_MODULE).ViduS3DenseBackbone
    original = cls.prepare_audio
    source_guard.check(original, _PREPARE_AUDIO_MD5, f"{_MINI_MODULE}.ViduS3DenseBackbone.prepare_audio", __name__)
    mini = sys.modules[_MINI_MODULE]

    def prepare_audio(self, request, chunk):
        dac_ref, speech_ref = request.audio_ref, request.speech_cond
        held = self.__dict__.get("_neuron_audio")
        if held is None or held[0] is not dac_ref or held[1] is not speech_ref:
            features = []
            for value, channels in ((dac_ref, self.dac_channels), (speech_ref, self.speech_channels)):
                if value is None or value.ndim != 3 or value.shape[:2] != (1, channels):
                    raise ValueError(f"Mini requires aligned DAC and Wav2Vec features shaped [1,{channels},T]")
                features.append(value[0].T.to(dtype=self.dtype))
            dac, speech = features
            if len(dac) != len(speech):
                raise ValueError("DAC and Wav2Vec must be aligned to the same token grid")
            both = torch.cat((dac, speech), dim=-1).contiguous().to(self.device)
            held = self.__dict__["_neuron_audio"] = (dac_ref, speech_ref, both)
        both = held[2]
        count = mini.HEAD_AUDIO if chunk == 0 else mini.BODY_AUDIO
        if len(both) != count:
            start = 0 if chunk == 0 else mini.HEAD_AUDIO + (chunk - 1) * mini.BODY_AUDIO
            if (len(both) - mini.HEAD_AUDIO) % mini.BODY_AUDIO or len(both) < start + count:
                raise ValueError(f"Chunk {chunk} needs {count} audio tokens or an aligned 8+25N timeline")
            both = both[start : start + count]
        return both[:, : self.dac_channels], both

    cls.prepare_audio = prepare_audio


def _install_text_encoder_tp_fold() -> None:
    cls = importlib.import_module(_LOADER_MODULE).ViduS3TextLoader
    load_customized = cls.load_customized
    name = f"{_LOADER_MODULE}.ViduS3TextLoader.load_customized"
    source_guard.check(load_customized, _TEXT_LOADER_MD5, name, __name__)
    cls.load_customized = source_guard.with_substitutions(load_customized, [(_TEXT_FOLD, _TEXT_FOLD_TP)])


def _install_refiner_host_noise() -> None:
    import torch

    cls = importlib.import_module(_REFINER_MODULE).ViduS3DenseRefiner
    infer = cls.infer
    source_guard.check(infer, _REFINER_INFER_MD5, f"{_REFINER_MODULE}.ViduS3DenseRefiner.infer", __name__)
    rebuilt = source_guard.with_substitutions(inspect.unwrap(infer), _REFINER_NOISE, decorators=("@torch.inference_mode()\n",))
    cls.infer = torch.inference_mode()(rebuilt)


def _install_audio_encoders_on_host() -> None:
    cls = importlib.import_module(_LOADER_MODULE).ViduS3AudioLoader
    load_customized = cls.load_customized
    source_guard.check(load_customized, _AUDIO_LOADER_MD5, f"{_LOADER_MODULE}.ViduS3AudioLoader.load_customized",
                       __name__)
    cls.load_customized = source_guard.with_substitutions(load_customized, _AUDIO_ON_HOST)


def _install_vae_encode_over_ulysses_group() -> None:
    """Shard the video VAE's encoder over the Ulysses group rather than the whole replica; the decoder stays on it.

    ``ViduS3VideoCodec`` splits each encode and decode into strips, one per rank of its group, each with a halo of
    neighboring latents: 1 to encode, 4 to decode. SGLang gives it every TP and Ulysses rank: 4 on its default four
    GPUs, 32 at TP8 x Ulysses4, where a 512-pixel-wide image is 32 latent columns, an encode strip is one column, and
    its halo no longer covers the encoder's reach (an Editing reference encodes 0.30 rel-L2 from the one-rank encode,
    0.14 over 8 ranks; the 512 x 288 Editing example is 22.15 dB from the CPU run, 28.33 dB with the encoder over 4).
    The decoder's 4-latent halo holds over 32 ranks (28.31 dB), where it decodes a window 1.8x faster than over 4.
    """
    cls = importlib.import_module(_LOADER_MODULE).ViduS3VAELoader
    load_customized = cls.load_customized
    source_guard.check(load_customized, _VAE_LOADER_MD5, f"{_LOADER_MODULE}.ViduS3VAELoader.load_customized", __name__)
    load_over_sp = source_guard.with_substitutions(load_customized, [(_VAE_GROUP, _VAE_GROUP_SP)])

    def neuron_load_customized(self, component_model_path, server_args, component_name):
        from sglang.multimodal_gen.runtime.distributed.parallel_state import get_decode_parallel_group_coordinator

        model = load_over_sp(self, component_model_path, server_args, component_name)
        model.decode_group = get_decode_parallel_group_coordinator().device_group
        return model

    cls.load_customized = neuron_load_customized
    codec = importlib.import_module(_VAE_MODULE_FULL).ViduS3VideoCodec
    decode_chunk = codec.decode_chunk
    source_guard.check(decode_chunk, _VAE_DECODE_MD5, f"{_VAE_MODULE_FULL}.ViduS3VideoCodec.decode_chunk", __name__)
    codec.decode_chunk = source_guard.with_substitutions(decode_chunk, _VAE_DECODE_GROUP)
