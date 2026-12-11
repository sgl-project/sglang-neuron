"""dsv41serve: DeepSeek-V4.1-Flash served by sglang-neuron on one trn2 node, every step run by the hand-written GK
decode engine (dsv41gk.runtime_core.DSv41GKCore, one per rank; 64 ranks, 16 slots).

The SGLang model package of the sglang-neuron catalog entry "DSV41GKForCausalLM" (patches/sglang-neuron-dsv41.patch):
- model.py: the model host SGLang builds (a NeuronModel whose forward is refused): loads / compiles / warms the core;
- worker.py: the DSPARK speculative worker that runs every extend and decode batch through the core;
- shim.py: the checkpoint directory SGLang is pointed at (a small config naming the GK architecture, the model's
  tokenizer, the chat template with thinking off by default), so SGLang's own DeepSeek-V4 path (its DSv4 KV pools,
  attention backends and recipe encoder) is never entered.
"""
