# Ergo

[Ergo](https://huggingface.co/Amazon-FMR/Ergo) (MXFP4 routed experts) on Trn3: a one-node server (prefill and decode
in one server, 128 ranks, 4 slots of 128K tokens), or a prefill/decode pair on two nodes with the KV over EFA. Start
the image on each node and run the scripts in the order [the examples page](../README.md) gives. Every node mounts the
checkpoint and its weight pack under `/models`.

| role | node | script |
|---|---|---|
| inputs (once) | any node with the models directory | `prepare_checkpoint.sh` |
| one-node server | its node | `run_server.sh` |
| decode | decode node | `run_decode.sh` |
| prefill | prefill node | `run_prefill.sh` |
| balancer | prefill node | `run_balancer.sh` |
| client | the server's node | `run_client.sh` |

## Prepare

```bash
# the checkpoint from Hugging Face, the weight pack and the decode pack; about 1 h, ~1.7 TB on the models volume
bash /opt/sglang-neuron/examples/ergo/prepare_checkpoint.sh
```

The servers read their weights from the pack (`PACK`, by default `/models/ergo-pack`), not from the checkpoint's
safetensors; the checkpoint (`MODEL_PATH`, by default `/models/Ergo`) gives the config and the tokenizer. The pack's
expert workers pass tensors through `/dev/shm`, so the container needs `--ipc=host`, as the examples page starts it.
Mount the models directory writable for this step (the examples page mounts it read-only for the servers).
`SKIP_DECODE_PACK=1` skips the decode pack, which only a prefill/decode pair's decode reads.

## Launch

One node:

```bash
bash /opt/sglang-neuron/examples/ergo/run_server.sh
```

Prefill/decode:

```bash
HOST=<decode node address> bash /opt/sglang-neuron/examples/ergo/run_decode.sh      # decode node
HOST=<prefill node address> bash /opt/sglang-neuron/examples/ergo/run_prefill.sh    # prefill node
# prefill node, second shell, once both servers are ready
PREFILL_URL=http://<prefill node address>:30000 DECODE_URL=http://<decode node address>:30000 \
  bash /opt/sglang-neuron/examples/ergo/run_balancer.sh
```

The first start of a role compiles its programs, about 13 minutes on the one-node server; later starts load them from
`CACHE_DIR`.

## Check

```bash
bash /opt/sglang-neuron/examples/ergo/run_client.sh                                     # one-node server: 391
LONG=1 bash /opt/sglang-neuron/examples/ergo/run_client.sh                              # + a needle in ~16K tokens
URL=http://127.0.0.1:8000 bash /opt/sglang-neuron/examples/ergo/run_client.sh           # through the balancer
```

Requests are greedy; the model's reasoning comes back in `content`, before the answer.

## Notes

- **Restart both servers together** in a prefill/decode pair: a decode restarted under a live prefill leaves the
  prefill's transfer peers stale.
- **Longer contexts**: `--context-length` up to 1,048,576, fewer slots (`--max-running-requests`); the launch refuses
  a layout whose weights, caches and programs do not fit a rank's HBM and names the flag to change.

[The Ergo recipe](../../docs/model-recipes/ergo.md) explains the layout, the flags, the cross-node prefill and the
measured results.
