# Hardware-independent tests

Run from the repository root with Python 3.11 or later:

```bash
python -m venv .venv
.venv/bin/python -m pip install aiohttp fastapi uvicorn
.venv/bin/python -m unittest discover -s tests -v
```

These tests import the balancer directly from the checkout. They do not install the plugin or SGLang, import
`torch-neuronx`, download model weights, or require a GPU or Neuron device. They bind ephemeral ports on
`127.0.0.1`; the test environment must permit loopback sockets.

`test_pd_balancer.py` runs the real FastAPI balancer under uvicorn, with local aiohttp prefill/decode stand-ins. It
checks HTTP and first-event retries, retry exclusions and limits, failures after output, client disconnects, and
load-counter cleanup with concurrent requests. Events and queues coordinate requests; timeouts bound failed checks.
The production lifespan is disabled because it changes process-wide garbage collection settings.

These checks cover HTTP routing and request lifetimes. They do not validate model execution, KV transfers, or
Trainium performance.
