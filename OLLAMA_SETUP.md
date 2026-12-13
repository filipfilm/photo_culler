# Local Ollama setup

[Installation guide](INSTALL.md) · [Performance and model choices](PERFORMANCE.md)

Ollama serves the vision model locally. Photo Culler uses its HTTP API, defaults
to localhost:11434, and requires explicit CLI opt-in for off-device image transport.

## Install and test

Install and launch the macOS application from [Ollama](https://ollama.com/download/mac).
If you use the command-line server instead, run `ollama serve` in a separate
Terminal; do not start a second server on the same port.

Choose one vision-capable instruct model:

```sh
ollama pull qwen3-vl:8b-instruct
python vision.py qwen3-vl:8b-instruct
```

On a suitably equipped machine the best-tested alternative is:

```sh
ollama pull qwen3-vl:30b-a3b-instruct
python vision.py qwen3-vl:30b-a3b-instruct
```

The self-test sends a generated image to the model. It confirms the service can
see images; it does not validate culling accuracy. Explicitly choosing a model
avoids automatic selection of a larger model than intended. Set the model in
config.yaml, or pass --model on supported commands.

## Keep resource use predictable

Start with one worker and the default 8,192-token context. One model request can
keep the GPU busy already. If launching your own local server, you can restrict
parallel slots and disable cloud functionality:

```sh
OLLAMA_NUM_PARALLEL=1 OLLAMA_NO_CLOUD=1 ollama serve
```

Use this only after stopping any existing server that occupies the same port.
For the macOS app consult [Ollama's documentation](https://docs.ollama.com/) for
version-specific server environment configuration. A 20 GB model file needs
more than 20 GB of system memory in operation. See the [performance guide](PERFORMANCE.md)
for smaller Macs, swapping, thermal throttling and the actual tested results.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Cannot reach Ollama | Check `curl http://localhost:11434/api/tags` and launch the server |
| No vision model found | Pull a vision-capable instruct model explicitly |
| Cannot see images | Use a compatible model; leave the vision check enabled |
| Slow / memory pressure | Use one worker, lower the model size, close other model processes |
| Heat or falling GPU clock | Pause, cool, resume; do not bypass thermal safeguards |
| Weak quality | Validate against your own sample; smaller models can approve unusable frames |

For CPU-only operation use the folder CLI's --fast option. It does not require
Ollama and does not provide equivalent AI descriptions or subject-aware culling.

Remote Ollama is deliberately disabled by default. A remote host in config.yaml
or --host requires --allow-remote for supported CLI runs; this explicitly sends
photo pixels to another machine. The ON1 review plugin uses local inference.
Do not expose an unauthenticated Ollama server to the public internet.
