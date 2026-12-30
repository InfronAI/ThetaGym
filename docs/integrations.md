# Hosted environments

## Hugging Face OpenEnv

Visit the [interactive Space](https://huggingface.co/spaces/InfronAI/ThetaGym) or connect an OpenEnv client to `https://infronai-thetagym.hf.space`. Each WebSocket session owns a separate development environment. Reset with `index` from 0 to 11. Send actions as `{"choice":2}` to inspect or `{"choice":0}` to continue. The final reward is validation accuracy.

To stage the Docker Space from this checkout, run the following command with a new destination.

```bash
python integrations/openenv/prepare.py /tmp/thetagym_env
cd /tmp/thetagym_env
docker build -t thetagym-openenv .
docker run --rm -p 127.0.0.1:8000:8000 thetagym-openenv
```

Open `http://127.0.0.1:8000/web/`. The service supports the OpenEnv health, schema and WebSocket endpoints.

## Prime Intellect

Install the public [verifiers v1 environment](https://app.primeintellect.ai/dashboard/environments/infron-ai/thetagym-diagnose) with `prime env install infron-ai/thetagym-diagnose@1.1.0`. It includes both splits and runs locally. The environment exports `ThetaTaskset` and `ThetaEnv`.

To rebuild and test the integration locally, use a fresh Python 3.12 virtual environment.

```bash
python integrations/prime/prepare.py /tmp/thetagym_prime
cd /tmp/thetagym_prime
python -m pip install .
python check.py
```

The checks exercise all 32 episodes without contacting an external model.
