# First run

From the repository root using Docker Desktop with the Linux engine running:

```powershell
docker compose --profile dev --profile test config -q
docker compose run --build --rm smoke
docker compose run --build --rm tests
```

Expected output is one JSON line with the event `scaffold.ready` from the smoke service and one passing test from the test service. Use `docker info` to check engine connectivity if Compose cannot start. The first image build may pull the Python base image.

To build and run the complete offline CPU suite, use `python infra/verify.py`.

With Python 3.11 or later installed locally:

```powershell
python -m unittest discover -s tests -v
Push-Location src
try { python -m floodsight } finally { Pop-Location }
```

The smoke command uses only the standard library. It requires no credentials, datasets or GPU.
