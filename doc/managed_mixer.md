# Managed mixer (projects REST)

`python -m pyplumber.mixer.managed` owns a `pyplumber.mixer` child process and
serves `/api/v1` with **projects** (save / apply / status) plus the usual
engine and mixer routers. It is the open API path for clients such as
`avplumber-qt`: no `demos/mixer` recipe machinery, no `avplumber-mixer`.

## Local / host requirements

- NVIDIA host with a working avplumber + `pyplumber` install (same as the mixer CLI)
- Janus Streaming if clients need WebRTC preview (`--janus-api`, child gets `--janus-output`)
- Writable `--media-dir` for `projects/*.json`, `mixer.json`, `active.json`

## Run

```sh
python -m pyplumber.mixer.managed \
  --media-dir /var/lib/avplumber/media \
  --bind 127.0.0.1 --http-port 7682 \
  --control-port 7777 \
  --janus-api http://127.0.0.1:8088/janus \
  --resume
```

Optional bearer token: `AVP_REST_TOKEN=… --token-env AVP_REST_TOKEN --bind 0.0.0.0`.

Without GPU, develop clients against:

```sh
python -m pyplumber.rest --fake --http-port 7682
```

## glamus5 smoke (example)

Replace paths with the checkout on the host. Janus must already listen on
`8088`/`8188` (avplumber `docker-compose` mixer Janus service is fine; do **not**
require the news-studio `avplumber-mixer` compose).

```sh
gcloud compute ssh matsal@glamus5 --zone=us-central1-c --project=aiml-dev-496107

cd /path/to/avplumber
python -m pyplumber.mixer.managed --media-dir ./media --janus-api http://127.0.0.1:8088/janus
```

From a laptop (REST + Janus signaling; RTP/ICE still need a real path to the host):

```sh
ssh -N \
  -L 7682:127.0.0.1:7682 \
  -L 8088:127.0.0.1:8088 \
  -L 8188:127.0.0.1:8188 \
  matsal@glamus5
```

Then `PUT` a minimal project (one video file on the host), `POST …/apply`, poll
`GET /projects/status` until `phase=running`, and open
`GET /mixer/settings` for Janus mountpoints.
