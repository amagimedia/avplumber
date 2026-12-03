# Managed mixer (show apply REST)

`python -m pyplumber.mixer.managed` owns a `pyplumber.mixer` child process and
serves `/api/v1` with **show** (validate / apply / status) plus the usual
engine and mixer routers. Apply restarts the child mixer via `ManagedSetupRuntime`.
Independent of `demos/mixer` and of application packs (`avplumber-mixer`, …).

**Show catalogs are not part of this gateway.** Clients such as `avplumber-qt`
keep project JSON on disk (local folder) and `POST` the show body to apply.

## Local / host requirements

- NVIDIA host with a working avplumber + `pyplumber` install (same as the mixer CLI)
- Janus Streaming if clients need WebRTC preview (`--janus-api`, child gets `--janus-output`)
- Writable `--media-dir` for the live `mixer.json` / `active.json` workspace
- Browser pads need dma-browser REST (`--dmabuf-rest`) **and** the shared socket
  directory mounted at `/tmp/dma-page` (default `--dmabuf-socket-dir`). Without that
  volume the child opens windows over HTTP then dies waiting for `*.sock`.
- On start, managed ensures a shared stub clip at `<media-root>/pending/placeholder.mp4`
  (noise + 1 kHz beep). When `--media-dir` ends with `managed`, `<media-root>` is its parent
  (e.g. `/media/pending/placeholder.mp4`). Clients may use that path as a default video pad.
- Every applied show gets `source_thumbnails` AUX banks (`thumbnails1`…): required for
  the Sources tab WebRTC thumbnails. Ports are reserved next to Program.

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

## API

| Operation | Meaning |
| --- | --- |
| `GET /show/status` | Apply/restart phase (`idle`…`running`/`error`), optional `show_id` |
| `POST /show/validate` | Dry-run `config.parse` of a show body |
| `POST /show/apply` | Restart the mixer with that body (202); poll status |

A show body is a mixer show (`canvas`, `sources`, `scenes`, optional `renditions`, …)
plus optional `id` / `title` labels (stripped before writing `mixer.json`).

```
curl -s http://127.0.0.1:7682/api/v1/show/status
curl -s -X POST http://127.0.0.1:7682/api/v1/show/apply \
  -H 'Content-Type: application/json' -d @blank.json
```

While `phase` is not `running`, `/engine` and `/mixer` answer **503** `engine_not_ready`;
`/show` stays up.
