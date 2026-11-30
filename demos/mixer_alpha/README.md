# Broadcast graphics pack and the Alpha DSK demo

The broadcast graphics pack is a set of broadcast-style graphics that are files, not HTML pages:
lower thirds, corner bugs, a clock, a ticker and a transition stinger. They are written in every
alpha format users bring and drawn at the show's frame rate. The pack keys them downstream and uses
them as upstream keys over the show's cameras. Its code is
[`demos/mixer/graphics_pack`](../mixer/graphics_pack), and it adds to any show of
[`demos/mixer`](../mixer), with the same Setup page, Compose stack and web UI. The **Alpha DSK
demo** is a Setup preset: six camera clips, one full-screen scene each, and the pack with its format
gallery.

Every graphic burns in a caption of its file format and role (`ProRes 4444 10-bit - lower third`,
`Key+fill H.264 - LIVE bug`). Every scene has a label and a description of its sources, and every
key's label says what it is, so you can read what is on screen off the screen.

## Run it

**Desktop (Docker):** run `./demos/mixer/desktop.sh` as usual and open **Setup**. Then either:

- press **Alpha DSK demo** for the preset, or
- tick **Broadcast graphics pack** under Downstream keys to add the pack to the show on the page,
  and **With format gallery** for the 16 format cards as well.

Then press **Apply setup**. Setup draws the graphics (seconds to a minute, longer at 50 and 60 fps)
and starts the show. The mixer image must be built from this branch: it has Pillow and a font to
draw them, and FFmpeg with libvpx to write and play the WebM variants.

The pack is offered on landscape 8-bit 4:2:0 (SDR) canvases only. Its graphics are SDR and laid
out for 16:9. On any other canvas the toggle is off and disabled, and its note says why.

**Command line (no Docker):**

```sh
python3 -m demos.mixer.prepare_demo demos/mixer_alpha/demo.alpha-dsk.json --media-dir <path> \
    --ffmpeg /usr/local/bin/ffmpeg [--vpx-ffmpeg <an FFmpeg with libvpx>]
python3 -m pyplumber.mixer.cli --config <path>/mixer.demo.json --remote-control-port 22422
```

Any recipe takes the pack with `"graphics_pack": {"gallery": true | false}`
([recipe fields](../mixer/docs/recipe.md)). `"generation": {"short": true}` writes quarter-length
loops for a quick check.

## Frame rates

Every rate Setup offers works: 25, 29.97, 30, 50, 59.94 and 60. Motion is authored in seconds and
drawn at the canvas rate, so a 60 fps show gets 60 pictures a second:

- The **ticker**, the **guest lower third** and the **stinger** are drawn at the canvas rate on
  every canvas. The ticker moves the same whole number of pixels on every picture, the last to the
  first included, so it scrolls without an uneven step: 4 px up to 30 fps and 2 px above (100 px/s
  at 25 and 50 fps, 120 px/s at 30 and 60), the speed of the HTML ticker in
  [`demos/mixer`](../mixer). Its loop is one copy of its text, about 23 s at 25 fps. What slides in
  or out (the guest lower third) is placed between pixels, so it settles without crawling a pixel
  at a time. How even motion looks on a monitor also depends on the display's refresh rate
  ([demos/mixer](../mixer/README.md), Outputs).
- The **slow graphics** (logo, clock, LIVE, score, weather, the news and breaking lower thirds,
  the format cards) are drawn at exactly half the rate on a 50, 59.94 or 60 fps canvas, and each
  picture is shown twice (2:2). Their CPU decoding then stays near that of a 25 or 30 fps show.
- A clip at 29.97 or 59.94 fps loops after a whole number of pictures. Its seconds are 0.1 %
  longer, as in timecode. The stinger lasts 2.002 s there. The files carry the rate exactly,
  30000/1001 or 60000/1001 (or half of it), and each picture lasts 1001/30000 or 1001/60000 s in
  the MOV, MP4 and AVI files and the lossless master they are encoded from (NUT, which keeps that
  time base). Matroska stores milliseconds, so in the WebM files (the score and weather bugs, two
  gallery cards) and the gallery's FFV1 card the pictures' times are rounded to the millisecond (33
  and 34 ms in turn at 29.97 fps); every picture is still there, in order, and the rate they
  declare is exact.

The mixer holds every wipe decoded in a 640 MiB GPU cache (`--wipe-cache-mb`) and fails its start
when one does not fit. At 59.94 and 60 fps the stinger (239 MiB) and the two generic wipes
(237 MiB each) do not fit together. The pack's stinger then takes the place of **Sliding panels**,
and preparing the show prints that. At the other rates all three are kept.

## Where its media is stored

Only the generator is in git. The pictures are drawn when the show is prepared, into the media
volume:

- `assets/graphics_pack_v<version>_<rate>fps_<full|short>/` holds the sources;
- `media_wipes/graphics_pack_v<version>_<rate>fps_<full|short>_stinger_r2_prores4444.mov` is the
  stinger.

Preparing again finds the files and writes nothing. Switching back to a rate prepared before costs
nothing either, because other rates of the same version stay. A new pack version
(`PACK_VERSION` in [`graphics_pack/__init__.py`](../mixer/graphics_pack/__init__.py)) writes new
folders. `prepare` removes the folders and stingers of other versions.

## What it costs

The pack's 11 sources are inputs of the show, and Setup counts them in its limits. With the format
gallery there are 27. The pack also adds 7 keys and 11 scenes (12 with the gallery). At a show's
source limit, the pack's sources come out of the show's own: the 192-input desktop show keeps 192
inputs and three thumbnail banks, as 177 sources, 4 key pages and the 11 graphics. A scene count
above what the pack leaves is lowered the same way. Where the pack's graphics would take every
source the instance has room for at the rate, Setup refuses the pack and says so. The
`graphics_pack.cost` function supplies the figures that the Setup page shows.

- **NVDEC:** the LIVE bug is a key and fill pair of H.264 files, two NVDEC decodes, which come
  out of the show's decodes (two more with the gallery's pair).
- **CPU:** every other moving graphic is decoded on one CPU thread. The pack takes one of Setup's
  alpha clip units (one 1080p25 clip) at every rate, and two with the gallery. Where the profile
  has one unit at 50 and 60 fps (T4, L4, and a desktop GPU, whose profile is scaled from one of
  them), Setup refuses the gallery at those rates and says so.

With every key on and the format gallery on screen, the preset's graphics take about half a CPU
core of decoding and a fifth of a core of uploads at 25 fps (0.6 and 0.2 at 60 fps), with no missed
deadline on an RTX 5080: the half-rate slow graphics keep 60 fps near 1.4 times the 25 fps cost.

## What it shows

Its scenes come after the show's own and the mixer page lists them under the **Graphics** filter.
Its two scenes with upstream keys are listed there too, not under Keyed.

| scene (id, label) | what to look for |
| --- | --- |
| `gfx_cam_full` Camera 1 full screen | no graphics of its own: the keys go over it |
| `gfx_cam_grid` Cameras 1-4, 2x2 grid | video only |
| `gfx_studio_wide` Studio wide: camera 2 + camera 3 inset | the scene the others reuse, not flattened |
| `gfx_studio_wide_flat` Studio wide, flattened | the same items in a flattened scene (a use never changes a scene's flatten) |
| `gfx_l3_upstream` L3 over camera 1 (upstream key) | a lower third that is an item of the scene: it cuts, fades and moves with it |
| `gfx_l3_upstream_live` L3 + LIVE over camera 4 (upstream keys) | take it from the scene above with a **move**: the shared lower third glides |
| `gfx_pip_inline` PiP of "Studio wide" over camera 5 (inline) | a scene inside a scene, its two cameras drawn as layers of this one |
| `gfx_pip_flat` PiP of "Studio wide" over camera 6 (flattened) | the same PiP from the flattened copy: rendered once, scaled as one picture |
| `gfx_two_box` "Studio wide" twice, left and right | one scene used in two places |
| `gfx_package` Graphics package (combo) | breaking lower third, logo, LIVE and clock, flattened: the **pack_combo** key |
| `gfx_cam_package` Camera 3 + Graphics package as a scene layer | the same render the combo key shows, as an item |
| `gfx_formats` Every alpha format over camera 2 (gallery only) | one card per format this FFmpeg writes, each its own file |

The cameras are the show's first six sources without alpha, whatever their kind, and the
descriptions name each one's kind. A show with fewer than six cycles through the ones it has.

The stinger is a media wipe, not a key. **Stinger** is the first of the wipes, so it is the one
**W** selects. Select it and **Auto** plays it once; a scene click and **Cut** still cut. It is a
960x544 ProRes 4444 clip scaled 2:1 over the frame. Its bands sweep in, cover the whole frame from
40 to 60 % of its length (where the cut happens and its caption shows) and clear again. Its first
and last frames are fully transparent. It is no source, so nothing decodes it between takes.

The pack has seven downstream keys, each at its own size and place:

- **pack_combo** (the combo) and **pack_ticker** are on at start when the show has no key pages.
  The pages sit in the same places, so with pages selected every pack key starts off and the
  operator takes them.
- **pack_score**, **pack_weather** (90 % opacity), **pack_guest** (a lower third that animates in
  and out by itself), **pack_sponsor** (a TIFF still turned 6 degrees at 75 % size) and
  **pack_spare** wait for the operator.

The show uses these formats:

- ProRes 4444 and 4444 XQ (10-bit);
- QuickTime Animation (qtrle ARGB) and PNG in QuickTime;
- PNG and TGA sequences;
- PNG and TIFF stills;
- a key and fill pair of H.264 files (the LIVE bug: GPU decoded, no CPU);
- WebM VP9 and VP8 alpha (the score and weather bugs);
- CineForm, UT Video and FFV1 in the gallery.

These are left out, and listed when the media is prepared:

- **ProRes 12-bit**: FFmpeg's `prores_ks` encodes 10-bit pictures only, so no 12-bit file is
  written rather than a 10-bit one under that name. The mixer plays 12-bit ProRes from other
  encoders; it stores alpha sources as 8-bit BGRA either way.
- **WebM**, where the preparing FFmpeg has no libvpx (the host's `/usr/local/bin/ffmpeg`, or an
  image built before this branch). The score bug becomes ProRes 4444 and the weather bug a PNG
  sequence, and their captions say so. `--vpx-ffmpeg` names an FFmpeg with libvpx for the WebM
  files only. The mixer that plays them must decode with libvpx too, which the mixer image does.

The graphics are clips, so they loop. The clock counts its loop (its caption says it is not real
time), and a key that goes on does not restart its clip.

## Driving it

The keys, their source pickers and the Scene card work as in any show
([guide](../mixer/docs/guide.md)). With the pack:

- The **pack_combo** key lists its items (L3, logo, LIVE, clock) as toggles; each goes in and out
  while the combo stays on air, and the change shows in the package scene layer too (one render).
- **pack_spare** is there for a live source swap: pick another alpha source or a flattened scene.
  The clean feed (Program clean) shows the upstream keys but none of the downstream keys.
- On the Scene card, try flattening `gfx_studio_wide` while `gfx_pip_inline` is on Program, or
  adding a page as a lower third and fading it in with **Scene keys**. Edits are kept across an
  Apply; an edit of a scene the new show does not have is dropped.
