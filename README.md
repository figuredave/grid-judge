# GRID JUDGE — judge what's served, not what you made

*Technical name: Safe-area validation with perceptual-hash similarity checks.*

![Grid Judge](grid-judge.png)


Part of **The Jacket**. Generalized from a working channel tool that

**The family — one system, every piece on its own page:**

- [The Jacket](https://github.com/figuredave/the-jacket-muse) — the whole system these pieces came from
- [Never-Twice Bank](https://github.com/figuredave/never-twice-bank) — a content bank that refuses duplicates by record — nothing the same twice
- [Proof Pack Builder](https://github.com/figuredave/proof-pack-builder) — packs the screenshot proof behind a claim, stamped with address and time
- [Profile Doctor](https://github.com/figuredave/profile-doctor) — reads your public profile pages with cold eyes and flags what a stranger can't see
judges Shorts covers for a living.

## The law it comes from

Nobody scrolling a grid ever sees your full cover. They see the tile
the platform serves — a crop of it, slightly zoomed, edges cut. A
cover whose text falls outside that tile is a cover with no text, no
matter how good the full image looks on your screen. So: **judge
what's served, not what you made.** Grid Judge crops the tile the way
the grid does, reads the text on the tile, and passes the cover only
if the text survives the crop.

## What it does

Give it a cover image. It hands back:

- **The served tile** — saved beside your image as `<name>.tile.jpg`.
  This is the picture your viewers actually get.
- **A verdict report** — printed, and saved as `<name>.gridjudge.json`:

| Reading | What it means |
|---|---|
| cover present | the file exists, opens, and has real size |
| tile text | the words OCR reads **on the tile** — not on the full cover |
| text cutoff | any text touching the tile's safe-zone inset (the margin inside the tile that absorbs phone-to-phone crop differences) |
| text position | every text box's bottom edge vs the **master point** — the text line of a cover known good — plus a margin. Text ending lower sits on the figure's face |
| flat bars | both edge strips of the tile (or the full cover) near-flat = color bars baked in instead of picture |
| not a copy | optional (`--compare`): dHash distance to other covers; ≤14/64 = too similar, two videos never share a look |

**PASS** means every reading passed. **FAIL** names its reasons.
**INCOMPLETE** means a check could not run (see below) — it is never
reported as a pass.

## The calibration is measured, not assumed

The default tile (`short` spec) comes from measuring real phone grid
screenshots against known covers (a SIFT affine fit, 7 covers): a
720×1280 cover's visible rect on the grid is x[34,686], y[97,1183] —
a 652×1086 tile, roughly 3:5, with about 34px cut off **each side**.
The tidy assumption (a centered 2:3 crop, full width visible) was
wrong, and it passed covers whose text was cut off on real phones.
Center-crop ratio specs (`center-2:3`, `center-3:5`, `center-4:5`,
`center-1:1`) are available for surfaces that really do serve a plain
center crop.

The default master point (0.265) is the text-bottom of the calibration
master this tool was generalized from. **Use your own:** run
`calibrate` on a cover you know is right, and put your number in the
config.

## How to run it

```bash
python3 gridjudge.py judge COVER.jpg
python3 gridjudge.py judge COVER.jpg --compare OTHER1.jpg OTHER2.jpg
python3 gridjudge.py calibrate MASTER.jpg     # measure your master point
python3 gridjudge.py judge COVER.jpg --config myconfig.json
```

Exit codes: 0 = PASS, 1 = FAIL, 2 = INCOMPLETE.

Config (JSON, every key optional): `tile_spec`, `tile_rect`,
`master_point_bottom`, `position_margin`, `safe_zone_x`,
`safe_zone_top`, `flat_sd`, `similar_max`. Defaults are in the code,
each one commented with where it came from.

**Dependencies:** Python 3 + Pillow. The text checks need
`rapidocr-onnxruntime`; without it, Grid Judge still crops the tile
and runs the flat-bars and duplicate checks, but the text checks
report `not_run` and the verdict is INCOMPLETE.

## What it does NOT do

- **It does not fix covers.** It judges and flags. Rebuilding is a
  different tool's job.
- **It does not fetch anything.** No uploads, no platform access, no
  accounts. You hand it a file; it judges the file.
- **It does not know whether a cover is the platform's auto-picked
  frame or a custom upload.** The tool it was generalized from checks
  that against the video's own frames and a private verdict ledger —
  that check depends on the channel's own state and does not
  generalize, so it is named here instead of faked.
- **It does not compare against a whole catalog by itself.** The
  duplicate check runs against the files you name with `--compare`;
  keeping the catalog of hashes is your system's job.
- **Its defaults are one channel's measurements.** The tile rect and
  master point were calibrated on one platform's Shorts grid and one
  master's cover. Recalibrate before you trust them anywhere else.
