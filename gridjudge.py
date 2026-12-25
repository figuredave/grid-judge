#!/usr/bin/env python3
"""GRID JUDGE — judge what's served, not what you made.

A standalone cover judge generalized from a working channel tool.
Viewers never see your full cover. They see the tile the platform's
grid serves — a crop of it. So this tool crops the tile the way the
grid does, reads the text on THAT tile, and passes the cover only if
the text survives the crop: fully inside the tile's safe zone, and
ending above the master point (the text line of a cover known good).

Checks (each a specific reading, never a vague feeling):
  cover_present  the file exists, opens, and has real dimensions
  tile           the served-tile crop, computed and saved beside the
                 input as <name>.tile.jpg
  tile_text      the text OCR reads on the tile (needs rapidocr;
                 without it the text checks report not_run and the
                 verdict is INCOMPLETE, never a guessed PASS)
  text_cutoff    any text box touching the tile's safe-zone inset
  text_position  any text box bottom below master_point + margin
  flat_bars      near-zero-variance edge strips on both sides of the
                 tile or the full cover = flat color bars baked in
  not_a_copy     OPTIONAL (--compare FILE...): canvas-cropped dHash
                 distance vs each comparison image; <= similar_max
                 (default 14/64) = too similar

Tile calibration (the "short" spec) is measured, not assumed: a SIFT
affine fit of 7 known covers against phone grid screenshots found the
grid renders a 9:16 cover slightly zoomed — the visible rect of a
720x1280 cover is x[34,686] y[97,1183] (a 652x1086 tile, ~3:5), with
~34px cut off each side. The older center-2:3 assumption was wrong and
passed covers whose text was cut off on real phones. Other specs are
plain center crops at the named ratio.

Usage:
  gridjudge.py judge COVER.jpg [--config cfg.json] [--compare A.jpg ...]
  gridjudge.py calibrate MASTER.jpg   # measure a master point from a
                                      # cover known good
Config (JSON, every key optional):
  {"tile_spec": "short", "master_point_bottom": 0.265,
   "position_margin": 0.15, "flat_sd": 1.5, "similar_max": 14}
Exit: 0 = PASS, 1 = FAIL, 2 = INCOMPLETE (a check could not run)."""
import json, os, statistics, sys
from PIL import Image

DEFAULTS = {
    # visible rect as fractions of the cover (owl-calibrated, see above)
    "tile_spec": "short",
    "tile_rect": [34 / 720, 97 / 1280, 686 / 720, 1183 / 1280],
    "master_point_bottom": 0.265,  # text bottom of the calibration
    # master, as a fraction of tile height; recalibrate with your own
    "position_margin": 0.15,       # text may end this far below it
    "safe_zone_x": 30 / 652,       # inset inside the tile, of tile width
    "safe_zone_top": 26 / 1086,    # inset at the tile top, of tile height
    "flat_sd": 1.5,                # edge-strip stdev below this = flat
    "similar_max": 14,             # dHash distance <= this = too similar
}
RATIO_SPECS = {"center-2:3": (2, 3), "center-3:5": (3, 5),
               "center-4:5": (4, 5), "center-1:1": (1, 1)}


def tile_crop(im, cfg):
    """The tile the grid serves. Returns (tile_image, box)."""
    w, h = im.size
    spec = cfg["tile_spec"]
    if spec == "short":
        l, t, r, b = cfg["tile_rect"]
        box = (int(l * w), int(t * h), int(r * w), int(b * h))
    elif spec in RATIO_SPECS:
        rw, rh = RATIO_SPECS[spec]
        target = rw / rh
        if w / h > target:
            nw = int(h * target)
            box = ((w - nw) // 2, 0, (w + nw) // 2, h)
        else:
            nh = int(w / target)
            box = (0, (h - nh) // 2, w, (h + nh) // 2)
    else:
        raise ValueError(f"unknown tile_spec {spec!r}")
    return im.crop(box), box


_engine = None


def ocr(im):
    """RapidOCR, 2x upscale, conf >= 0.45 (the recipe the source tool
    settled on). Returns (texts, boxes) in im's own pixels, or None
    when rapidocr is not installed."""
    global _engine
    try:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR
            _engine = RapidOCR()
    except Exception:
        return None
    big = im.resize((im.size[0] * 2, im.size[1] * 2), Image.LANCZOS)
    res, _ = _engine(big)
    texts, boxes = [], []
    for box, text, conf in (res or []):
        if conf >= 0.45 and text.strip():
            texts.append(text.strip())
            xs = [p[0] / 2 for p in box]
            ys = [p[1] / 2 for p in box]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return texts, boxes


def canvas_crop(im, thresh=6):
    """Trim canvas bars (pillarbox/letterbox) before hashing, so a
    cover served on a padded canvas hashes like the cover itself."""
    g = im.convert("L")
    w, h = g.size
    colmeans = list(g.resize((w, 1)).getdata())
    rowmeans = list(g.resize((1, h)).getdata())
    xs = [i for i, m in enumerate(colmeans) if m > thresh]
    ys = [i for i, m in enumerate(rowmeans) if m > thresh]
    if not xs or not ys:
        return im
    box = (xs[0], ys[0], xs[-1] + 1, ys[-1] + 1)
    if (box[2] - box[0]) < 0.25 * w or (box[3] - box[1]) < 0.25 * h:
        return im
    return im.crop(box) if box != (0, 0, w, h) else im


def dhash(im, size=8):
    g = canvas_crop(im.convert("RGB")).convert("L").resize(
        (size + 1, size), Image.LANCZOS)
    px = list(g.getdata())
    return [1 if px[r * (size + 1) + c] > px[r * (size + 1) + c + 1] else 0
            for r in range(size) for c in range(size)]


def dist(a, b):
    return sum(1 for x, y in zip(a, b) if x != y)


def strip_sd(im, side):
    g = im.convert("L")
    w, h = g.size
    sw = max(1, int(w * 0.06))
    box = (0, 0, sw, h) if side == "left" else (w - sw, 0, w, h)
    return round(statistics.pstdev(list(g.crop(box).getdata())), 2)


def judge(path, cfg, compare=()):
    readings, reasons = {}, []
    if not os.path.isfile(path):
        return "FAIL", ["no_cover:file_missing"], {"cover_present": False}
    try:
        im = Image.open(path).convert("RGB")
        im.load()
    except Exception as e:
        return "FAIL", [f"no_cover:unreadable:{type(e).__name__}"], \
            {"cover_present": False}
    readings["cover_present"] = True
    readings["cover_size"] = list(im.size)

    tile, box = tile_crop(im, cfg)
    tw, th = tile.size
    tile_path = os.path.splitext(path)[0] + ".tile.jpg"
    tile.save(tile_path, quality=92)
    readings["tile"] = {"box": box, "size": [tw, th], "saved": tile_path}

    got = ocr(tile)
    if got is None:
        readings["tile_text"] = "not_run:rapidocr not installed"
        reasons.append("ocr_unavailable")
    else:
        texts, boxes = got
        readings["tile_text"] = {
            "texts": texts,
            "boxes": [[round(v) for v in b] for b in boxes]}
        if not texts:
            reasons.append("no_text")
        else:
            mx = tw * cfg["safe_zone_x"]
            my = th * cfg["safe_zone_top"]
            for (x0, y0, x1, y1), txt in zip(boxes, texts):
                if x0 <= mx or x1 >= tw - mx or y0 <= my:
                    reasons.append(f"text_cutoff:{txt[:24]}")
                    break
            limit = round(cfg["master_point_bottom"]
                          + cfg["position_margin"], 3)
            bottoms = [round(b[3] / th, 3) for b in boxes]
            readings["text_position"] = {
                "master_point_bottom": cfg["master_point_bottom"],
                "limit": limit, "box_bottoms": bottoms}
            for (x0, y0, x1, y1), txt in zip(boxes, texts):
                if y1 / th > limit:
                    reasons.append(
                        f"text_position:{txt[:24]}@{round(y1 / th, 2)}")
                    break

    fb = {"tile_left_sd": strip_sd(tile, "left"),
          "tile_right_sd": strip_sd(tile, "right"),
          "full_left_sd": strip_sd(im, "left"),
          "full_right_sd": strip_sd(im, "right")}
    readings["flat_bars"] = fb
    if fb["tile_left_sd"] < cfg["flat_sd"] and \
            fb["tile_right_sd"] < cfg["flat_sd"]:
        reasons.append("flat_bars:tile")
    elif fb["full_left_sd"] < cfg["flat_sd"] and \
            fb["full_right_sd"] < cfg["flat_sd"]:
        reasons.append("flat_bars:full")

    if compare:
        mine = dhash(im)
        comp = {}
        for other in compare:
            try:
                d = dist(mine, dhash(Image.open(other).convert("RGB")))
            except Exception as e:
                comp[other] = f"unreadable:{type(e).__name__}"
                continue
            comp[other] = d
            if d <= cfg["similar_max"]:
                reasons.append(f"too_similar:{os.path.basename(other)}@{d}")
        readings["not_a_copy"] = comp

    if "ocr_unavailable" in reasons:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS" if not reasons else "FAIL"
    return verdict, reasons, readings


def calibrate(path, cfg):
    im = Image.open(path).convert("RGB")
    tile, _ = tile_crop(im, cfg)
    got = ocr(tile)
    if got is None:
        print("calibrate: rapidocr not installed — cannot read the master")
        return 2
    texts, boxes = got
    if not boxes:
        print("calibrate: no text read on the master tile")
        return 1
    bottom = max(b[3] for b in boxes) / tile.size[1]
    print(f"master tile text: {' | '.join(texts)}")
    print(f"master_point_bottom = {round(bottom, 3)} "
          f"(bottom edge of the lowest text, as a fraction of tile height)")
    print("Put that number in your config as master_point_bottom.")
    return 0


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    cmd, path = argv[1], argv[2]
    cfg = dict(DEFAULTS)
    compare = []
    rest = argv[3:]
    while rest:
        a = rest.pop(0)
        if a == "--config":
            cfg.update(json.load(open(rest.pop(0))))
        elif a == "--compare":
            while rest and not rest[0].startswith("--"):
                compare.append(rest.pop(0))
        else:
            print(f"unknown argument {a}")
            return 2
    if cmd == "calibrate":
        return calibrate(path, cfg)
    if cmd != "judge":
        print(__doc__)
        return 2
    verdict, reasons, readings = judge(path, cfg, compare)
    report = {"cover": path, "verdict": verdict, "reasons": reasons,
              "readings": readings}
    out = os.path.splitext(path)[0] + ".gridjudge.json"
    json.dump(report, open(out, "w"), indent=1)
    print(f"GRID JUDGE {path}")
    print(f"  cover_present: {readings.get('cover_present')}")
    t = readings.get("tile", {})
    if t:
        print(f"  tile: box {t['box']} -> {t['size'][0]}x{t['size'][1]}, "
              f"saved {t['saved']}")
    tt = readings.get("tile_text")
    if isinstance(tt, dict):
        print(f"  tile_text: {' | '.join(tt['texts']) or 'none'}")
    else:
        print(f"  tile_text: {tt}")
    tp = readings.get("text_position")
    if tp:
        print(f"  text_position: master point {tp['master_point_bottom']}, "
              f"limit {tp['limit']}, box bottoms {tp['box_bottoms']}")
    if "not_a_copy" in readings:
        print(f"  not_a_copy: {readings['not_a_copy']}")
    fb = readings.get("flat_bars", {})
    if fb:
        print(f"  flat_bars: tile sd L={fb['tile_left_sd']} "
              f"R={fb['tile_right_sd']}; full sd L={fb['full_left_sd']} "
              f"R={fb['full_right_sd']}")
    print(f"VERDICT: {verdict}"
          + (f" — {', '.join(reasons)}" if reasons else ""))
    print(f"  report: {out}")
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main(sys.argv))
