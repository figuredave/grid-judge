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


def tile_crop(image, cfg):
    """The tile the grid serves. Returns (tile_image, box)."""
    width, height = image.size
    spec = cfg["tile_spec"]
    if spec == "short":
        left, top, right, bottom = cfg["tile_rect"]
        box = (int(left * width), int(top * height),
               int(right * width), int(bottom * height))
    elif spec in RATIO_SPECS:
        ratio_width, ratio_height = RATIO_SPECS[spec]
        target = ratio_width / ratio_height
        if width / height > target:
            new_width = int(height * target)
            box = ((width - new_width) // 2, 0,
                   (width + new_width) // 2, height)
        else:
            new_height = int(width / target)
            box = (0, (height - new_height) // 2, width,
                   (height + new_height) // 2)
    else:
        raise ValueError(f"unknown tile_spec {spec!r}")
    return image.crop(box), box


_engine = None


def ocr(image):
    """RapidOCR, 2x upscale, conf >= 0.45 (the recipe the source tool
    settled on). Returns (texts, boxes) in the image's own pixels, or
    None when rapidocr is not installed."""
    global _engine
    try:
        if _engine is None:
            from rapidocr_onnxruntime import RapidOCR
            _engine = RapidOCR()
    except Exception:
        return None
    big = image.resize((image.size[0] * 2, image.size[1] * 2),
                       Image.LANCZOS)
    result, _ = _engine(big)
    texts, boxes = [], []
    for box, text, conf in (result or []):
        if conf >= 0.45 and text.strip():
            texts.append(text.strip())
            x_coords = [point[0] / 2 for point in box]
            y_coords = [point[1] / 2 for point in box]
            boxes.append((min(x_coords), min(y_coords),
                          max(x_coords), max(y_coords)))
    return texts, boxes


def canvas_crop(image, thresh=6):
    """Trim canvas bars (pillarbox/letterbox) before hashing, so a
    cover served on a padded canvas hashes like the cover itself."""
    gray = image.convert("L")
    width, height = gray.size
    col_means = list(gray.resize((width, 1)).getdata())
    row_means = list(gray.resize((1, height)).getdata())
    bright_cols = [i for i, mean in enumerate(col_means) if mean > thresh]
    bright_rows = [i for i, mean in enumerate(row_means) if mean > thresh]
    if not bright_cols or not bright_rows:
        return image
    box = (bright_cols[0], bright_rows[0],
           bright_cols[-1] + 1, bright_rows[-1] + 1)
    if (box[2] - box[0]) < 0.25 * width or \
            (box[3] - box[1]) < 0.25 * height:
        return image
    return image.crop(box) if box != (0, 0, width, height) else image


def dhash(image, size=8):
    gray = canvas_crop(image.convert("RGB")).convert("L").resize(
        (size + 1, size), Image.LANCZOS)
    pixels = list(gray.getdata())
    return [1 if pixels[row * (size + 1) + col] >
            pixels[row * (size + 1) + col + 1] else 0
            for row in range(size) for col in range(size)]


def dist(first, second):
    return sum(1 for x, y in zip(first, second) if x != y)


def strip_sd(image, side):
    gray = image.convert("L")
    width, height = gray.size
    strip_width = max(1, int(width * 0.06))
    box = (0, 0, strip_width, height) if side == "left" else \
        (width - strip_width, 0, width, height)
    pixels = list(gray.crop(box).getdata())
    if not pixels:
        return 0.0
    return round(statistics.pstdev(pixels), 2)


def text_reasons(texts, boxes, tile_width, tile_height, cfg):
    """The cutoff and position readings for the tile's text. Returns
    (reasons, position_reading): a text box touching the safe-zone
    inset is a cutoff; a box bottom below the master point plus the
    margin is a position failure."""
    reasons = []
    margin_x = tile_width * cfg["safe_zone_x"]
    margin_y = tile_height * cfg["safe_zone_top"]
    for (x0, y0, x1, y1), txt in zip(boxes, texts):
        if x0 <= margin_x or x1 >= tile_width - margin_x or y0 <= margin_y:
            reasons.append(f"text_cutoff:{txt[:24]}")
            break
    limit = round(cfg["master_point_bottom"]
                  + cfg["position_margin"], 3)
    bottoms = [round(box[3] / tile_height, 3) for box in boxes]
    position = {"master_point_bottom": cfg["master_point_bottom"],
                "limit": limit, "box_bottoms": bottoms}
    for (x0, y0, x1, y1), txt in zip(boxes, texts):
        if y1 / tile_height > limit:
            reasons.append(
                f"text_position:{txt[:24]}@{round(y1 / tile_height, 2)}")
            break
    return reasons, position


def try_open_image(path):
    """Open an image fully; return (image, None) or (None, the error).
    One reader for every command, so a file that cannot be read is
    the same fact everywhere it is met."""
    try:
        image = Image.open(path).convert("RGB")
        image.load()
        return image, None
    except Exception as exc:
        return None, exc


def judge(path, cfg, compare=()):
    readings, reasons = {}, []
    if not os.path.isfile(path):
        return "FAIL", ["no_cover:file_missing"], {"cover_present": False}
    image, error = try_open_image(path)
    if image is None:
        return "FAIL", [f"no_cover:unreadable:{type(error).__name__}"], \
            {"cover_present": False}
    readings["cover_present"] = True
    readings["cover_size"] = list(image.size)

    tile, tile_box = tile_crop(image, cfg)
    tile_width, tile_height = tile.size
    if tile_width == 0 or tile_height == 0:
        return "FAIL", ["no_cover:image_too_small_for_a_tile"], readings
    tile_path = os.path.splitext(path)[0] + ".tile.jpg"
    tile.save(tile_path, quality=92)
    readings["tile"] = {"box": tile_box,
                        "size": [tile_width, tile_height],
                        "saved": tile_path}

    got = ocr(tile)
    if got is None:
        readings["tile_text"] = "not_run:rapidocr not installed"
        reasons.append("ocr_unavailable")
    else:
        texts, boxes = got
        readings["tile_text"] = {
            "texts": texts,
            "boxes": [[round(value) for value in box] for box in boxes]}
        if not texts:
            reasons.append("no_text")
        else:
            found, position = text_reasons(texts, boxes, tile_width,
                                           tile_height, cfg)
            readings["text_position"] = position
            reasons.extend(found)

    flat_bars = {"tile_left_sd": strip_sd(tile, "left"),
                 "tile_right_sd": strip_sd(tile, "right"),
                 "full_left_sd": strip_sd(image, "left"),
                 "full_right_sd": strip_sd(image, "right")}
    readings["flat_bars"] = flat_bars
    if flat_bars["tile_left_sd"] < cfg["flat_sd"] and \
            flat_bars["tile_right_sd"] < cfg["flat_sd"]:
        reasons.append("flat_bars:tile")
    elif flat_bars["full_left_sd"] < cfg["flat_sd"] and \
            flat_bars["full_right_sd"] < cfg["flat_sd"]:
        reasons.append("flat_bars:full")

    if compare:
        mine = dhash(image)
        comp = {}
        for other in compare:
            try:
                distance = dist(mine, dhash(
                    Image.open(other).convert("RGB")))
            except Exception as e:
                comp[other] = f"unreadable:{type(e).__name__}"
                continue
            comp[other] = distance
            if distance <= cfg["similar_max"]:
                reasons.append(
                    f"too_similar:{os.path.basename(other)}@{distance}")
        readings["not_a_copy"] = comp

    if "ocr_unavailable" in reasons:
        verdict = "INCOMPLETE"
    else:
        verdict = "PASS" if not reasons else "FAIL"
    return verdict, reasons, readings


def calibrate(path, cfg):
    image, error = try_open_image(path)
    if image is None:
        print(f"calibrate: cannot read the master {path} ({error})")
        return 2
    tile, _ = tile_crop(image, cfg)
    got = ocr(tile)
    if got is None:
        print("calibrate: rapidocr not installed — cannot read the master")
        return 2
    texts, boxes = got
    if not boxes:
        print("calibrate: no text read on the master tile")
        return 1
    bottom = max(box[3] for box in boxes) / tile.size[1]
    print(f"master tile text: {' | '.join(texts)}")
    print(f"master_point_bottom = {round(bottom, 3)} "
          f"(bottom edge of the lowest text, as a fraction of tile height)")
    print("Put that number in your config as master_point_bottom.")
    return 0


NUMERIC_KEYS = ("master_point_bottom", "position_margin", "safe_zone_x",
                "safe_zone_top", "flat_sd", "similar_max")


def config_problem(cfg):
    """Name the first thing wrong with a config, or None if it is sound.
    A config is user-supplied input: a bad one must read as a named
    config error, never as a crash mid-judgment."""
    spec = cfg.get("tile_spec")
    if spec != "short" and spec not in RATIO_SPECS:
        return f"unknown tile_spec {spec!r}"
    rect = cfg.get("tile_rect")
    if not isinstance(rect, (list, tuple)) or len(rect) != 4 or \
            not all(isinstance(value, (int, float)) for value in rect):
        return "tile_rect must be four numbers [left, top, right, bottom]"
    for key in NUMERIC_KEYS:
        if not isinstance(cfg.get(key), (int, float)):
            return f"{key} must be a number, not {cfg.get(key)!r}"
    return None


def load_config_file(path):
    """Read a config file into a dict; raise ValueError naming the
    problem when the file cannot be read or holds no object."""
    try:
        with open(path) as config_file:
            data = json.load(config_file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read the config {path} ({exc})")
    if not isinstance(data, dict):
        raise ValueError(f"the config {path} does not hold a config object")
    return data


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    cmd, path = argv[1], argv[2]
    cfg = dict(DEFAULTS)
    compare = []
    rest = argv[3:]
    while rest:
        arg = rest.pop(0)
        if arg == "--config":
            if not rest:
                print("--config needs a config file path")
                return 2
            try:
                cfg.update(load_config_file(rest.pop(0)))
            except ValueError as exc:
                print(f"config error: {exc}")
                return 2
        elif arg == "--compare":
            while rest and not rest[0].startswith("--"):
                compare.append(rest.pop(0))
        else:
            print(f"unknown argument {arg}")
            return 2
    problem = config_problem(cfg)
    if problem:
        print(f"config error: {problem}")
        return 2
    if cmd == "calibrate":
        return calibrate(path, cfg)
    if cmd != "judge":
        print(__doc__)
        return 2
    try:
        verdict, reasons, readings = judge(path, cfg, compare)
        report = {"cover": path, "verdict": verdict, "reasons": reasons,
                  "readings": readings}
        out = os.path.splitext(path)[0] + ".gridjudge.json"
        with open(out, "w") as report_file:
            json.dump(report, report_file, indent=1)
    except OSError as exc:
        print(f"could not write the tile or report beside the cover ({exc})")
        return 2
    print(f"GRID JUDGE {path}")
    print(f"  cover_present: {readings.get('cover_present')}")
    tile_info = readings.get("tile", {})
    if tile_info:
        print(f"  tile: box {tile_info['box']} -> "
              f"{tile_info['size'][0]}x{tile_info['size'][1]}, "
              f"saved {tile_info['saved']}")
    tile_text = readings.get("tile_text")
    if isinstance(tile_text, dict):
        print(f"  tile_text: {' | '.join(tile_text['texts']) or 'none'}")
    else:
        print(f"  tile_text: {tile_text}")
    text_position = readings.get("text_position")
    if text_position:
        print(f"  text_position: master point "
              f"{text_position['master_point_bottom']}, "
              f"limit {text_position['limit']}, "
              f"box bottoms {text_position['box_bottoms']}")
    if "not_a_copy" in readings:
        print(f"  not_a_copy: {readings['not_a_copy']}")
    flat_bars = readings.get("flat_bars", {})
    if flat_bars:
        print(f"  flat_bars: tile sd L={flat_bars['tile_left_sd']} "
              f"R={flat_bars['tile_right_sd']}; "
              f"full sd L={flat_bars['full_left_sd']} "
              f"R={flat_bars['full_right_sd']}")
    print(f"VERDICT: {verdict}"
          + (f" — {', '.join(reasons)}" if reasons else ""))
    print(f"  report: {out}")
    return {"PASS": 0, "FAIL": 1, "INCOMPLETE": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main(sys.argv))
