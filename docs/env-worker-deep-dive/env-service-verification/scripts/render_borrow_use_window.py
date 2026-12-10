"""Render the editable borrowing timeline with an explicit Chinese font."""

import argparse
import io
import xml.etree.ElementTree as ET
from pathlib import Path

import cairosvg
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[3] / "_static/img/science-borrow-use-window.svg"
    root = ET.parse(source).getroot()
    labels = []
    for parent in root.iter():
        for child in list(parent):
            if child.tag.endswith("}text"):
                labels.append((child, parent.attrib.get("fill", "#172b4d")))
                parent.remove(child)
    background = cairosvg.svg2png(bytestring=ET.tostring(root))
    canvas = Image.open(io.BytesIO(background)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for label, inherited_fill in labels:
        font = ImageFont.truetype(str(args.font), int(label.attrib["font-size"]))
        draw.text(
            (float(label.attrib["x"]), float(label.attrib["y"])),
            label.text,
            font=font,
            fill=label.attrib.get("fill", inherited_fill),
            anchor="ls",
        )
    canvas.save(source.with_suffix(".png"))


if __name__ == "__main__":
    main()
