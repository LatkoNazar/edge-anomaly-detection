"""Print twelve test cards for the bottle webcam exercise. Run from repo root."""

import json
import sys
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

samples = json.loads(Path("artifacts/site/manifest.json").read_text())["bottle"][
    "samples"
]
c = Canvas(sys.argv[1], pagesize=(595, 842))
c.setTitle("Inspection station | Bottle test cards")
for i, s in enumerate(samples):
    x, y = 36 + i % 2 * 275, 476 - (i % 4 // 2) * 370
    source = Path("data/mvtec/bottle/test") / s["name"] / s["file"]
    c.drawImage(str(source), x, y, 248, 248)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(x, y - 22, f"LINE 01   /   BOTTLE     {i + 1:02d}")
    if i % 4 == 3:
        c.setFont("Helvetica", 9)
        c.drawString(
            36,
            33,
            "MVTec AD   /   MVTec Software GmbH    -    CC BY-NC-SA 4.0    /    Research only",
        )
        c.showPage()
c.setFont("Helvetica-Bold", 22)
c.drawString(42, 765, "Bottle inspection   /   Reference key")
c.setFont("Helvetica", 12)
c.drawString(
    42,
    725,
    "Print at actual size. Keep borders and identifiers outside the square crop.",
)
c.drawString(
    42, 702, "Lock exposure and focus. Log each prediction before checking this sheet."
)
for i, s in enumerate(samples):
    y = 636 - i * 34
    c.setFillColorRGB(0, 0.38, 0.31) if s["name"] == "good" else c.setFillColorRGB(
        0.66, 0.21, 0.09
    )
    c.drawString(
        42, y, f"{i + 1:02d}     {'PASS' if s['name'] == 'good' else 'REJECT'}"
    )
    c.drawString(184, y, s["name"].replace("_", " ").title())
    c.drawString(423, y, s["file"])
c.setFillColorRGB(0.18, 0.26, 0.31)
c.setFont("Helvetica", 10)
c.drawString(
    42,
    130,
    "MVTec AD, bottle/test. Images scaled for print. Dataset and cards under CC BY-NC-SA 4.0.",
)
c.drawString(42, 108, "https://www.mvtec.com/research-teaching/datasets/mvtec-ad")
c.drawString(42, 86, "https://creativecommons.org/licenses/by-nc-sa/4.0/")
c.save()
