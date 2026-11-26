"""Rebuild the PDF demo documents from the text sources in demos/*/src.
Needs reportlab (only for rebuilding; the PDFs are committed)."""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate

ROOT = Path(__file__).parent
STYLES = getSampleStyleSheet()

for src in sorted(ROOT.glob("*/src/*.txt")):
    out = src.parent.parent / "docs" / (src.stem + ".pdf")
    out.parent.mkdir(exist_ok=True)
    flow = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text = line.lstrip("# ").replace("&", "&amp;").replace("<", "&lt;")
        flow.append(Paragraph(text, STYLES["Heading2" if line.startswith("# ") else "BodyText"]))
    SimpleDocTemplate(str(out), pagesize=A4, invariant=1).build(flow)
    print("wrote", out.relative_to(ROOT))
