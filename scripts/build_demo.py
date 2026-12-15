"""Bundle the page, the engine and the weights into one offline HTML file, docs/demo.html."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
page = (ROOT / "web/index.html").read_text()
engine = (ROOT / "web/engine.js").read_text()
weights = (ROOT / "web/weights.json").read_text()
line = next(l for l in page.splitlines() if l.startswith("import {") and "./engine.js" in l)
assert "</script" not in engine and "</script" not in weights
engine = "\n".join(l for l in engine.splitlines() if not l.startswith("export {")).replace("export async function", "async function")
for kw in ("function", "class", "const"):
    engine = engine.replace(f"export {kw}", kw)
page = page.replace('<script type="module">', f'<script type="application/json" id="weights">{weights}</script>\n<script type="module">', 1)
page = page.replace(line, engine)
out = ROOT / "docs/demo.html"
out.write_text(page)
print(f"{out.relative_to(ROOT)}: {out.stat().st_size / 1e6:.1f} MB")
