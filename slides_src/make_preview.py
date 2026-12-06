"""Join the deck's slide files into one local preview page (preview.html)."""
import json
from pathlib import Path

root = Path(__file__).parent
deck = json.loads((root / "project" / "deck.json").read_text(encoding="utf-8"))
links = "".join(f'<link rel="stylesheet" href="{f["href"]}">' for f in deck["faces"].values() if "href" in f)
css = """
* { margin: 0 }
body { font: 32px/1.2 sans-serif; zoom: 0.34; display: grid; grid-template-columns: 1920px 1920px; gap: 60px; background: #888; }
body > section { width: 1920px !important; height: 1080px !important; overflow: hidden !important; box-sizing: border-box !important; position: relative; isolation: isolate }
section[hidden], aside, noscript { display: none !important }
h1 { font-size: 96px; font-weight: 600 }
h2 { font-size: 64px; font-weight: 600 }
h3 { font-size: 44px; font-weight: 600 }
p, li, h1, h2, h3, td, th { overflow-wrap: break-word; text-wrap: pretty }
table { width: 100%; border-collapse: separate; border-spacing: 0; border: solid #0003; border-width: 2px 0 0 2px }
th, td { padding: .35em .6em; text-align: left; border: solid #0003; border-width: 0 2px 2px 0 }
x-shape, x-icon, x-embed { display: block }
"""
slides = "\n".join((root / "project" / "slides" / f"{sid}.html").read_text(encoding="utf-8") for sid in deck["order"])
page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'>{links}<style>{css}</style>"
        f"<link rel='stylesheet' href='project/deck.css'></head><body>{slides}</body></html>")
(root / "preview.html").write_text(page, encoding="utf-8")
print(len(deck["order"]), "slides ->", root / "preview.html")
