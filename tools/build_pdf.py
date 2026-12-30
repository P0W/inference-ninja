"""Build the downloadable PDF from src/*.md using headless Microsoft Edge.

Windows only: the design uses Calibri, Consolas, and Segoe Print.

    pip install markdown-it-py pymupdf
    python tools/build_pdf.py
"""
import argparse
import html
import pathlib
import re
import subprocess
import sys
import tempfile

import pymupdf
from markdown_it import MarkdownIt

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
FONTS = pathlib.Path(r"C:\Windows\Fonts")
TITLE = "The Inference Engineer's Field Guide"

ap = argparse.ArgumentParser(description="Build the book PDF.")
ap.add_argument("-o", "--output", type=pathlib.Path,
                default=SRC / "downloads" / "The-Inference-Engineers-Field-Guide.pdf")
ap.add_argument("--browser", type=pathlib.Path,
                default=pathlib.Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"))
args = ap.parse_args()
OUT = args.output.resolve()
for need in [args.browser, *(FONTS / f for f in ("calibri.ttf", "consola.ttf", "segoeprb.ttf"))]:
    if not need.exists():
        sys.exit(f"Required file not found: {need}")

KINDS = {"the 10-second version": "ten", "reality check": "reality", "try it": "try", "war story": "war", "the lesson": "lesson"}

order = ["preface.md"] + [m for m in re.findall(r"\]\(([^)]+\.md)\)", (SRC / "SUMMARY.md").read_text("utf-8")) if m != "preface.md"]
missing = {p.name for p in SRC.glob("*.md")} - set(order) - {"SUMMARY.md"}
if missing:
    sys.exit(f"Not listed in SUMMARY.md: {sorted(missing)}")

md = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
def fence(self, toks, i, opts, env):
    t = toks[i]; lang = (t.info.split() or [""])[0].split(",")[0]
    lab = f'<div class="lang">{html.escape(lang.upper())}</div>' if lang else ""
    return f'<div class="code">{lab}<pre>{html.escape(t.content.rstrip())}</pre></div>\n'
md.add_render_rule("fence", fence)

def chapter(name):
    h = md.render((SRC / name).read_text("utf-8")); cid = name[:-3]
    h = re.sub(r'<p>(?:\s*)<img src="([^"]+)" alt="([^"]*)"\s*/?>(?:\s*)</p>',
               lambda m: f'<figure><img src="{(SRC / m[1]).as_uri()}"><figcaption>{m[2]}</figcaption></figure>'
               if "cover" not in m[1] else "", h)
    def quote(m):
        b = m[1]; t = re.match(r"\s*<p><strong>(.*?)</strong>\s*(?:\n|<br\s*/?>)?", b)
        if not t: return f'<div class="box">{b}</div>'
        plain = html.unescape(re.sub("<.*?>", "", t[1])).strip(); k = KINDS.get(plain.lower())
        rest = "<p>" + b[t.end():]
        if rest.startswith("<p></p>"): rest = rest[7:]
        return f'<div class="box {k or "note"}"><div class="lab">{t[1].upper() if k else t[1]}</div>{rest}</div>'
    h = re.sub(r"<blockquote>(.*?)</blockquote>", quote, h, flags=re.S)
    h = re.sub(r'href="([\w-]+)\.md(?:#[^"]*)?"', r'href="#\1"', h)
    title = re.search(r"<h1>(.*?)</h1>", h, re.S)[1]
    return title, h.replace("<h1>", f'<h1 id="{cid}">', 1)

CSS = """
@page{size:Letter;margin:72pt 72pt 66pt 72pt} @page cover{margin:0}
*{box-sizing:border-box;-webkit-print-color-adjust:exact} html,body{margin:0}
body{font:11pt/15.4pt Calibri,"Segoe UI Emoji","Cambria Math",sans-serif;color:#262624}
.cover{page:cover;height:791pt;padding:72pt 81pt 0;break-after:page} .cover img{width:450pt}
h1{font:bold 18pt/31pt "Segoe Print";color:#141413;border-bottom:1.4pt solid #d97757;margin:0 0 14pt;padding-bottom:2pt;break-before:page}
h2{font-size:14pt;line-height:18pt;color:#9c4a30;margin:20pt 0 6pt} h3{font-size:12pt;line-height:16pt;color:#5e5d59;margin:12pt 0 4pt}
h1,h2,h3,h4{break-after:avoid} p{margin:0 0 7.5pt;orphans:2;widows:2} a{color:inherit;text-decoration:none}
ul,ol{margin:0 0 12pt;padding-left:36pt} li{margin-bottom:3.5pt} li>p{margin:0 0 3pt}
figure{margin:12pt 0 10pt;text-align:center;break-inside:avoid} figure img{max-width:100%;max-height:560pt}
figcaption{font:italic 9pt/12pt Calibri;color:#87867f;margin-top:3pt}
.box{border-left:4.4pt solid #cc785c;background:#f0eee6;padding:7pt 10pt 6pt;margin:12pt 0 16pt;break-inside:avoid}
.box p:last-child,.box ul:last-child{margin-bottom:0} .lab{font-weight:bold;font-size:10pt;line-height:14pt;color:#cc785c}
.ten{border-color:#141413}.ten .lab{color:#141413}
.reality{border-color:#c98a1b;background:#fbf1db}.reality .lab{color:#c98a1b}
.try{border-color:#788c5d;background:#ebf0e4}.try .lab{color:#788c5d}
.war{border-color:#d97757;background:#fbeae3}.war .lab{color:#d97757}
.lesson{border-color:#6a9bcc;background:#e9eef6}.lesson .lab{color:#6a9bcc}
.code{background:#f7f5ef;border:.5pt solid #d5dee5;border-left:3pt solid #6a9bcc;padding:5pt 8pt;margin:9pt 0 13pt;-webkit-box-decoration-break:clone;box-decoration-break:clone}
.lang{font:bold 7pt/11pt Consolas;color:#87867f;break-after:avoid}
pre{font:8.5pt/11pt Consolas,"Segoe UI Symbol";color:#1e2a33;margin:0;white-space:pre-wrap;overflow-wrap:anywhere;orphans:3;widows:3}
code{font:9.5pt Consolas;color:#8b2e16;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;margin:8pt 0 16pt;font-size:9.5pt;line-height:13pt} thead{display:table-header-group}
th{background:#cc785c;color:#fff;text-align:left} th,td{border:.5pt solid #d8d2c4;padding:3pt 5pt;vertical-align:top} th code{color:#fff}
tr{break-inside:avoid} tbody tr:nth-child(even){background:#f7f5ef} hr{display:none}
.toc h1{break-before:auto} .toc a{display:block;line-height:17.3pt}
"""
chs = [(n[:-3], *chapter(n)) for n in order]
body = f'<div class="cover"><img src="{(SRC / "assets/cover.png").as_uri()}"></div><div class="toc"><h1>Contents</h1>'
body += "".join(f'<a href="#{c}">{t}</a>' for c, t, _ in chs) + "</div>" + "".join(h for *_, h in chs)
work = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Edge can hold its profile open briefly
tmp = pathlib.Path(work.name); page = tmp / "book.html"; raw = tmp / "raw.pdf"
page.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{html.escape(TITLE)}</title><style>{CSS}</style><body>{body}</body></html>', "utf-8")
subprocess.run([str(args.browser), "--headless=new", "--disable-gpu", f"--user-data-dir={tmp / 'prof'}", "--no-pdf-header-footer",
                "--generate-pdf-document-outline", "--virtual-time-budget=20000", f"--print-to-pdf={raw}", page.as_uri()], check=True, capture_output=True, timeout=240)

d = pymupdf.open(stream=raw.read_bytes(), filetype="pdf"); F = str(FONTS / "calibri.ttf"); font = pymupdf.Font(fontfile=F); grey = (0.53, 0.525, 0.498)
for n in range(1, len(d)):
    p = d[n]; p.insert_font("cal", fontfile=F)
    p.insert_text((72, 43), TITLE, fontname="cal", fontsize=8, color=grey)
    p.insert_text((540 - font.text_length("Personal Edition", 8), 43), "Personal Edition", fontname="cal", fontsize=8, color=grey)
    p.draw_line((70.6, 49.3), (541.5, 49.3), color=(0.788, 0.839, 0.875), width=.5)
    p.insert_text((306 - font.text_length(str(n), 9) / 2, 754), str(n), fontname="cal", fontsize=9, color=grey)
names = iter(["Contents"] + [html.unescape(re.sub("<.*?>", "", t)) for _, t, _ in chs])
toc = [[l, next(names) if l == 1 else t, pg] for l, t, pg, *_ in d.get_toc()]
assert next(names, None) is None
d.set_toc(toc)
d.set_metadata({"title": TITLE, "author": "P0W", "subject": "Making AI fast, cheap, and slightly less dramatic"})
d.subset_fonts(); d.save(OUT, garbage=4, deflate=True, use_objstms=1)
print(OUT, len(d), "pages", OUT.stat().st_size // 1024, "KB", len(d.get_toc()), "bookmarks")
