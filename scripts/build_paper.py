"""Build every version of the paper with tectonic and check the logs and the PDFs.

    python scripts/build_paper.py            # full version, IEEE version and its anonymous review copy
    python scripts/build_paper.py --only ieee

Versions: full (paper/main.pdf), ieee (paper/ieee/main_ieee.pdf) and anon (paper/ieee/main_ieee_anon.pdf,
built from main_ieee_anon.tex, which sets the \\ifanon switch of main_ieee.tex: no author, no links, no
Acknowledgment). For each version: compile with tectonic (which reruns BibTeX and LaTeX as needed), then fail
on any overfull box, undefined reference or citation, or undefined number macro; rewrite the PDF metadata so
it holds the title and the author only; check that every font is embedded and none is Type 3; and report the
page count and page size. The IEEE versions must have exactly six US-letter pages. Tectonic lives in
C:/Users/Admin/.local/tectonic/ unless TECTONIC points elsewhere.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TECTONIC = os.environ.get("TECTONIC", r"C:\Users\Admin\.local\tectonic\tectonic.exe")
TITLE = ("KANVAS: Auditing Shortcut Learning in GPU Job Failure Prediction with Additive Kolmogorov-Arnold "
         "Models")
AUTHOR = "Swapnil Shukla"
ANON_AUTHOR = "Anonymous Author(s)"
VERSIONS = {"full": (PAPER, "main.tex"), "ieee": (PAPER / "ieee", "main_ieee.tex"),
            "anon": (PAPER / "ieee", "main_ieee_anon.tex")}
IEEE_PAGES = 6
LETTER = (612.0, 792.0)  # points


def title_from_tex(tex):
    m = re.search(r"pdftitle=\{([^}]*)\}", tex.read_text(encoding="utf-8"))
    return m.group(1) if m else TITLE


def ieee_bib(bib):
    """references.bib rewritten for IEEEtran.bst, which prints a url ("[Online]. Available:") but no doi field.

    An entry with a DOI gets it as a note, "doi: <link>", and drops its url; an entry without a DOI keeps its url.
    Quotation marks inside a title become single quotes, since IEEE style already sets the title in double quotes.
    Everything else is left as it is."""
    def fix(m):
        body = m.group(0)
        doi = re.search(r"(?m)^\s*doi\s*=\s*\{([^}]*)\}", body)
        if doi:
            d = doi.group(1).strip()
            link = "{d}oi: \\href{https://doi.org/" + d + "}{\\nolinkurl{" + d + "}}"
            body = re.sub(r"(?m)^\s*url\s*=\s*\{[^}]*\},?[ \t]*\n", "", body)
            note = re.search(r"(?m)^(\s*note\s*=\s*\{)(.*)(\},?)[ \t]*$", body)
            if note:
                body = body[:note.start(2)] + note.group(2) + ", " + "d" + link[3:] + body[note.end(2):]
            else:
                body = body[:doi.start()] + "  note      = {" + link + "},\n" + body[doi.start():]
        body = re.sub(r"(?m)^(\s*title\s*=\s*\{.*?)``(.*?)''", r"\1`\2'", body)
        return body
    return re.sub(r"@\w+\{[^,]+,.*?\n\}", fix, bib, flags=re.S)


def check_fonts(pdf):
    """pdffonts-style check with pypdf: every font embedded, none Type 3 (fonts inside figures included)."""
    from pypdf import PdfReader

    seen, problems = {}, []

    def walk(res, depth=0):
        res = res.get_object() if res is not None else None
        if not res or depth > 10:
            return
        for _, f in (res.get("/Font") or {}).items():
            f = f.get_object()
            sub, name = str(f.get("/Subtype")), str(f.get("/BaseFont", "?"))
            desc = f.get("/FontDescriptor")
            if sub == "/Type0":
                desc = f["/DescendantFonts"][0].get_object().get("/FontDescriptor")
            desc = desc.get_object() if desc is not None else {}
            emb = any(k in desc for k in ("/FontFile", "/FontFile2", "/FontFile3"))
            seen[name] = (sub, emb)
            if sub == "/Type3":
                walk(f.get("/Resources"), depth + 1)
        for _, x in (res.get("/XObject") or {}).items():
            x = x.get_object()
            if x.get("/Subtype") == "/Form":
                walk(x.get("/Resources"), depth + 1)

    for page in PdfReader(str(pdf)).pages:
        walk(page.get("/Resources"))
    for name, (sub, emb) in sorted(seen.items()):
        if sub == "/Type3":
            problems.append(f"Type 3 font: {name}")
        elif not emb:
            problems.append(f"font not embedded: {name} ({sub})")
    return seen, problems


def build(name):
    cwd, main = VERSIONS[name]
    if name in ("ieee", "anon"):
        bib = (PAPER / "references.bib").read_text(encoding="utf-8")
        (cwd / "references_ieee.bib").write_text(ieee_bib(bib), encoding="utf-8")
    cmd = [TECTONIC, "-X", "compile", main, "--keep-logs", "--keep-intermediates"]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log_path = cwd / main.replace(".tex", ".log")
    log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    problems = []
    if r.returncode != 0:
        problems.append("tectonic failed:\n" + (r.stderr or r.stdout)[-3000:])
    for pat, what in [(r"Overfull \\[hv]box[^\n]*", "overfull box"),
                      (r"LaTeX Warning: Reference [^\n]*undefined[^\n]*", "undefined reference"),
                      (r"LaTeX Warning: Citation [^\n]*undefined[^\n]*", "undefined citation"),
                      (r"There were undefined references", "undefined references"),
                      (r"Package numbers Error[^\n]*", "undefined number macro"),
                      (r"LaTeX Warning: Label [^\n]*multiply defined[^\n]*", "duplicate label"),
                      (r"Missing character: [^\n]*", "missing glyph")]:
        for m in re.finditer(pat, log):
            problems.append(f"{what}: {m.group(0)[:160]}")
    blg = cwd / main.replace(".tex", ".blg")
    if blg.exists():
        for m in re.finditer(r"Warning--[^\n]*", blg.read_text(encoding="utf-8", errors="replace")):
            problems.append(f"bibtex: {m.group(0)[:160]}")
    pdf = cwd / main.replace(".tex", ".pdf")
    pages, info = None, ""
    if pdf.exists():
        tex = cwd / ("main_ieee.tex" if name == "anon" else main)
        pages = clean_metadata(pdf, title_from_tex(tex), ANON_AUTHOR if name == "anon" else AUTHOR)
        fonts, font_problems = check_fonts(pdf)
        problems += font_problems
        from pypdf import PdfReader
        sizes = {(round(float(p.mediabox.width), 1), round(float(p.mediabox.height), 1)) for p in PdfReader(str(pdf)).pages}
        info = f"{len(fonts)} fonts, all embedded, no Type 3" if not font_problems else f"{len(fonts)} fonts"
        info += f"; page size {'US letter' if sizes == {LETTER} else sizes}"
        if name in ("ieee", "anon"):
            if pages != IEEE_PAGES:
                problems.append(f"{pages} pages (IEEE limit: exactly {IEEE_PAGES})")
            if sizes != {LETTER}:
                problems.append(f"page size {sizes}, not US letter")
    return pages, problems, info


def clean_metadata(pdf, title, author=AUTHOR):
    """Keep only /Title and /Author in the document information; drop XMP metadata. Returns the page count."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import DictionaryObject, NameObject, TextStringObject

    reader = PdfReader(str(pdf))
    writer = PdfWriter(clone_from=reader)
    info = DictionaryObject({NameObject("/Title"): TextStringObject(title),
                             NameObject("/Author"): TextStringObject(author)})
    writer._info = writer._add_object(info)  # replaces the Producer/Creator/dates that tectonic and pypdf add
    root = writer._root_object
    if "/Metadata" in root:
        del root["/Metadata"]
    tmp = pdf.with_suffix(".tmp.pdf")
    with open(tmp, "wb") as fh:
        writer.write(fh)
    shutil.move(tmp, pdf)
    check = PdfReader(str(pdf))
    keys = sorted(check.metadata.keys()) if check.metadata else []
    if keys != ["/Author", "/Title"]:
        raise SystemExit(f"{pdf.name}: metadata keys {keys}")
    return len(check.pages)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(VERSIONS))
    args = ap.parse_args()
    failed = False
    for name in ([args.only] if args.only else list(VERSIONS)):
        pages, problems, info = build(name)
        print(f"{name}: {pages} pages, {len(problems)} problems; {info}")
        for p in problems:
            print("  ", p)
        failed |= bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
