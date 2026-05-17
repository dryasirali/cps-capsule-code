"""Scan manuscript sources and extracted PDF text for encoding artifacts."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_EXTENSIONS = {".tex", ".bib", ".md", ".csv", ".py", ".yaml", ".yml", ".txt"}
SKIP_DIRS = {".pytest_cache", "__pycache__"}
PDF_TEXT_DIR = ROOT / "results" / "pdf_review"
BAD_CHARS = {
    "\ufeff": "byte-order mark",
    "\ufffd": "replacement character",
    "\ufffe": "noncharacter U+FFFE",
    "\u00ad": "soft hyphen",
    "\u200b": "zero-width space",
    "\u200c": "zero-width non-joiner",
    "\u200d": "zero-width joiner",
    "\u2060": "word joiner",
}
BROKEN_PATTERNS = [
    re.compile(r"cer\s*[\ufffe\ufffd\u00ad]\s*tified", re.IGNORECASE),
    re.compile(r"held\s*[\ufffe\ufffd\u00ad]\s*out", re.IGNORECASE),
    re.compile(r"double\s*[\ufffe\ufffd\u00ad]\s*integrator", re.IGNORECASE),
    re.compile(r"at\s*[\ufffe\ufffd\u00ad]\s*tacks", re.IGNORECASE),
    re.compile(r"coordi\s*[\ufffe\ufffd\u00ad]\s*nator", re.IGNORECASE),
    re.compile(r"in\s*[\ufffe\ufffd\u00ad]\s*tegrity", re.IGNORECASE),
    re.compile(r"re\s*[\ufffe\ufffd\u00ad]\s*handover", re.IGNORECASE),
    re.compile(r"re\s*[\ufffe\ufffd\u00ad]\s*covery", re.IGNORECASE),
    re.compile(r"crypt\s*[\ufffe\ufffd\u00ad]\s*ographic", re.IGNORECASE),
    re.compile(r"denial\s*[\ufffe\ufffd\u00ad]\s*of\s*[\ufffe\ufffd\u00ad]\s*service", re.IGNORECASE),
    re.compile(r"com\s*[\ufffe\ufffd\u00ad]\s*mand", re.IGNORECASE),
    re.compile(r"cyber\s*[\ufffe\ufffd\u00ad]\s*physical", re.IGNORECASE),
    re.compile(r"communi\s*[\ufffe\ufffd\u00ad]\s*cation", re.IGNORECASE),
    re.compile(r"inter\s*[\ufffe\ufffd\u00ad]\s*pretation", re.IGNORECASE),
    re.compile(r"avail\s*[\ufffe\ufffd\u00ad]\s*ability", re.IGNORECASE),
    re.compile(r"Engineer\s*[\ufffe\ufffd\u00ad]\s*ing", re.IGNORECASE),
]


def iter_source_files() -> list[Path]:
    roots = [
        ROOT / "paper",
        ROOT / "supplementary",
        ROOT / "analysis",
        ROOT / "experiments",
        ROOT / "simulation",
        ROOT / "config",
        ROOT / "tools",
        ROOT / "results" / "tables",
        ROOT / "results" / "reproducibility_report.md",
        ROOT / "README.md",
        ROOT / "Makefile",
    ]
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
            continue
        for path in root.rglob("*"):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.name.endswith("_review.txt"):
                continue
            if path.is_file() and path.suffix.lower() in SOURCE_EXTENSIONS:
                files.append(path)
    return files


def scan_text(path: Path, text: str, *, allow_form_feed: bool = False) -> list[str]:
    problems: list[str] = []
    for ch, name in BAD_CHARS.items():
        count = text.count(ch)
        if count:
            problems.append(f"{path}: {name} x{count}")
    for pattern in BROKEN_PATTERNS:
        if pattern.search(text):
            problems.append(f"{path}: broken PDF-hyphenation pattern `{pattern.pattern}`")
    for idx, ch in enumerate(text):
        code = ord(ch)
        if code < 32 and ch not in "\n\r\t" and not (allow_form_feed and ch == "\x0c"):
            problems.append(f"{path}: control character U+{code:04X} at offset {idx}")
            break
    return problems


def available_pdftotext() -> str | None:
    exe = shutil.which("pdftotext")
    if exe is None:
        miktex = Path.home() / "AppData" / "Local" / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / "pdftotext.exe"
        if miktex.exists():
            exe = str(miktex)
    return exe


def extract_pdf_texts() -> list[Path]:
    exe = available_pdftotext()
    if exe is None:
        return []
    PDF_TEXT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = [
        (ROOT / "paper" / "main.pdf", PDF_TEXT_DIR / "main.txt"),
        (ROOT / "paper" / "main_revised.pdf", PDF_TEXT_DIR / "main_revised.txt"),
        (ROOT / "paper" / "main_revised_latest.pdf", PDF_TEXT_DIR / "main_revised_latest.txt"),
        (ROOT / "paper" / "main_complete.pdf", PDF_TEXT_DIR / "main_complete.txt"),
        (ROOT / "supplementary" / "supplementary.pdf", PDF_TEXT_DIR / "supplementary.txt"),
    ]
    outputs: list[Path] = []
    for pdf, out in pdfs:
        if not pdf.exists():
            continue
        subprocess.run([exe, "-enc", "UTF-8", "-nopgbrk", str(pdf), str(out)], check=True)
        outputs.append(out)
    return outputs


def main() -> int:
    problems: list[str] = []
    for path in iter_source_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            problems.append(f"{path}: cannot decode as UTF-8 ({exc})")
            continue
        problems.extend(scan_text(path.relative_to(ROOT), text))
    pdf_texts = extract_pdf_texts()
    for pdf_text in pdf_texts:
        text = pdf_text.read_text(encoding="utf-8", errors="replace")
        problems.extend(scan_text(pdf_text.relative_to(ROOT), text, allow_form_feed=True))
    if not pdf_texts:
        print("pdftotext not available; source scan only.")
    if problems:
        print("Artifact check failed:")
        for item in problems:
            print(f"- {item}")
        return 1
    print("Artifact check passed: no suspicious Unicode/control artifacts found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
