"""IEEE Transactions version of the paper (IEEEtran, journal mode).

  python scripts/build_ieee.py          (or: ctc ieee)

Fills docs/reports/ieee/paper.tex with tables built from the same harness outputs as build_paper.py and
writes an Overleaf-ready folder + zip:
  results/paper/ieee/{paper.tex, tables/*.tex, figs/*.png}
  results/paper/chase_the_cloud_ieee_overleaf.zip
If a LaTeX engine is on PATH (tectonic, latexmk or pdflatex), it also compiles results/paper/ieee/paper.pdf.
The figures contain EUMETSAT imagery: keep the zip and the PDF private.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import build_paper as bp  # noqa: E402  (imports ctc + torch first: Windows DLL order)

TEX = REPO / "docs/reports/ieee/paper.tex"
OUT = REPO / "results/paper/ieee"

TEXT_MAP = [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("–", "--"), ("−", "$-$"), ("≥", r"$\geq$"),
            ("≤", r"$\leq$"), ("±", r"$\pm$"), ("×", r"$\times$"), ("µ", r"$\mu$"), ("°", r"$^\circ$")]


def tex_text(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in TEXT_MAP:
        s = s.replace(a, b)
    s = re.sub(r"<sub>(.+?)</sub>", r"$_{\1}$", s)
    return s.replace("$$", "")


def tex_cell(cell: str) -> str:
    """One markdown table cell -> LaTeX. '**v<br><span class='ci'>[lo, hi]</span>**' -> stacked value + CI."""
    cell = cell.strip()
    bold = cell.startswith("**") and cell.endswith("**")
    if bold:
        cell = cell[2:-2]
    m = re.match(r"(.*?)<br><span class='ci'>(.*?)</span>$", cell)
    val, ci = (m.group(1), m.group(2)) if m else (cell, None)
    v = tex_text(val)
    if bold:
        v = rf"\textbf{{{v}}}"
    if ci:
        return rf"\makecell{{{v}\\{{\scriptsize {tex_text(ci)}}}}}"
    return v


def md_rows(md: str) -> list[list[str]]:
    lines = [ln for ln in md.strip().splitlines() if ln.startswith("|")]
    return [[c for c in ln.strip().strip("|").split(" | ")] for ln in lines[2:]]


def bp_header(md: str) -> list[str]:
    """Header cells of a markdown table."""
    first = next(ln for ln in md.strip().splitlines() if ln.startswith("|"))
    return first.strip().strip("|").split(" | ")


def tabular(md: str, cols: str, header: str) -> str:
    body = "\n".join(" & ".join(tex_cell(c) for c in r) + r" \\" for r in md_rows(md))
    return "\n".join([rf"\begin{{tabular}}{{{cols}}}", r"\toprule", header.strip(), r"\midrule", body,
                      r"\bottomrule", r"\end{tabular}"]) + "\n"


HEADERS = {
    "TABLE_MAIN": ("lcccccccc", r"""
 & \multicolumn{2}{c}{MAE (K)} & \multicolumn{2}{c}{CRPS (K)} & \multicolumn{2}{c}{CSI$_{235}$} & FSS$_{30\,\mathrm{km}}$ & PSD-hf \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}
Model & 60 & 180 & 60 & 180 & 60 & 180 & 60 & 180 \\"""),
    "TABLE_PROB": ("lcccccc", r"""
 & Spread--skill & \multicolumn{2}{c}{90\,\% coverage, 60 min} & Conformal coverage & Width & Brier, 60 min \\
\cmidrule(lr){3-4}
Model & 60 / 180 min & raw & conformal & 15--180 min & 60 min (K) & raw / calibrated \\"""),
    "TABLE_VAL": ("lcccccc", r"""
 & \multicolumn{2}{c}{MAE (K)} & \multicolumn{2}{c}{CRPS (K)} & \multicolumn{2}{c}{CSI$_{235}$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Model & Val & Test & Val & Test & Val & Test \\"""),
    "TABLE_CIOBJ": ("llcccc", r"Model & Scoring & Hit rate & FAR & CSI & Predicted / observed \\"),
    "TABLE_COST": ("lccc", r"Model & Parameters (trainable) & Members & s / forecast \\"),
    "TABLE_DATA": ("llrr", r"Split & Period & 15-min slots & Valid scans \\"),
    "TABLE_CASES": ("lccccc", r"""
 & Storm area & \multicolumn{2}{c}{MAE (K): B1 / B2 / M1} & \multicolumn{2}{c}{Storm pixels with M1 $P\geq0.5$} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Case (forecast issued) & 60 min & 60 min & 180 min & 60 min & 180 min \\"""),
}


def cases_md_split(md: str) -> str:
    """Cases table: split the 'a % / b %' column into two LaTeX columns."""
    lines = md.strip().splitlines()
    out = lines[:2]
    for ln in lines[2:]:
        cells = ln.strip().strip("|").split(" | ")
        cells = cells[:-1] + [c.strip() for c in cells[-1].split(" / ")]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_diffs(ci: dict) -> str:
    """Paired differences, one row per pair, estimate over its 95 % CI (compact version of the 30-row list)."""
    mets = [("mae", 60), ("mae", 180), ("crps", 60), ("crps", 180), ("csi_235", 60), ("csi_235", 180)]
    pairs: dict[str, dict] = {}
    for k, v in ci["diffs"].items():
        pair, met = k.split(": ")
        pairs.setdefault(pair, {})[met] = v
    short = {"persistence": "B0", "optflow": "B1", "unet_b2": "B2", "flow_b3_res": "B3", "flow_m1_res": "M1"}
    rows = []
    for pair, d in pairs.items():
        a, b = pair.split(" - ")
        cells = [f"{short.get(a, a)} $-$ {short.get(b, b)}"]
        for name, lead in mets:
            v = d.get(f"{name}@{lead}")
            if not v:
                cells.append("--")
                continue
            nd = 3 if name.startswith("csi") else 2
            est = f"{v['est']:+.{nd}f}".replace("-", "$-$")
            lohi = f"[{v['lo']:+.{nd}f}, {v['hi']:+.{nd}f}]".replace("-", "$-$")
            est = est if v["excludes_zero"] else est + r"$^{\dagger}$"
            cells.append(rf"\makecell{{{est}\\{{\scriptsize {lohi}}}}}")
        rows.append(" & ".join(cells) + r" \\")
    head = r"""
 & \multicolumn{2}{c}{MAE (K)} & \multicolumn{2}{c}{CRPS (K)} & \multicolumn{2}{c}{CSI$_{235}$} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Pair (A $-$ B) & 60 & 180 & 60 & 180 & 60 & 180 \\"""
    return "\n".join([r"\begin{tabular}{lcccccc}", r"\toprule", head.strip(), r"\midrule", *rows, r"\bottomrule",
                      r"\end{tabular}"]) + "\n"


def compile_pdf(folder: Path) -> Path | None:
    for cmd in (["tectonic", "-X", "compile", "paper.tex"], ["latexmk", "-pdf", "-interaction=nonstopmode", "paper.tex"],
                ["pdflatex", "-interaction=nonstopmode", "paper.tex"]):
        if shutil.which(cmd[0]):
            runs = 2 if cmd[0] == "pdflatex" else 1
            for _ in range(runs):
                subprocess.run(cmd, cwd=folder, check=False)
            pdf = folder / "paper.pdf"
            return pdf if pdf.exists() else None
    return None


def main():
    a = bp.arg_parser().parse_args()
    subs, test, ci = bp.build_inputs(a)
    if not ci:
        raise SystemExit("docs/reports/ci_test.json missing: run `make ci` first")
    for sub in ("tables", "figs"):                   # clear old files (not the folders: they may be open)
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for f in (OUT / sub).glob("*"):
            f.unlink()
    subs["TABLE_CASES"] = cases_md_split(subs["TABLE_CASES"])
    headers = dict(HEADERS)
    if len(bp_header(subs["TABLE_CIOBJ"])) == 4:     # no docs/reports/ci_consensus.json: harness scores only
        headers["TABLE_CIOBJ"] = ("lccc", r"Model & Hit rate & FAR & Predicted objects \\")
    for key, (cols, head) in headers.items():
        (OUT / "tables" / f"{key.lower().removeprefix('table_')}.tex").write_text(
            tabular(subs[key], cols, head), encoding="utf-8")
    (OUT / "tables/diffs.tex").write_text(table_diffs(ci), encoding="utf-8")
    (OUT / "tables/macros.tex").write_text(
        f"\\newcommand{{\\NTest}}{{{subs['N_TEST']}}}\n\\newcommand{{\\NDays}}{{{subs['N_DAYS']}}}\n", encoding="utf-8")
    for p in [bp.FIG / f for f in ("fig_leads.png", "fig_calibration.png", "fig_realism.png", "fig_training.png")] + \
             [bp.OUT / "figs" / "fig_case_wayanad.png"]:
        shutil.copy(p, OUT / "figs" / p.name)
    shutil.copy(TEX, OUT / "paper.tex")
    zp = REPO / "results/paper/chase_the_cloud_ieee_overleaf.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file() and f.suffix in (".tex", ".png"):
                z.write(f, f.relative_to(OUT).as_posix())
    print("overleaf zip:", zp)
    pdf = compile_pdf(OUT)
    print("pdf:", pdf if pdf else "no LaTeX engine on PATH: upload the zip to Overleaf (New Project -> Upload Project)")


if __name__ == "__main__":
    main()
