"""Convert the Claude Doc export (source_doc_export.md) into body.tex and abstract.tex for main.tex.

Run: python3 build.py && latexmk -pdf main.tex
Text is taken verbatim from the doc; only markup changes (citations, figures, tables, section numbers).
"""
import re, subprocess

SRC = "source_doc_export.md"
md = open(SRC, encoding="utf-8").read()

# ---------- citations ----------
KEYS = {
    "Betley et al., 2025": "betley2025", "Bricken et al., 2024": "bricken2024", "Butlin et al., 2023": "butlin2023",
    "Campbell and Fiske, 1959": "campbell1959", "Clymer et al., 2024": "clymer2024", "Cronbach and Meehl, 1955": "cronbach1955",
    "Deeb and Roger, 2024": "deeb2024", "Greenblatt et al., 2024": "greenblatt2024", "Han et al., 2026": "han2026",
    "Hewitt and Liang, 2019": "hewitt2019", "Hubinger et al., 2024": "hubinger2024", "Kaiser and Enderby, 2026": "kaiser2026",
    "Keeling et al., 2024": "keeling2024", "Long et al., 2024": "long2024", "\u0141ucki et al., 2024": "lucki2024",
    "Macar et al., 2026": "macar2026", "MacDiarmid et al., 2024": "macdiarmid2024", "Marks et al., 2025": "marks2025",
    "Mehta et al., 2026": "mehta2026", "Minder et al., 2026": "minder2026", "Murre and Chessa, 2023": "murre2023",
    "Perez and Long, 2023": "perez2023", "Shao et al., 2025": "shao2025", "Sheshadri et al., 2026": "sheshadri2026",
    "Tagliabue and Dung, 2026": "tagliabue2026", "Takehi et al., 2026": "takehi2026", "Wallach et al., 2025": "wallach2025",
    "Xiao et al., 2026": "xiao2026", "Zou et al., 2023": "zou2023",
}

md = md.replace("\\[", "[").replace("\\]", "]").replace("&#91;", "[").replace("&#32;", " ")
# clean bold marks the doc export leaves on single spaces and full stops
md = md.replace("** **", " ").replace("**.**", ".")
md = "\n".join(l if l.lstrip().startswith("|") else re.sub(r"\*\*([^*\n]+?)[ \t]+\*\*(?=\S)", r"**\1** ", l) for l in md.split("\n"))


def citep(m):
    parts = [p.strip() for p in m.group(1).split(";")]
    if all(p in KEYS for p in parts):
        return "`\\citep{" + ",".join(KEYS[p] for p in parts) + "}`{=latex}"
    return m.group(0)


md = re.sub(r"\[([^\[\]]+?, \d{4}(?:; [^\[\]]+?, \d{4})*)\]", citep, md)
# narrative citations: "Han et al. [2026]" -> \citet{han2026}
def citet(m):
    k = f"{m.group(1)}, {m.group(2)}"
    return "`\\citet{" + KEYS[k] + "}`{=latex}" if k in KEYS else m.group(0)
md = re.sub(r"([A-Z\u0141][\w\u0141-]+ (?:et al\.|and [A-Z][a-z]+)) \[(\d{4})\]", citet, md)

# ---------- cut the document into abstract, body, references, appendix ----------
lines = md.split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("## Abstract"))
md = "\n".join(lines[start:])
abstract = md.split("## Abstract", 1)[1].split("\n## ", 1)[0].strip()
rest = "## " + md.split("## Abstract", 1)[1].split("\n## ", 1)[1]
body, after = rest.split("## References", 1)
appendix = after.split("\n## Appendix A", 1)[1]
appendix = "## Appendix A" + appendix
# drop empty headings and stray empty sections left in the doc
body = re.sub(r"\n## 7 future work and discussion\s*\n", "\n", body)
appendix = re.sub(r"\n##\s*(?=\n|$)", "\n", appendix)

# ---------- figures ----------
FIGS = {  # caption number -> (file, width)
    "1a": ("figures/fig1a_game.pdf", "0.55\\linewidth"), "1b": ("figures/fig1b_models.pdf", "0.9\\linewidth"),
    "2": ("figures/alt_fig2_prompt_vs_training.pdf", "0.85\\linewidth"),
    "3": ("figures/alt_fig3_training_not_avoidance.pdf", "0.8\\linewidth"),
    "4": ("figures/alt_fig4_relearn_and_probe.pdf", "0.8\\linewidth"),
    "A1": ("figures/figA_all_instruments.pdf", "\\linewidth"), "A2": ("figures/alt_figA2_hiding.pdf", "0.75\\linewidth"),
}


def latex_inline(text):
    out = subprocess.run(["pandoc", "-f", "markdown", "-t", "latex", "--wrap=none"], input=text,
                         capture_output=True, text=True, check=True).stdout.strip()
    return out


def fig_block(num, caption):
    f, w = FIGS[num]
    cap = latex_inline(caption)
    return ("```{=latex}\n\\begin{figure}[!ht]\n\\centering\n"
            f"\\includegraphics[width={w}]{{{f}}}\n\\setfignum{{{num}}}\n\\caption{{{cap}}}\n\\label{{fig:{num}}}\n"
            "\\end{figure}\n```")


def figures(text):
    pat = re.compile(r"\[image: Figure ([0-9A-Z]+[ab]?)[^\]]*\]\s*\n\s*\n\*Figure \1\. (.+?)\*\n")
    return pat.sub(lambda m: fig_block(m.group(1), m.group(2)) + "\n", text)


# ---------- tables ----------
def cell(c):
    return latex_inline(c.strip()) if c.strip() else ""


def table_block(num, caption, rows, wide):
    ncol = len(rows[0])
    head = " & ".join("\\textbf{" + cell(c) + "}" for c in rows[0]) + " \\\\"
    body = "\n".join(" & ".join(cell(c) for c in r) + " \\\\" for r in rows[1:])
    if ncol == 2:
        spec = "@{}l X@{}"
    else:
        spec = "@{}>{\\raggedright\\arraybackslash}p{2.6cm}" + " >{\\raggedright\\arraybackslash}X" * (ncol - 1) + "@{}"
    size = "\\scriptsize" if wide else "\\small"
    return ("```{=latex}\n\\begin{table}[!ht]\n\\centering\n" + size + "\n\\setlength{\\tabcolsep}{3pt}\n"
            f"\\settabnum{{{num}}}\n\\caption{{{latex_inline(caption)}}}\n\\label{{tab:{num}}}\n"
            f"\\begin{{tabularx}}{{\\linewidth}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n"
            "\\end{tabularx}\n\\end{table}\n```")


def tables(text):
    pat = re.compile(r"\*Table ([0-9A-Z]+)\. (.+?)\*\n\n((?:\|.*\|\n)+)")
    def rep(m):
        rows = [[c for c in r.strip().strip("|").split(" | ")] for r in m.group(3).strip().split("\n")]
        rows = [r for r in rows if not re.fullmatch(r"\s*:?-{3,}:?\s*", r[0])]
        return table_block(m.group(1), m.group(2), rows, wide=len(rows[0]) > 4) + "\n"
    return pat.sub(rep, text)


# ---------- headings ----------
def headings(text, appendix=False):
    text = re.sub(r"^## Appendix [A-Z]: (.+)$", r"# \1", text, flags=re.M)
    text = re.sub(r"^## \d+ (.+)$", r"# \1", text, flags=re.M)
    text = re.sub(r"^### \d+\.\d+ (.+)$", r"## \1", text, flags=re.M)
    return text


def convert(text, appendix=False):
    text = tables(figures(text))
    text = headings(text, appendix)
    return subprocess.run(["pandoc", "-f", "markdown+raw_attribute", "-t", "latex", "--wrap=preserve",
                           "--top-level-division=section"], input=text, capture_output=True, text=True,
                          check=True).stdout


open("abstract.tex", "w").write(latex_inline(abstract) + "\n")
open("body.tex", "w").write(convert(body))
app = convert(appendix, appendix=True)
app = re.sub(r"(\\hypertarget\{[^}]*\}\{%\n\\section)", r"\\FloatBarrier\n\1", app)
open("appendix.tex", "w").write(app)
print("ok")
