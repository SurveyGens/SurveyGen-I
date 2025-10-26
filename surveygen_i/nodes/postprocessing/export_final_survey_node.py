import os
import re
import html
import shutil
import subprocess
import textwrap
import pathlib
from typing import List, Dict

import asyncio
import bibtexparser

from surveygen_i.tools.log_utils import log_step
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt


# ===============================================================
# Main export entrypoint
# ===============================================================
async def export_final_survey_node(state: Dict, llm_service) -> Dict:
    """
    Export the survey in both *original* and (if present) *refined* versions.

    Creates artifacts under: `<output_base_dir>/acm/`
      - Markdown:  final_survey_<suffix>.md
      - LaTeX:     final_survey_<suffix>.tex
      - (Attempts) PDF via Tectonic if available

    It will:
      1) Convert each subsection's Markdown to LaTeX via the LLM.
      2) Assemble sections/subsections, figures, tables, abstract, and glossary.
      3) Insert into the ACM LaTeX template and try to compile a PDF.

    Args:
        state: Pipeline state. Expected keys include:
               - output_base_dir
               - survey_outline
               - subsection_contents
               - new_subsection_contents (optional)
               - generated_tables (optional)
               - abstract, title, term_glossary (optional)
        llm_service: LLM handle passed to `call_llm`.

    Returns:
        The (unmodified) input `state`.
    """
    export_dir = os.path.join(state["output_base_dir"], "acm")
    os.makedirs(export_dir, exist_ok=True)

    # Export original version
    await export_version(
        name="original",
        subsection_contents=state.get("subsection_contents", {}),
        suffix="original",
        state=state,
        llm_service=llm_service,
    )

    # Export refined version (if available)
    if "new_subsection_contents" in state:
        await export_version(
            name="refined",
            subsection_contents=state["new_subsection_contents"],
            suffix="refined",
            state=state,
            llm_service=llm_service,
        )

    return state


# ===============================================================
# Helper utilities
# ===============================================================
def escape_latex(text: str) -> str:
    """
    Escape LaTeX-sensitive characters inside plain text blocks
    to avoid compilation errors when inserted into LaTeX.
    """
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("$", "\\$")
        .replace("#", "\\#")
        .replace("_", "\\_")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("~", "\\textasciitilde{}")
        .replace("^", "\\textasciicircum{}")
    )


def format_table_markdown(path: str) -> str:
    """
    Read a generated table's Markdown file and wrap with newlines,
    so it merges cleanly into the main Markdown export.
    """
    with open(path, "r", encoding="utf-8") as f:
        return "\n" + f.read().strip() + "\n"


# ===============================================================
# Version-specific export (original/refined)
# ===============================================================
async def export_version(name: str, subsection_contents: Dict, suffix: str, state, llm_service):
    """
    Export a specific *version* of the survey (original or refined).

    Steps:
      - Walk the outline to collect subsection content.
      - Convert each subsection's Markdown → LaTeX concurrently via LLM.
      - Assemble full LaTeX + Markdown bodies (sections, figs, tables).
      - Insert into ACM template; escape .bib; attempt PDF build.

    Args:
        name: Human-friendly name ("original" or "refined") for logs.
        subsection_contents: Dict mapping "Section::Subsection" → {"content": ...}
        suffix: Suffix in output filenames (e.g., "original", "refined").
        state: Global pipeline state (outline, tables, figures, etc.).
        llm_service: LLM handle to convert markdown → LaTeX.
    """
    outline = state["survey_outline"]
    tables_meta = state.get("generated_tables", {})
    export_dir = os.path.join(state["output_base_dir"], "acm")
    os.makedirs(export_dir, exist_ok=True)
    latex_template_path = os.path.join(export_dir, "acm_template.tex")

    # ------------------ Step 1: Prepare keys & contents ------------------
    convert_tasks = []  # list of (key, content) to convert via LLM
    key_to_meta = {}    # metadata for locating/labeling each subsection

    for i, section in enumerate(outline.get("sections", []), 1):
        section_title = section["section_title"]
        for j, subsection in enumerate(section.get("subsections", []), 1):
            subsection_title = subsection["subsection_title"]
            key = f"{section_title}::{subsection_title}"
            content = subsection_contents.get(key, {}).get("content", "").strip()
            if content:
                convert_tasks.append((key, content))
            key_to_meta[key] = {
                "i": i,
                "j": j,
                "section_title": section_title,
                "subsection_title": subsection_title,
                "label": f"subsec:{i}.{j}",
                "tag": f"subsection::{key}",
            }

    # -------------- Step 2: Convert Markdown → LaTeX (concurrent) --------------
    print("Converting markdown to LaTeX (concurrently)...")
    semaphore = asyncio.Semaphore(10)

    async def convert_single(key, content):
        async with semaphore:
            try:
                return key, await convert_md_to_latex_with_llm(content, llm_service)
            except Exception as e:
                print(f"Failed to convert {key} to LaTeX: {e}")
                return key, "% (conversion failed)"

    results = await asyncio.gather(*[convert_single(k, c) for k, c in convert_tasks])
    subsection_latex_blocks = {k: v for k, v in results}

    # ---------------- Step 3: Assemble LaTeX and Markdown content ----------------
    body_tex = []
    body_md = []

    for i, section in enumerate(outline.get("sections", []), 1):
        section_title = section["section_title"]
        section_label = f"sec:{i}"

        # Section headers
        body_tex.append(f"\\section{{{escape_latex(section_title)}}}\\label{{{section_label}}}")
        body_md.append(f"## {section_title}\n")

        # Optional: section-level structure figure
        section_figs = state.get("structure_figures", [])
        matched_fig = next((fig for fig in section_figs if fig["location"] == str(i)), None)
        if matched_fig:
            body_tex.append("\n% --- Section Structure Figure ---")
            body_tex.append(matched_fig["latex_code"])
            body_tex.append("% --- End Section Structure Figure ---\n")

        # Subsections
        for j, subsection in enumerate(section.get("subsections", []), 1):
            subsection_title = subsection["subsection_title"]
            key = f"{section_title}::{subsection_title}"
            meta = key_to_meta[key]
            content = subsection_contents.get(key, {}).get("content", "").strip()

            # Subsection headers
            body_tex.append(f"\\subsection{{{escape_latex(subsection_title)}}}\\label{{{meta['label']}}}")
            body_md.append(f"### {subsection_title}\n\n{content}\n")

            # Insert converted LaTeX body
            latexified = subsection_latex_blocks.get(key, "% (no content yet)")
            body_tex.append(latexified)

            # After the very last subsection of the first section, append the full overview figure
            if i == 1 and j == len(section.get("subsections", [])) and "survey_overview_figure" in state:
                body_tex.append("\n% --- Full Survey Structure Overview ---")
                body_tex.append(state["survey_overview_figure"]["latex_code"])
                body_tex.append("\n% --- End Full Survey Structure Overview ---")

            # Include any generated tables (Markdown + LaTeX)
            table_info = tables_meta.get(meta["tag"], {})
            if "markdown_path" in table_info:
                body_md.append(format_table_markdown(table_info["markdown_path"]))
            if "tex_path" in table_info:
                try:
                    with open(table_info["tex_path"], "r", encoding="utf-8") as f:
                        table_tex = f.read()
                    body_tex.append("")  # spacer
                    body_tex.append(f"% --- Begin Table: {meta['tag']} ---")
                    body_tex.append(table_tex.strip())
                    body_tex.append(f"% --- End Table: {meta['tag']} ---")
                except Exception as e:
                    log_step(state, f"Export::{key}", "Failed to load LaTeX table", str(e))

    # ---------------- Step 4: Insert into template and compile ----------------
    abstract_text = escape_latex(state.get("abstract", "This article explores..."))
    research_title = escape_latex(state.get("title", "Untitled Survey"))
    glossary_tex = format_glossary_latex(state.get("term_glossary", []))

    md_path = os.path.join(export_dir, f"final_survey_{suffix}.md")
    tex_path = os.path.join(export_dir, f"final_survey_{suffix}.tex")

    # Save Markdown (for readers)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(body_md))

    # Fill the ACM template with title/abstract/content/glossary
    insert_into_template(
        template_path=latex_template_path,
        output_tex=tex_path,
        replacements={
            "TITLE": research_title,
            "ABSTRACT": abstract_text,
            "CONTENT": "\n".join(body_tex),
            "GLOSSARY": glossary_tex,
        },
    )

    # Escape BibTeX special characters to prevent compilation issues
    bib_path = os.path.join(export_dir, "references_master.bib")
    escape_bibtex_file(bib_path)

    # Try to compile the LaTeX with tectonic
    try:
        compile_tex(tex_path)
    except Exception as e:
        log_step(state, f"Export::{name}", f"LaTeX compilation failed ({suffix})", str(e))
    else:
        log_step(state, f"Export::{name}", f"Compiled LaTeX to PDF ({suffix})", tex_path)

    log_step(state, f"Export::{name}", f"Exported final_survey_{suffix}.md and .tex")

    return state


def escape_latex_special_chars(text: str) -> str:
    """
    Escape LaTeX-sensitive characters in BibTeX fields.
    This version:
      - Unescapes HTML entities first.
      - Escapes only characters not already escaped (negative lookbehind).
    """
    text = html.unescape(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    pattern = re.compile(r"(?<!\\)([\\&%$#_{}~^])")
    return pattern.sub(lambda m: replacements[m.group(1)], text)


def escape_bibtex_file(bib_path: str):
    """
    In-place escape of LaTeX characters for all fields in a .bib file.

    NOTE: This is a blunt approach that escapes every field; it assumes
    template styles do not require raw LaTeX in BibTeX fields.
    """
    with open(bib_path, encoding="utf-8") as bibtex_file:
        bib_database = bibtexparser.load(bibtex_file)

    for entry in bib_database.entries:
        for key in entry:
            entry[key] = escape_latex_special_chars(entry[key])

    with open(bib_path, "w", encoding="utf-8") as bibtex_file:
        bibtexparser.dump(bib_database, bibtex_file)


def format_glossary_latex(glossary: List[Dict]) -> str:
    """
    Render the glossary (abbreviation/full term/first mention) as a LaTeX longtable.

    Columns:
      - Abbreviation
      - Full Term
      - Hyperlinked subsection label (e.g., "Section 2.1")
    """
    lines = [
        r"\renewcommand{\arraystretch}{1.2}",
        r"\setlength{\tabcolsep}{6pt}",
        r"\begin{small}",
        r"\begin{longtable}{>{\raggedright\arraybackslash}p{0.15\textwidth} >{\raggedright\arraybackslash}p{0.45\textwidth} >{\raggedright\arraybackslash}p{0.3\textwidth}}",
        r"\caption{Glossary of abbreviations and their first mentions.}",
        r"\label{tab:glossary} \\",
        r"\toprule",
        r"\textbf{Abbreviation} & \textbf{Full Term} & \textbf{Mentioned In} \\",
        r"\midrule",
        r"\endfirsthead",
        "",
        r"\toprule",
        r"\textbf{Abbreviation} & \textbf{Full Term} & \textbf{Mentioned In} \\",
        r"\midrule",
        r"\endhead",
        "",
        r"\midrule",
        r"\multicolumn{3}{r}{\emph{Continued on next page}} \\",
        r"\bottomrule",
        r"\endfoot",
        "",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for entry in glossary:
        abbr = escape_latex(entry.get("abbreviation", ""))
        full = escape_latex(entry.get("full_term", ""))
        section_id = entry.get("first_section_id", "").strip()
        label_ref = f"\\hyperref[subsec:{section_id}]{{Section {section_id}}}"
        lines.append(f"{abbr} & {full} & {label_ref} \\\\")

    lines.append(r"\end{longtable}")
    lines.append(r"\end{small}")

    return "\n".join(lines)


async def convert_md_to_latex_with_llm(md_content: str, llm):
    """
    Convert a Markdown fragment to ACM-style LaTeX using the LLM.

    Fallback:
      - If the LLM conversion fails, returns a safely escaped LaTeX text block.
    """
    prompt = load_prompt("postprocessing/md_to_acm_latex").format(content=md_content)
    try:
        tex_body = await call_llm(llm, prompt)
        print(tex_body)
        return tex_body.strip()
    except Exception as e:
        print(f"Failed to convert Markdown to LaTeX: {repr(e)}")
        return escape_latex(md_content)


def insert_into_template(template_path: str, output_tex: str, replacements: Dict[str, str]):
    """
    Fill placeholders in the ACM LaTeX template and write to `output_tex`.

    Placeholders must appear in the template as:
        %%__TITLE__%%, %%__ABSTRACT__%%, %%__CONTENT__%%, %%__GLOSSARY__%%
    """
    with open(template_path, "r", encoding="utf-8") as f:
        tex_template = f.read()

    for placeholder, replacement in replacements.items():
        tag = f"%%__{placeholder.upper()}__%%"
        tex_template = tex_template.replace(tag, replacement)

    with open(output_tex, "w", encoding="utf-8") as f:
        f.write(tex_template)

    print(f"Filled LaTeX template → {output_tex}")


def compile_tex(tex_path: str):
    """
    Attempt to compile a LaTeX file using (in order):

      1) tectonic (one-pass modern engine; handles bib automatically)

    If compilation fails, raises a RuntimeError with helpful context.
    """
    tex_path = pathlib.Path(tex_path).resolve()
    tex_dir = tex_path.parent
    tex_file = tex_path.name
    basename = tex_path.stem  # without extension

    # -------- helper: clean aux files ----------
    def _clean_aux():
        for ext in [".aux", ".bbl", ".blg", ".log", ".out", ".fdb_latexmk", ".fls"]:
            (tex_dir / f"{basename}{ext}").unlink(missing_ok=True)

    # -------- helper: run command ----------
    def _run(cmd, cwd=tex_dir):
        print("→", " ".join(cmd))
        res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(res.stdout)
        return res.returncode == 0

    _clean_aux()

    # === tectonic ===
    tectonic = shutil.which("tectonic")
    if tectonic:
        print(f"tectonic: {tectonic}")
        # tectonic handles multiple passes & bib automatically
        ok = _run([tectonic, "--synctex", "--keep-logs", tex_file])
        if ok:
            print("Compiled with tectonic")
            return

    # --- all failed ---
    raise RuntimeError(
        textwrap.dedent(
            f"""
            Failed to compile {tex_file}.
            Tried: tectonic ({tectonic}), but none succeeded.
            """
        )
    )
