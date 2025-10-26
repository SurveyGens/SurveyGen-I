from langgraph.types import Send
import json
from typing import List, Dict
from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt
from surveygen_i.tools.json_utils import parse_json_list

import os


def extract_bibkeys_from_bib_file(path: str) -> set:
    """
    Extract all BibTeX keys from a .bib file.

    We match patterns like:
        @article{KeyName,
        @inproceedings{AnotherKey,
    and return the set of keys ("KeyName", "AnotherKey", ...).

    Args:
        path: Absolute path to the .bib file.

    Returns:
        A set of unique bibkeys found in the file.

    Raises:
        FileNotFoundError: If the .bib file does not exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Bib file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return set(re.findall(r"@\w+\{([^,]+),", text))


def remove_invalid_bibkeys_regex(text: str, valid_bibkeys: set) -> str:
    """
    Remove invalid bibkeys inside square-bracket citations, preserving valid ones.

    Behavior:
      - Handles grouped citations like: [keyA; keyB; keyC]
      - Removes any invalid keys; if the group becomes empty, removes the whole bracket.
      - Prints a summary of removed keys for traceability.

    Args:
        text: Markdown or LaTeX-like text containing bracket-style citations.
        valid_bibkeys: Set of allowed/known bibkeys.

    Returns:
        Cleaned text with only valid bibkeys remaining in citations.
    """
    removed_keys = set()

    def clean_group(match):
        inner = match.group(1)
        bibkeys = [k.strip() for k in inner.split(";")]
        valid_group = [k for k in bibkeys if k in valid_bibkeys]
        invalid_group = [k for k in bibkeys if k not in valid_bibkeys]
        removed_keys.update(invalid_group)
        if not valid_group:
            return ""  # remove the whole bracket if empty after filtering
        return "[" + "; ".join(valid_group) + "]"

    cleaned_text = re.sub(r"\[([^\[\]]+?)\]", clean_group, text)

    if removed_keys:
        print(f"Removed bibkeys: {sorted(removed_keys)}")

    return cleaned_text


async def global_consistency_pipeline_node(state, llm):
    """
    Run a global post-processing pass over all subsections:

    Steps:
      0) Clean invalid citation keys against master .bib.
      1) Analyze logical conflicts and style issues (LLM).
      1.5) Generate an abstract (LLM).
      1.6) Generate an 'overview' subsection and insert into the outline.
      2) Resolve logical conflicts by rewriting (LLM).
      3) Batch-fix style issues (LLM).
      4) Reassemble refined content for preview.
      5) Extract and merge a glossary across sections (LLM).
      7) Final assembly of cleaned document and hand off to next node.

    Side effects:
      - Updates multiple fields in `state` including:
        'logic_conflict', 'style_issues', 'abstract',
        'survey_outline' (with an extra overview subsection),
        'new_subsection_contents', 'term_glossary'.
    """
    print("[Start] Global consistency pass")

    outline = state["survey_outline"]
    subsection_contents = state["subsection_contents"]

    merged_md = []
    numbered_keys = []

    # Merge the document content with numeric section labels for LLM analysis
    for i, section in enumerate(outline["sections"], 1):
        s_title = section["section_title"]
        merged_md.append(f"# {i}. {s_title}")
        for j, subsection in enumerate(section["subsections"], 1):
            sub_title = subsection["subsection_title"]
            key = f"{s_title}::{sub_title}"
            content = subsection_contents.get(key, {}).get("content", "(No content)")
            numbered_keys.append((f"{i}.{j}", key))
            merged_md.append(f"## {i}.{j}: {sub_title}\n\n{content.strip()}")

    full_md = "\n\n".join(merged_md).strip()
    print(f"Merged markdown content with {len(numbered_keys)} subsections.")

    # === Step 0: Clean invalid citations from subsection content ===
    print("[Step 0] Removing invalid bibkeys from subsection content")
    try:
        output_dir = state.get("output_base_dir")
        bib_path = os.path.join(output_dir, "acm", "references_master.bib")

        valid_bibkeys = extract_bibkeys_from_bib_file(bib_path)
        print(f"Loaded {len(valid_bibkeys)} valid bibkeys from {bib_path}")

        cleaned_count = 0
        for key, entry in subsection_contents.items():
            old_text = entry.get("content", "")
            new_text = remove_invalid_bibkeys_regex(old_text, valid_bibkeys)
            if old_text != new_text:
                cleaned_count += 1
            subsection_contents[key]["content"] = new_text
        print(f"Removed invalid citations from {cleaned_count} subsections.")
    except Exception as e:
        print(f"Failed to clean invalid citations: {e}")

    # === Step 1: Structural analysis (logic + style) via LLM ===
    print("[Step 1] Analyzing logical conflicts and style issues")
    analysis_tasks = {
        "logic_conflict": "postprocessing/analysis_conflicts",
        "style_issues": "postprocessing/analysis_style_check",
    }

    for key, prompt_file in analysis_tasks.items():
        try:
            prompt = load_prompt(prompt_file).format(
                content=full_md,
                research_topic=state.get("research_topic"),
                research_explanation=state.get("explanation"),
            )
            raw = await call_llm(llm, prompt)
            parsed = parse_json_list(raw)
            if isinstance(parsed, list):
                state[key] = parsed
                print(f"{key}: {len(parsed)} issues found.")
            else:
                print(f"{key} parsing failed. Raw output:\n{raw}")
        except Exception as e:
            print(f"Failed to analyze {key}: {e}")

    # === Step 1.5: Generate abstract ===
    print("[Step 1.5] Generating abstract")
    try:
        abstract_prompt = load_prompt("postprocessing/generate_abstract").format(
            content=full_md,
            research_topic=state.get("research_topic", ""),
            research_explanation=state.get("explanation", ""),
        )
        raw = await call_llm(llm, abstract_prompt)
        state["abstract"] = raw.strip()
    except Exception as e:
        print(f"Failed to generate abstract: {e}")

    new_subsection_contents = {}
    print(f"Initialized {len(new_subsection_contents)} subsections for postprocessing")

    # === Step 1.6: Generate an overview subsection and append to first section ===
    print("[Step 1.6] Generating overview subsection for introduction")
    try:
        overview_prompt = load_prompt("postprocessing/generate_overview_subsection").format(
            outline=json.dumps(state["survey_outline"], indent=2),
            research_topic=state.get("title", ""),
            research_explanation=state.get("explanation", ""),
        )
        raw = await call_llm(llm, overview_prompt)

        overview_subsection = {
            "subsection_title": "Survey Structure and Scope Overview",
            "content": raw.strip(),
        }

        # Insert at the end of the first section
        if state["survey_outline"]["sections"]:
            state["survey_outline"]["sections"][0]["subsections"].append(overview_subsection)
            key = f"{state['survey_outline']['sections'][0]['section_title']}::Survey Structure and Scope Overview"
            state["subsection_contents"][key] = {"content": raw.strip()}
            new_subsection_contents[key] = {"content": raw.strip()}
            print("Overview subsection inserted into first section.")

            # Rebuild the (number, key) map to include the new subsection
            numbered_keys.clear()
            numbered_keys.extend([
                (f"{i}.{j}", f"{section['section_title']}::{sub['subsection_title']}")
                for i, section in enumerate(state["survey_outline"]["sections"], 1)
                for j, sub in enumerate(section["subsections"], 1)
            ])
        else:
            print("Cannot insert overview: no sections found in outline.")
    except Exception as e:
        print(f"Failed to generate overview subsection: {e}")

    # === Step 2: Resolve detected logical conflicts via targeted rewrites ===
    print("[Step 2] Resolving logical conflicts")
    for entry in state.get("logic_conflict", []):
        loc1 = entry["location_1"]
        loc2 = entry["location_2"]
        desc = entry["description"]
        suggestion = entry["suggestion"]

        k1 = next((k for i, k in numbered_keys if i == loc1), None)
        k2 = next((k for i, k in numbered_keys if i == loc2), None)

        if not k1 or not k2:
            print(f"Could not resolve conflict: {loc1} or {loc2} not found.")
            continue

        text1 = new_subsection_contents.get(k1, subsection_contents.get(k1, {})).get("content", "")
        text2 = new_subsection_contents.get(k2, subsection_contents.get(k2, {})).get("content", "")

        prompt = load_prompt("postprocessing/conflict_resolution").format(
            content_1=text1,
            content_2=text2,
            location_1=loc1,
            location_2=loc2,
            conflict_description=desc,
            suggestion=suggestion,
            research_topic=state.get("research_topic", ""),
            research_explanation=state.get("explanation", ""),
        )

        try:
            rewritten = await call_llm(llm, prompt)
            parsed = parse_conflict_resolution_output(rewritten)
            if loc1 in parsed:
                new_subsection_contents[k1] = {"content": parsed[loc1]}
                print(f"Resolved conflict in {loc1}")
            if loc2 in parsed:
                new_subsection_contents[k2] = {"content": parsed[loc2]}
                print(f"Resolved conflict in {loc2}")
        except Exception as e:
            print(f"Conflict resolution failed between {loc1} and {loc2}: {e}")

    # Ensure each subsection has an entry in `new_subsection_contents`
    for _, key in numbered_keys:
        if key not in new_subsection_contents:
            original = subsection_contents.get(key, {}).get("content", "").strip()
            new_subsection_contents[key] = {"content": original}

    from collections import defaultdict
    print(f"Initialized {len(new_subsection_contents)} subsections for postprocessing")

    # === Step 3: Group style issues per subsection and fix concurrently ===
    grouped_issues = defaultdict(list)
    for entry in state.get("style_issues", []):
        loc = entry["location"]
        key = next((k for i, k in numbered_keys if i == loc), None)
        if key:
            grouped_issues[key].append(entry)

    print("[Step 3] Fixing style issues (batched by subsection, concurrent)")
    tasks = [
        fix_style_issues_for_subsection(key, issues, new_subsection_contents, subsection_contents, state, llm)
        for key, issues in grouped_issues.items()
    ]
    await asyncio.gather(*tasks)

    # Safety: ensure all subsections exist even if no issues were fixed
    for _, key in numbered_keys:
        if key not in new_subsection_contents:
            original = subsection_contents.get(key, {}).get("content", "").strip()
            new_subsection_contents[key] = {"content": original}

    print(f"Initialized {len(new_subsection_contents)} subsections for postprocessing")

    # === Step 4: Reassemble refined content for inspection ===
    print("[Step 4] Reassembling refined content")
    refined_md = []
    refined_sections_md = []

    for idx, key in numbered_keys:
        content = new_subsection_contents.get(key, subsection_contents.get(key, {})).get("content", "").strip()
        if not content:
            continue
        title = key.split("::")[-1]
        block = f"## {idx} {title}\n\n{content}"
        refined_md.append(block)
        refined_sections_md.append(block)

    print(f"Reassembled {len(refined_md)} refined subsections.")

    # === Step 5: Extract and merge glossary (LLM) ===
    print("[Step 5] Extracting and merging glossary")
    glossary = await extract_and_merge_glossary(refined_sections_md, llm)
    print(f"Glossary extraction complete with {len(glossary)} terms.")
    state["term_glossary"] = glossary

    # (Optional) Step 6 (commented out in your code) — local rewriting using glossary

    # === Step 7: Final assembly of cleaned document ===
    print("[Step 7] Final reassembly of cleaned document")
    final_md = []
    seen = set()
    for idx, key in numbered_keys:
        if key in seen:
            continue
        block = new_subsection_contents.get(key, subsection_contents.get(key, {}))
        content = block.get("content", "").strip()
        if content:
            title = key.split("::")[-1]
            final_md.append(f"## {idx} {title}")
            final_md.append(content)
            seen.add(key)

    state["new_subsection_contents"] = new_subsection_contents
    print("Global consistency pass complete.")

    # Hand off to the next node
    return Send(node="GenerateTable", arg=state)


import asyncio


async def fix_style_issues_for_subsection(key, issues, new_subsection_contents, subsection_contents, state, llm):
    """
    Apply LLM-based style fixes for a single subsection.

    Args:
        key: "<Section>::<Subsection>" identifier.
        issues: List of style issue dicts (issue + suggestion).
        new_subsection_contents: Dict to write updated content into.
        subsection_contents: Original content store (for fallback).
        state: Pipeline state (for prompt context).
        llm: LLM service/handle.

    Side effects:
        Writes the rewritten content into `new_subsection_contents[key]['content']`.
    """
    content = new_subsection_contents.get(key, subsection_contents.get(key, {})).get("content", "")
    combined_issues = "\n".join(
        f"- Issue: {entry.get('issue', '')}\n  Suggestion: {entry.get('suggestion', '')}"
        for entry in issues
    )

    prompt = load_prompt("postprocessing/style_issue_fix").format(
        content=content,
        location=key,
        issues=combined_issues,
        research_topic=state.get("research_topic", ""),
        research_explanation=state.get("explanation", ""),
    )

    try:
        rewritten = await call_llm(llm, prompt)
        print(f"\n[LLM Output: style fix {key}]\n{rewritten.strip()}\n")
        new_subsection_contents[key] = {"content": rewritten.strip()}
        print(f"Style issues fixed for {key}")
    except Exception as e:
        print(f"Style fix failed for {key}: {e}")


import re


def capitalize_each_word(text):
    """
    Capitalize words in a string, treating hyphens/spaces as separators.
    Example: "large-scale model" -> "Large Scale Model"
    """
    return " ".join(w.capitalize() for w in re.split(r'[\s\-]+', text))


def section_id_lt(a: str, b: str) -> bool:
    """
    Compare dotted numeric section IDs like '2.10' < '3.1'.
    """
    return list(map(int, a.split("."))) < list(map(int, b.split(".")))


def match_case(text: str, target: str) -> str:
    """
    Apply the case style of `text` to `target`:
      - UPPER -> upper
      - Title Case -> title
      - otherwise -> lower
    """
    if text.isupper():
        return target.upper()
    elif text.istitle():
        return " ".join(w.capitalize() for w in target.split())
    else:
        return target.lower()


def rewrite_with_glossary(content: str, location: str, glossary: list) -> str:
    """
    Rewrite text to ensure consistent introduction and usage of abbreviations.

    Rules:
      - On the first occurrence section (== first_section_id):
          Prefer "Full Term(s) (ABBR)" for the first match in that section.
          Also convert patterns like "ABBR (Full)" to "Full (ABBR)" once.
      - On subsequent sections (later than first_section_id):
          Replace "Full Term(s)" with "ABBR(s)".
      - Matching respects case and plural 's'.

    Args:
        content: Raw subsection content.
        location: Current numeric section id (e.g., '3.2').
        glossary: List of dicts with keys: full_term, abbreviation, first_section_id, first_section_title.

    Returns:
        The rewritten content string.
    """
    replaced = content
    for entry in sorted(glossary, key=lambda x: -len(x["full_term"])):
        full = entry["full_term"]
        abbr = entry["abbreviation"]
        first_id = entry["first_section_id"]
        if section_id_lt(location, first_id):
            continue

        first_done = False
        tokens = re.split(r'[\s\-]+', full)
        core = r'[\s\-]+'.join(map(re.escape, tokens))

        # --- Handle "ABBR (Full)" patterns on first section only ---
        if location == first_id:
            # Case 1: **Abbr** (Full)
            reversed_pattern = rf'(\*\*?)?{re.escape(abbr)}(\*\*?)?\s*\(\s*{core}(s?)\s*\)'
            reversed_regex = re.compile(reversed_pattern, re.IGNORECASE)

            def replace_abbr_paren_full(m):
                nonlocal first_done
                if first_done:
                    return m.group(0)
                first_done = True
                plural_s = m.group(3) or ""
                return f"{full}{plural_s} ({abbr})"

            replaced = reversed_regex.sub(replace_abbr_paren_full, replaced)

            # Case 2: **Abbr (Full)** (both in bold)
            fully_bolded_pattern = rf'\*\*{re.escape(abbr)}\s*\(\s*{core}(s?)\s*\)\*\*'
            fully_bolded_regex = re.compile(fully_bolded_pattern, re.IGNORECASE)

            def replace_fully_bolded(m):
                nonlocal first_done
                if first_done:
                    return m.group(0)
                first_done = True
                plural_s = m.group(1) or ""
                return f"{full}{plural_s} ({abbr})"

            replaced = fully_bolded_regex.sub(replace_fully_bolded, replaced)

        # --- Replace Full Term with ABBR (or Full (ABBR) once on first section) ---
        pattern = rf'(?<!\w)({core})(s?)(?:\s*\(\s*{re.escape(abbr)}s?\s*\))?(?!\w)'
        regex = re.compile(pattern, re.IGNORECASE)

        def replace_full_term(m):
            nonlocal first_done
            plural_s = m.group(2) or ""
            if location == first_id and not first_done:
                first_done = True
                norm_full = re.sub(r'\b\w+', lambda m: m.group().capitalize(), full)
                return f"{norm_full}{plural_s} ({abbr})"
            else:
                return abbr + ("s" if plural_s else "")

        replaced = regex.sub(replace_full_term, replaced)

    return replaced


async def glossary_rewrite_single_local(key, content, glossary, location, semaphore):
    """
    Async wrapper to run the local glossary rewrite in a thread,
    limited by a semaphore for concurrency control.
    """
    async with semaphore:
        try:
            rewritten = await asyncio.to_thread(rewrite_with_glossary, content, location, glossary)
            return key, rewritten
        except Exception as e:
            print(f"Local glossary rewrite failed for {key}: {e}")
            return key, content


def parse_conflict_resolution_output(raw: str) -> Dict[str, str]:
    """
    Parse LLM output formatted as multiple rewritten blocks, e.g.:

        ## Rewritten 2.1
        ... (new content for 2.1)
        ## Rewritten 3.2
        ... (new content for 3.2)

    Returns:
        Dict mapping section ids to rewritten content:
        {"2.1": "...", "3.2": "..."}
    """
    matches = re.split(r"^##\s+Rewritten\s+([0-9.]+)\s*$", raw.strip(), flags=re.MULTILINE)
    if len(matches) < 3:
        return {}
    result = {}
    for i in range(1, len(matches), 2):
        loc = matches[i].strip()
        content = matches[i + 1].strip()
        result[loc] = content
    return result


async def extract_and_merge_glossary(sections_md: List[str], llm) -> List[Dict]:
    """
    Extract glossary candidates from each section (via LLM), then merge them.

    Each term entry shape:
      - abbreviation: str (e.g., "LLM")
      - full_term: str (e.g., "Large Language Model")
      - first_section_id: str (e.g., "3.1")
      - first_section_title: str

    Merge strategy:
      - Key by lowercase abbreviation.
      - Keep the earliest (smallest) first_section_id across duplicates.
      - Preserve the earliest section title.

    Returns:
        Sorted list of merged glossary entries by first_section_id.
    """
    def section_id_to_tuple(sid: str) -> tuple:
        try:
            return tuple(map(int, sid.strip().split(".")))
        except Exception:
            return (999, 999)

    async def extract_terms_for_section(i, section_block):
        """
        Ask the LLM to extract glossary terms for a single section.
        """
        print(f"\n[Glossary Extraction] Section {i}")
        prompt = load_prompt("postprocessing/extract_terms_per_section").format(
            content=section_block.strip()
        )
        try:
            raw = await call_llm(llm, prompt)
            print(f"\n[LLM Output: extract_terms_per_section, section {i}]\n{raw.strip()}\n")
            parsed = parse_json_list(raw)
            if isinstance(parsed, list):
                print(f"Extracted {len(parsed)} terms from section {i}")
                return parsed
            else:
                print(f"Section {i}: Unexpected non-list result\nParsed:\n{parsed}")
                return []
        except Exception as e:
            print(f"Section {i}: Failed to extract terms: {e}")
            return []

    # Extract terms concurrently per section
    tasks = [extract_terms_for_section(i, block) for i, block in enumerate(sections_md)]
    section_results = await asyncio.gather(*tasks)

    all_terms = [term for section_terms in section_results for term in section_terms]

    # Merge by abbreviation only
    print("\n[Glossary Merge] Merging extracted terms (based on abbreviation only)...")
    merged = {}
    merge_groups = {}

    for entry in all_terms:
        abbr = entry.get("abbreviation", "").strip()
        full_term = entry.get("full_term", "").strip()
        section_id = entry.get("first_section_id", "999.999")
        section_title = entry.get("first_section_title", "")

        key = abbr.lower()
        cur_tuple = section_id_to_tuple(section_id)

        if key not in merged:
            merged[key] = {
                "abbreviation": abbr,
                "full_term": full_term,
                "first_section_id": section_id,
                "first_section_title": section_title,
            }
            merge_groups[key] = [section_id]
        else:
            prev = merged[key]
            prev_tuple = section_id_to_tuple(prev["first_section_id"])
            if cur_tuple < prev_tuple:
                merged[key] = {
                    "abbreviation": abbr,
                    "full_term": full_term,
                    "first_section_id": section_id,
                    "first_section_title": section_title,
                }
            merge_groups[key].append(section_id)

    # Print merge summary
    for key, ids in merge_groups.items():
        if len(ids) > 1:
            print(
                f"Merged {len(ids)} entries with abbreviation '{key}' → kept section {merged[key]['first_section_id']}"
            )

    # Sort by first appearance
    sorted_terms = sorted(merged.values(), key=lambda x: section_id_to_tuple(x["first_section_id"]))
    print(f"Final glossary: {sorted_terms}\n")

    return sorted_terms
