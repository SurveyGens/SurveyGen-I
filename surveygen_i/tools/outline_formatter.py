
def render_outline_markdown(outline_json: dict) -> str:
    title = outline_json.get("title", "Untitled Survey")
    sections = outline_json.get("sections", [])

    res = f"# {title}\n\n"
    for i, section in enumerate(sections, 1):
        res += f"## {i}. {section.get('section_title', '')}\n"
        res += f"**Description**: {section.get('section_description', '')}\n\n"
        for j, subsection in enumerate(section.get("subsections", []), 1):
            res += f"### {i}.{j} {subsection.get('subsection_title', '')}\n"
            res += f"{subsection.get('subsection_description', '')}\n\n"
    return res
