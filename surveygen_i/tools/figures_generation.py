import random


light_colors = [
    "blue!10", "cyan!10", "green!10", "yellow!10", "orange!10",
    "purple!10", "pink!10", "teal!10", "lime!10", "red!10"
]
def json_to_forest(data, indent=0, depth_to_color=None):
    """
    Convert JSON to LaTeX Forest tree, using one consistent random color per depth level.
    Supports multiple root-level nodes.
    """
    if depth_to_color is None:
        depth_to_color = {}

    latex = ""
    indent_space = "  " * indent

    if indent not in depth_to_color:
        depth_to_color[indent] = random.choice(light_colors)

    fill_color = depth_to_color[indent]

    if isinstance(data, dict):
        for key, value in reversed(list(data.items())):  # reverse to match Forest's order
            latex += f"{indent_space}[{key}, fill={fill_color}\n"
            latex += json_to_forest(value, indent + 1, depth_to_color)
            latex += f"{indent_space}]\n"
    elif isinstance(data, list):
        for item in data:
            latex += f"{indent_space}[{item}, fill={fill_color}]\n"
    else:
        latex += f"{indent_space}[{data}, fill={fill_color}]\n"

    return latex

def generate_forest_latex(json_data, wrap_in_latex=True, caption: str = None, label: str = None):
    """
    Converts a nested JSON structure into a LaTeX forest diagram.
    Supports multiple root-level keys by wrapping them in a phantom root node.
    """
    depth_to_color = {}
    forest_body = json_to_forest(json_data, indent=1, depth_to_color=depth_to_color).strip()

    # Wrap all root-level nodes under a phantom root to allow multiple root trees
    wrapped_forest_body = f"[, phantom\n{forest_body}\n]"

    if not wrap_in_latex:
        return wrapped_forest_body

    caption_text = caption or "Auto-generated forest diagram with multi-root support and per-level color."
    label_text = f"\\label{{{label}}}" if label else ""

    return f"""
\\begin{{figure}}[ht]
\\centering
\\begin{{adjustbox}}{{max width=\\textwidth, center}}
\\begin{{forest}}
forked edges,
for tree={{
    draw,
    rounded corners,
    minimum height=0.8cm,
    text width=7cm,
    align=center,
    edge={{thick, -Stealth}},
    l sep=10pt,
    s sep=10pt,
    grow=east,
    anchor=west,
    child anchor=west,
    parent anchor=east
}}
{wrapped_forest_body}
\\end{{forest}}
\\end{{adjustbox}}
\\caption{{{caption_text}}}
{label_text}
\\end{{figure}}
""".strip()
