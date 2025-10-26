import os
from pathlib import Path

def load_prompt(name: str) -> str:
    """
    Load a prompt from the prompts/ directory.
    The 'name' can be a path like 'outline/rough_outline' (without .txt).
    """
    base_dir = "prompts"
    prompt_path = os.path.join("surveygen_i",base_dir, *name.split("/")) + ".txt"

    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    with open(prompt_path, "r", encoding="utf-8") as f:
        return f.read()

def generate_combined_criteria_prompt(criteria_dir: str, output_file: str = "combined.txt", output_path: str = None):
    """
    Combine multiple single-criterion prompt files into one combined prompt.

    Args:
        criteria_dir (str): Path to directory containing individual .txt files for each criterion.
        output_file (str): Output file name for the combined prompt (default: combined.txt).
        output_path (str): Optional path to save the combined prompt. If not provided, saves in criteria_dir.
    """
    criteria_dir = Path(criteria_dir)
    prompt_files = sorted(criteria_dir.glob("*.txt"))

    if not prompt_files:
        raise FileNotFoundError(f"No .txt prompt files found in {criteria_dir}")

    combined_lines = []
    combined_lines.append("You are an expert academic evaluator.")
    combined_lines.append("Please read the following survey report and score it across the following criteria:")
    combined_lines.append("")

    score_keys = []

    for prompt_file in prompt_files:
        criterion_name = prompt_file.stem  # e.g., "coverage"
        score_keys.append(criterion_name)
        description = prompt_file.read_text(encoding="utf-8").strip()

        combined_lines.append(f"---\nCriterion: **{criterion_name}**\n{description}\n")

    combined_lines.append("\n---")
    combined_lines.append("Report Topic: {topic}")
    combined_lines.append("Report Content:\n{content}")
    combined_lines.append("\n---")
    combined_lines.append("Please evaluate the report and return your scores in **exactly** the following JSON format:")
    combined_lines.append("{")
    for i, key in enumerate(score_keys):
        comma = "," if i < len(score_keys) - 1 else ""
        combined_lines.append(f'  "{key}": 1{comma}  # Replace with an integer from 1 to 100')
    combined_lines.append("}")
    combined_lines.append("\nDo not return any explanations or extra content.")

    if output_path is None:
        output_path = criteria_dir / output_file
    else:
        output_path = Path(output_path)
        if output_path.is_dir():
            output_path = output_path / output_file
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(combined_lines))

    print(f"Combined prompt written to: {output_path}")