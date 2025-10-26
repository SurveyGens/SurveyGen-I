import json
import re


def parse_json(raw_response):
    try:
        match = re.search(r'\{.*\}', raw_response, re.DOTALL)
        if match:
            json_str = match.group(0)
            return json.loads(json_str)
        else:
            raise ValueError("No valid JSON object found.")
    except (json.JSONDecodeError, ValueError) as e:
        return {"error": f"Invalid JSON format: {e}"}



def parse_json_list(raw_response):
    try:
        match = re.search(r'\[\s*{.*?}\s*\]', raw_response, re.DOTALL)
        if match:
            json_str = match.group(0)
            parsed = json.loads(json_str)
            if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                return parsed
        raise ValueError("No valid JSON list of dicts found.")
    except (json.JSONDecodeError, ValueError) as e:
        return []

import json
import re

def parse_json_str_list(raw_response):
    """
    Extracts and parses a JSON list of strings from an LLM response.
    Example: ["wu2023", "xu2023"]
    """
    try:
        # Match the first well-formed list of strings
        match = re.search(r'\[\s*"(.*?)"\s*(?:,\s*".*?")*\s*\]', raw_response, re.DOTALL)
        if match:
            json_str = match.group(0)
            parsed = json.loads(json_str)
            if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed):
                return parsed
        raise ValueError("No valid JSON list of strings found.")
    except (json.JSONDecodeError, ValueError) as e:
        print(f"❌ Failed to parse bibkey list: {e}")
        return []
