import os
import re
import fitz  # PyMuPDF
from typing import List, Optional
from langgraph.types import Command, Send




def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    """Extracts plain text content from a PDF file."""
    if not os.path.exists(pdf_path):
        # print(f"Error: PDF file not found at {pdf_path}")
        return None
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            # Extract text, preserve basic structure
            full_text += page.get_text("text") + "\n"
        doc.close()
        # Clean up multiple spaces, but keep distinct newlines initially
        full_text = re.sub(r' +', ' ', full_text).strip()

        # Fix hyphen + newline issues like: "descrip-\ntion" -> "description"
        full_text = re.sub(r'-\s*\n\s*', '', full_text)

        # Optional: Join line breaks that are not paragraph breaks
        # full_text = re.sub(r'\s*\n\s*', ' ', full_text)  # <- Uncomment if needed

        return full_text
    except Exception as e:
        # print(f"Error reading PDF {pdf_path}: {e}")
        return None


def extract_text_from_pdf_without_references(pdf_path: str) -> Optional[str]:
    """Extract plain text content from a PDF, excluding the reference section."""
    if not os.path.exists(pdf_path):
        # print(f"Error: PDF file not found at {pdf_path}")
        return None
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text("text") + "\n"
        doc.close()

        # Basic cleaning
        full_text = re.sub(r'-\s*\n\s*', '', full_text)  # merge hyphen line breaks
        full_text = re.sub(r'\s+\n', '\n', full_text)    # strip trailing spaces before line breaks
        full_text = re.sub(r'[ \t]+', ' ', full_text)    # collapse multiple spaces

        # Truncate at reference section
        ref_patterns = [
            r'\n\s*(References|REFERENCES)\s*\n',
            r'\n\s*(Bibliography|BIBLIOGRAPHY)\s*\n',
            r'\n\s*(Literature\s+Cited)\s*\n'
        ]
        for pattern in ref_patterns:
            match = re.search(pattern, full_text, flags=re.IGNORECASE)
            if match:
                full_text = full_text[:match.start()].strip()
                break

        return full_text

    except Exception as e:
        # print(f"Error reading PDF {pdf_path}: {e}")
        return None