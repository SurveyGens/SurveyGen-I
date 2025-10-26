
import re


def is_probably_authors(text: str) -> bool:
    return (
            text.count(",") >= 2 and " and " in text.lower()
            or re.search(r"\b(et al\.?|and)\b", text.lower())
    )


def is_probably_venue_or_misc(s: str) -> bool:
    s = s.lower()
    venue_keywords = [
        "arxiv", "preprint", "neurips", "nips", "cvpr", "iccv", "eccv", "icml",
        "aaai", "ieee", "acm", "springer", "elsevier", "journal", "conference",
        "transactions", "volume", "vol.", "pp.", "pages", "doi"
    ]
    if any(v in s for v in venue_keywords):
        return True
    if re.fullmatch(r"[\d\s\-–,]+", s):  # pure digits, pages, or years
        return True
    if re.match(r"^\(?\d{4}\)?$", s.strip()):  # just a year
        return True
    return False



def is_probably_title(text: str) -> bool:
    text = text.strip()
    if re.match(r"^\d{1,4}(,\s*\d{1,4})*$", text):
        return False
    if re.search(r"\b\d{4}\b", text):
        return False
    words = text.split()
    if len(words) >= 5:
        return True
    if len(words) >= 3 and ":" in text:
        return True
    if 50 <= len(text) <= 200:
        return True
    return False


def normalize_ligatures(text: str) -> str:
    return (
        text.replace("ﬁ", "fi")
        .replace("ﬂ", "fl")
        .replace("ﬃ", "ffi")
        .replace("ﬄ", "ffl")
        .replace("ﬀ", "ff")
        .replace("ﬅ", "ft")
        .replace("ﬆ", "st")
    )

def heuristic_title_guess(reference_text: str) -> str:
    reference_text = normalize_ligatures(reference_text)
    parts = re.split(r"\.\s+", reference_text)

    candidates = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if is_probably_authors(part) or is_probably_venue_or_misc(part):
            continue
        if is_probably_title(part):
            candidates.append(part)

    if candidates:
        return max(candidates, key=lambda x: len(x.split()))

    # fallback: most title-like based on length and word count
    fallback = [
        p.strip() for p in parts
        if not is_probably_authors(p)
           and not is_probably_venue_or_misc(p)
           and not re.match(r"^\d{4}$", p.strip())
           and not p.strip().isdigit()
           and len(p.strip()) > 10
    ]

    return max(fallback, key=lambda x: (len(x.split()), len(x))) if fallback else reference_text


# ---------- LLM prompt ---------- #


from surveygen_i.tools.llm_tools import call_llm
from surveygen_i.tools.prompts import load_prompt

async def extract_title_guess(ref: str, llm_service) -> str:
    try:
        prompt = load_prompt("writing/citation_trace/extract_title").format(
            ref=ref
        )
        #print("ref input", ref)

        resp_text = await call_llm(llm_service, prompt)
        #print(f"[LLM raw output] {resp_text!r}")

        title = resp_text.strip().strip('"').strip("'")

        if not title or title.upper() == "UNKNOWN":
            raise ValueError("LLM returned UNKNOWN/empty")

        return title

    except Exception as e:
        # print(f"fallback to heuristic_title_guess due to: {e}")
        return heuristic_title_guess(ref)


