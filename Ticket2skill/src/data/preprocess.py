"""
Step 1 support: Text preprocessing before tokenization.
Cleans raw ticket text so the encoder sees consistent input.
"""
import re
import html
from typing import List


def clean_ticket_text(text: str) -> str:
    """Clean a single raw ticket string."""
    if not isinstance(text, str):
        return ""
    # decode HTML entities
    text = html.unescape(text)
    # strip email headers / signatures (common in ITSM exports)
    text = re.sub(r"(?i)^(from|to|cc|subject|date|sent):.*$", "", text, flags=re.MULTILINE)
    text = re.sub(r"--+\s*\n.*", "", text, flags=re.DOTALL)  # signature after --
    # remove URLs
    text = re.sub(r"https?://\S+", "[URL]", text)
    # remove file paths
    text = re.sub(r"[A-Za-z]:\\[\w\\./\- ]+", "[PATH]", text)
    text = re.sub(r"/[\w/.\-]+", "[PATH]", text)
    # remove IP addresses
    text = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "[IP]", text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def batch_clean(texts: List[str]) -> List[str]:
    """Clean a batch of ticket texts."""
    return [clean_ticket_text(t) for t in texts]
