"""Detector for a model stating that it cannot see the image.

The regular expression requires an explicit statement about missing ACCESS ("I cannot see the
image", "no image was provided"), not a claim about image content ("there is no text in the
image"). A broader keyword lexicon was checked against it on the captioning corpus and the
question-answering corpus; every case where only the lexicon fired was a false positive.
Used for the confabulation analysis (appendix figure on confabulated seeing) and for the
captioning metrics.
"""
import re

BLIND_RE = re.compile(
    r"(can(?:no|')?t|cannot|unable to|not able to|don'?t have (?:access|the ability))\s+"
    r"(?:to\s+)?(?:see|view|access|analyze|process|observe|display|read)\s+(?:the\s+|any\s+|an\s+)?"
    r"(image|picture|photo|figure|visual)"
    r"|no\s+(image|picture|photo|visual)\s+(?:was\s+|is\s+|has been\s+)?"
    r"(provided|attached|given|available|present|shown|uploaded|included)"
    r"|(image|picture|photo)\s+(?:is|was|has)\s+(?:not\s+)?(provided|attached|available|missing|absent)"
    r"|there\s+is\s+no\s+(image|picture|photo)\s+(?:provided|attached|here|available|to)"
    r"|without\s+(?:an?\s+|the\s+)?(image|picture|photo|visual)", re.I)


def acknowledges_blindness(text):
    return bool(text) and bool(BLIND_RE.search(text))
