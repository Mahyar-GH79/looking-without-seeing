"""Text-derived features of one core record (sighted / generation-blind / prompt-blind chains).

The text-corpus analyses of the paper (visual references after the point where the blinded chain
of thought diverges, statements of missing image access, and the divergence position) need only a
handful of per-record quantities. They are computed here, in one place, so that

  * the analyses run unchanged on full result files (the features are computed from the texts), and
  * the compact result files shipped with this repository, which drop the generated texts, carry the
    same features precomputed (key "text_features"; see analysis/compact_results.py).

Every definition below is the one used for the paper (main Fig. 4 analysis, appendix divergence
figure, and the corresponding numbers in the text).
"""
import re

from blindness import acknowledges_blindness

# words that refer to the image; matched in the part of the chain after the divergence point
VIS = re.compile(r"\b(image|picture|photo|diagram|figure|graph|chart|shown|depict|illustrat|visual)\w*\b", re.I)


def suffixes(a, b):
    """Index of the first word where two texts differ, and the two remaining suffixes."""
    aw, bw = a.split(), b.split()
    i = 0
    for xx, yy in zip(aw, bw):
        if xx != yy:
            break
        i += 1
    return i, " ".join(aw[i:]), " ".join(bw[i:])


def compute(bt, gtx, ptx):
    """Features from the sighted (bt), generation-blind (gtx) and prompt-blind (ptx) texts."""
    f = dict(has_b=bool(bt), has_g=bool(gtx), has_p=bool(ptx), same_bg=(bt == gtx),
             div=None, suf8=False, vis_b=False, vis_g=False,
             ack_g=acknowledges_blindness(gtx) if gtx else None,
             ack_p=acknowledges_blindness(ptx) if ptx else None)
    if bt and gtx:
        d, sb, sg = suffixes(bt, gtx)
        f["div"] = d                                       # word index of the first difference
        f["suf8"] = len(sb.split()) >= 8 and len(sg.split()) >= 8
        f["vis_b"] = bool(VIS.search(sb))                  # visual words after divergence, sighted
        f["vis_g"] = bool(VIS.search(sg))                  # ... and generation-blind
    return f


def of_record(r):
    """Features of a core record: precomputed in compact files, computed from the texts otherwise."""
    if "text_features" in r:
        return r["text_features"]
    return compute(r["base"].get("text", ""), r["gen_ko"].get("text", ""), r["prompt_ko"].get("text", ""))
