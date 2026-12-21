"""llm_checks.py - code-side checks on TRIAD-GPT override explanations (added after the v4 test, 21 Dec 2026).

The number check in triad.llm.narrate confirms that every number in an explanation appears in the record. It does not
check the words around the numbers. In the frozen v4 test, 25 of 50 override explanations stated the wrong comparison
("sigma 1.09 with 1.2 ... sigma is above limits"). The gate's decision is computed in code, so no order was affected,
but the stated reason was wrong.

comparison_errors(text, rec) reads every relation the text states for the VAE error and for sigma (above / within) and
compares it with the record. override_checked(...) wraps triad.llm.override: if the explanation misstates a comparison
it retries once with feedback, and if it is still wrong it uses an explanation written by code from the record.
triad/llm.py itself is not changed.
"""
import re

from triad.llm import narrate, override

ABOVE = r"above|exceed\w*|over|higher than|greater than|outside"
WITHIN = r"within|below|under|lower than|less than|inside"
GAUGES = {"error": r"(?:reconstruction |world[- ]model |vae )?error\b|\be\b",
          "sigma": r"(?:uncertainty )?sigma\b|σ"}


def stated_relations(text):
    """{gauge: [ 'above' | 'within', ... ]} for every clause that names the gauge and a relation word."""
    out = {g: [] for g in GAUGES}
    for clause in re.split(r"[.;:,](?!\d)\s*|\band\b", text.lower()):
        rel = re.search(rf"\b({ABOVE})\b|\b({WITHIN})\b", clause)
        if not rel:
            continue
        word = "above" if rel.group(1) else "within"
        for g, pat in GAUGES.items():
            if re.search(pat, clause):
                out[g].append(word)
    return out


def true_relations(rec):
    return {"error": "above" if rec["e"] > rec["tau_e"] else "within",
            "sigma": "above" if rec["sigma"] > rec["tau_sigma"] else "within"}


def comparison_errors(text, rec):
    """Gauges whose stated relation contradicts the record (an empty list means every stated comparison is right)."""
    truth, said = true_relations(rec), stated_relations(text)
    return [g for g in GAUGES if any(w != truth[g] for w in said[g])]


def code_explanation(rec):
    t = true_relations(rec)
    s = [f"This decision concerns {rec.get('node', 'the node')}: policy order {rec['policy_order']} units, "
         + (f"human proposal {rec['human_order']} units." if rec.get("human_order") is not None else "no human proposal."),
         f"The VAE error {rec['e']} is {t['error']} its limit {rec['tau_e']}, and sigma {rec['sigma']} is "
         f"{t['sigma']} its limit {rec['tau_sigma']}, so the world model is "
         + ("uncertain." if rec["uncertain"] else "confident."),
         f"Decision: {rec['decision']}; final order {rec['final_order']} units."]
    return " ".join(s)


def check_explanation(llm, rec, retries=1):
    """Return (text, source) where source is 'model', 'model retry' or 'code fallback'."""
    text = rec["explanation"]
    for attempt in range(retries + 1):
        bad = comparison_errors(text, rec)
        if not bad:
            return text, "model" if attempt == 0 else "model retry"
        if attempt < retries:
            fb = {"title": "override decision", **{k: v for k, v in rec.items() if k != "explanation"},
                  "note": f"Your previous explanation misstated whether {', '.join(bad)} is above or within its limit."}
            text = narrate(llm, fb)["text"]
    return code_explanation(rec), "code fallback"


def override_checked(llm, ctx, tau_e, tau_sigma, band=(0.5, 1.5)):
    rec = override(llm, ctx, tau_e, tau_sigma, band)
    rec["explanation"], rec["explanation_source"] = check_explanation(llm, rec)
    return rec
