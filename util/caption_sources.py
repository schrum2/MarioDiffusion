RULE_BASED_CAPTION_KEY = "rule_based_caption"


def rule_based_caption(sample):
    """Return the rule-based caption.

    New datasets use ``rule_based_caption``. ``caption`` remains supported for
    legacy Game_Mario datasets.
    """
    for key in (RULE_BASED_CAPTION_KEY, "caption"):
        value = sample.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def has_rule_based_prompt(sample):
    """Whether a generated entry's prompt can be compared by the rule-based matcher."""
    key = sample.get("caption_key", sample.get("caption_source_key"))
    return (key is None or key in ("caption", RULE_BASED_CAPTION_KEY)
            or (isinstance(key, str) and key.startswith("caption") and key[7:].isdigit()))
