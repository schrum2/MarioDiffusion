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
