RULE_BASED_CAPTION_KEY = "rule_based_caption"


def rule_based_caption(sample):
    """Return the single rule-based caption, including supported legacy formats."""
    for key in (RULE_BASED_CAPTION_KEY, "caption", "deterministic_captions"):
        value = sample.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, list):
            for caption in value:
                if isinstance(caption, str) and caption:
                    return caption
    return ""
