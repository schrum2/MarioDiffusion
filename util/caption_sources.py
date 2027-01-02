import glob
import os


RULE_BASED_CAPTION_KEY = "rule_based_caption"
LEGACY_CAPTION_KEY = "caption"


def rule_based_caption(sample):
    """Return the rule-based caption.

    New datasets use ``rule_based_caption``. ``caption`` remains supported for
    legacy Game_Mario datasets.
    """
    key = rule_based_caption_key(sample)
    return sample[key] if key is not None else ""


def rule_based_caption_key(sample):
    """Return the populated new or legacy rule-based caption field, if any."""
    for key in (RULE_BASED_CAPTION_KEY, LEGACY_CAPTION_KEY):
        value = sample.get(key)
        if isinstance(value, str) and value:
            return key
    return None


def has_rule_based_prompt(sample):
    """Whether a generated entry's prompt can be compared by the rule-based matcher."""
    key = sample.get("caption_key") or sample.get("caption_source_key")
    return key is None or key in (LEGACY_CAPTION_KEY, RULE_BASED_CAPTION_KEY)


def has_llm_caption_sources(entries):
    """Whether dataset entries contain LLM caption sources or identify one as their prompt."""
    for entry in entries if isinstance(entries, list) else [entries]:
        if not isinstance(entry, dict):
            continue
        source_key = entry.get("caption_key") or entry.get("caption_source_key")
        if source_key and source_key not in (RULE_BASED_CAPTION_KEY, LEGACY_CAPTION_KEY):
            return True
        if any(isinstance(key, str) and key.endswith("_captions") and key != "shuffled_captions"
               and isinstance(value, list) for key, value in entry.items()):
            return True
    return False


def caption_source_filename(key):
    """Return a filesystem-safe suffix for an output associated with one caption key."""
    suffix = "".join(char if char.isalnum() or char in "._-" else "_"
                     for char in key).strip("._-")
    if not suffix:
        raise ValueError(f"Caption source key {key!r} cannot form an output filename")
    return suffix


def caption_source_output_files(directory):
    """Find per-source generated-level files, excluding the variation/legacy full exports."""
    outputs = {}
    for path in glob.glob(os.path.join(directory, "all_levels_*.json")):
        filename = os.path.basename(path)
        suffix = filename[len("all_levels_"):-len(".json")]
        if suffix in ("full", "scene_variation"):
            continue
        outputs[suffix] = path
    return outputs
