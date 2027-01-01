import math


def resolve_best_model_criterion(criterion, text_conditional, caption_source_keys, val_json,
                                 deterministic_caption_key=None):
    """AI-generated: Resolve the explicit criterion or the caption-mode default."""
    if criterion is not None:
        return criterion
    has_llm_sources = any(key != deterministic_caption_key for key in caption_source_keys or [])
    has_deterministic_source = bool(deterministic_caption_key) or not has_llm_sources
    if text_conditional and val_json and has_deterministic_source and not has_llm_sources:
        return "caption_score"
    return "val_loss"


def validate_best_model_criterion(criterion, text_conditional, plot_caption_score, val_json):
    """AI-generated: Reject invalid or unavailable checkpoint selection criteria."""
    if criterion not in ("val_loss", "caption_score"):
        raise ValueError(f"Unknown best model criterion: {criterion}")
    if criterion == "caption_score" and not (text_conditional and plot_caption_score and val_json):
        raise ValueError("--best_model_criterion caption_score requires --text_conditional, "
                         "--plot_validation_caption_score, and --val_json")


def metric_improved(criterion, val_loss, caption_score, best_val_loss, best_caption_score):
    """AI-generated: Compare a finite selected metric against its previous best."""
    value = val_loss if criterion == "val_loss" else caption_score
    if value is None or not math.isfinite(value):
        return False
    return value < best_val_loss if criterion == "val_loss" else value > best_caption_score


def configure_validation_metrics(criterion, text_conditional, caption_source_keys, val_json,
                                 plot_caption_score, use_clip_score,
                                 deterministic_caption_key=None):
    """AI-generated: Resolve and validate the metrics required for a training run."""
    has_llm_sources = any(key != deterministic_caption_key for key in caption_source_keys or [])
    has_deterministic_source = bool(deterministic_caption_key) or not has_llm_sources
    criterion = resolve_best_model_criterion(
        criterion, text_conditional, caption_source_keys, val_json, deterministic_caption_key)
    if criterion == "caption_score" and has_llm_sources:
        raise ValueError("--best_model_criterion caption_score cannot be used with LLM caption_source_keys")
    if plot_caption_score and not has_deterministic_source:
        raise ValueError("--plot_validation_caption_score requires deterministic captions")
    if plot_caption_score and not (text_conditional and val_json):
        raise ValueError("--plot_validation_caption_score requires --text_conditional and --val_json")
    plot_caption_score = bool(
        text_conditional and val_json and has_deterministic_source
    )
    validate_best_model_criterion(criterion, text_conditional, plot_caption_score, val_json)
    if val_json and text_conditional and not use_clip_score:
        raise ValueError("--no_clip_score is incompatible with conditional training; CLIP scores are required")
    return criterion, plot_caption_score, bool(val_json and text_conditional)
