import math


def resolve_best_model_criterion(criterion, text_conditional, caption_source_keys, val_json):
    """AI-generated: Resolve the explicit criterion or the caption-mode default."""
    if criterion is not None:
        return criterion
    if text_conditional and val_json and not caption_source_keys:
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
                                 plot_caption_score, use_clip_score):
    """AI-generated: Resolve and validate the metrics required for a training run."""
    if not val_json:
        raise ValueError("--val_json is required to track validation loss")
    criterion = resolve_best_model_criterion(criterion, text_conditional, caption_source_keys, val_json)
    if caption_source_keys and (plot_caption_score or criterion == "caption_score"):
        raise ValueError("--caption_source_keys cannot be combined with --plot_validation_caption_score "
                         "or --best_model_criterion caption_score")
    if plot_caption_score and criterion != "caption_score":
        raise ValueError("--plot_validation_caption_score requires --best_model_criterion caption_score")
    plot_caption_score = criterion == "caption_score"
    validate_best_model_criterion(criterion, text_conditional, plot_caption_score, val_json)
    if text_conditional and not use_clip_score:
        raise ValueError("--no_clip_score is incompatible with conditional training; CLIP scores are required")
    return criterion, plot_caption_score, text_conditional
