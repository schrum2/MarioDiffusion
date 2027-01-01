import math


def resolve_best_model_criterion(criterion, text_conditional, caption_source_keys, val_json):
    if criterion is not None:
        return criterion
    if text_conditional and val_json and not caption_source_keys:
        return "caption_score"
    return "val_loss"


def validate_best_model_criterion(criterion, text_conditional, plot_caption_score, val_json):
    if criterion not in ("val_loss", "caption_score"):
        raise ValueError(f"Unknown best model criterion: {criterion}")
    if criterion == "caption_score" and not (text_conditional and plot_caption_score and val_json):
        raise ValueError("--best_model_criterion caption_score requires --text_conditional, "
                         "--plot_validation_caption_score, and --val_json")


def metric_improved(criterion, val_loss, caption_score, best_val_loss, best_caption_score):
    value = val_loss if criterion == "val_loss" else caption_score
    if value is None or not math.isfinite(value):
        return False
    return value < best_val_loss if criterion == "val_loss" else value > best_caption_score
