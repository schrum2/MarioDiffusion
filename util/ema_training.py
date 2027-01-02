from contextlib import contextmanager

import torch


def cpu_parameters(model):
    return [p.detach().to("cpu").requires_grad_(p.requires_grad) for p in model.parameters()]


def update_ema(ema, model, sync_gradients, optimizer_step_was_skipped):
    if sync_gradients and not optimizer_step_was_skipped:
        ema.step(cpu_parameters(model))


@contextmanager
def ema_weights(ema, model):
    parameters = list(model.parameters())
    saved = [p.detach().to("cpu", copy=True) for p in parameters]
    try:
        ema.copy_to(parameters)
        yield
    finally:
        with torch.no_grad():
            for parameter, original in zip(parameters, saved):
                parameter.copy_(original)
