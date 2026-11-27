"""Task-local quality settings shared by inference adapters."""
from contextlib import contextmanager
from contextvars import ContextVar

PROFILE = ContextVar("inference_profile", default="balanced")


def mixed_precision(settings, device):
    return device.startswith("cuda") and (settings.vision_fp16 or PROFILE.get() == "fast") and PROFILE.get() != "precise"


@contextmanager
def inference_profile(profile):
    token = PROFILE.set(profile)
    try:
        yield
    finally:
        PROFILE.reset(token)
