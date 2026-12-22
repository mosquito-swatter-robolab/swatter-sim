import os

from hypothesis import settings

settings.register_profile("gate", derandomize=True, deadline=None, max_examples=200)
settings.register_profile("explore", derandomize=False, deadline=None, max_examples=5000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "gate"))
