"""Isolated live test app using only this project's saved provider configuration."""
import os
from pathlib import Path

from apps.api.main import create_app
from visionagent.api_ledger import CATEGORIES
from visionagent.config import Settings
from visionagent.preferences import apply_persisted

settings = Settings.from_env()
source = settings.data_dir.resolve()
apply_persisted(settings)
settings.data_dir = Path(os.environ.get("VA_STEP4_ONLINE_DATA", "var/step4/online")).resolve()
if settings.data_dir == source or source in settings.data_dir.parents or settings.data_dir in source.parents:
    raise ValueError("Choose a separate data directory for online validation.")
settings.api_ledger = Path("var/step4/deepseek-ledger.sqlite3")
settings.api_category = os.environ.get("VA_STEP4_API_CATEGORY", "pilot")
if settings.api_category not in CATEGORIES:
    raise ValueError("Unknown experiment category.")
settings.provider_mode = "live"
app = create_app(settings)
