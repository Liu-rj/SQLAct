"""Shared setup. No test uses a real website: the sites' addresses are set to names that never exist."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# Read by browser_env/env_config.py at import. The ports and paths are WebArena's standard ones.
os.environ.update({
    "SHOPPING": "http://shopping.invalid:7770",
    "SHOPPING_ADMIN": "http://shopping-admin.invalid:7780/admin",
    "REDDIT": "http://reddit.invalid:9999",
    "GITLAB": "http://gitlab.invalid:8023",
    "WIKIPEDIA": "http://wikipedia.invalid:8888/wikipedia_en_all_maxi_2022-05/A/User:The_other_Kiwix_guy/Landing",
    "MAP": "http://map.invalid:3000",
    "HOMEPAGE": "http://homepage.invalid:4399",
})
for service in ("MAP_SEARCH", "MAP_CAR", "MAP_BIKE", "MAP_FOOT"):
    os.environ.pop(service, None)
