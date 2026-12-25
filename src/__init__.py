"""Pin FLA dispatch before importing its layers."""

import os

os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")
