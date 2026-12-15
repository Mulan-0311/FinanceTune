import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="financetune_test_"))
os.environ.setdefault("FINANCETUNE_DB", str(_TMP / "test.db"))
os.environ.setdefault("FINANCETUNE_ARTIFACTS", str(_TMP / "artifacts"))
