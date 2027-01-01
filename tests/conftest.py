import os
import tempfile
from pathlib import Path

_TMP = Path(tempfile.mkdtemp(prefix="financetune_test_"))
os.environ.setdefault("FINANCETUNE_DB", str(_TMP / "test.db"))
os.environ.setdefault("FINANCETUNE_ARTIFACTS", str(_TMP / "artifacts"))


import os
import tempfile
from pathlib import Path

import pytest


@pytest.fixture
def temp_db():
    """Provide a temporary database for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    
    # Set environment variable for test database
    old_db_path = os.environ.get("FINANCETUNE_DB_PATH")
    os.environ["FINANCETUNE_DB_PATH"] = db_path
    
    yield db_path
    
    # Cleanup
    if old_db_path:
        os.environ["FINANCETUNE_DB_PATH"] = old_db_path
    else:
        os.environ.pop("FINANCETUNE_DB_PATH", None)
    try:
        os.unlink(db_path)
    except OSError:
        pass
