import pytest
import os
from tools.go_coverage import parse_go_coverage

def test_parse_go_coverage(tmp_path):
    d = tmp_path / "sub"
    d.mkdir()
    f = d / "coverage.out"
    f.write_text("mode: set\nexample.go:1.2,2.3 10 1\nexample.go:3.4,4.5 10 0")
    
    coverage = parse_go_coverage(str(f))
    # 10 covered out of 20 total = 50%
    assert coverage == 50.0

def test_empty_coverage():
    # The function returns 0.0 for non-existent files
    assert parse_go_coverage("non_existent.out") == 0.0

def test_zero_division():
    # Test case where total_stmts is 0 to ensure no ZeroDivisionError
    import tempfile
    tmp = tempfile.NamedTemporaryFile(mode='w', delete=False)
    tmp.write("mode: set\n")
    tmp.close()
    try:
        assert parse_go_coverage(tmp.name) == 0.0
    finally:
        if os.path.exists(tmp.name):
            os.remove(tmp.name)
