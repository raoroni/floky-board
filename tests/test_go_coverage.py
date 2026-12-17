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
    assert parse_go_coverage("non_existent.out") == 0.0
