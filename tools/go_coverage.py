import re
import os

def parse_go_coverage(file_path):
    """
    Parses a Go coverage profile file and returns the total coverage percentage.
    Format: mode: set/count/atomic
    file.go:line.col,line.col numstmt count
    """
    if not os.path.exists(file_path):
        return 0.0

    total_stmts = 0
    covered_stmts = 0

    with open(file_path, 'r') as f:
        for line in f:
            if line.startswith('mode:'):
                continue
            # Regex to extract: file:start_line.col,end_line.col numstmt count
            match = re.match(r'^[^:]+:\d+\.\d+,\d+\.\d+\s+(\d+)\s+(\d+)', line)
            if match:
                numstmt = int(match.group(1))
                count = int(match.group(2))
                total_stmts += numstmt
                if count > 0:
                    covered_stmts += numstmt

    if total_stmts == 0:
        return 0.0
    
    return (covered_stmts / total_stmts) * 100
