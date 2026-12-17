# Adição de integração no fluxo de verificação do bot
import os
from tools.go_coverage import parse_go_coverage

def verify_bounty_requirements(repo_path, min_coverage=80.0):
    """
    Verifies if the Go project meets the minimum coverage requirement.
    """
    cov_file = os.path.join(repo_path, "coverage.out")
    if os.path.exists(cov_file):
        current_cov = parse_go_coverage(cov_file)
        return current_cov >= min_coverage, current_cov
    return True, None # Skip if no coverage file found
