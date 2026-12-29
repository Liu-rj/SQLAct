"""Run all 812 tasks of WebArena, each website with its own table spec.

Usage: python run_webarena.py --config run_configs/gpt-6-luna.yml [--sites shopping gitlab ...]
"""

from runner_utils.benchmark import run_benchmark

# The websites with a file in site_configs/, and multi: the tasks on two websites.
SITES = ("shopping", "shopping_admin", "gitlab", "reddit", "map", "multi")

if __name__ == "__main__":
    run_benchmark("webarena", SITES)
