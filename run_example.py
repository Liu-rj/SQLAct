"""Ask SQLAct a question about a public website: https://quotes.toscrape.com, made for practicing web scraping.

It needs an API key, but no login and none of the WebArena websites. The question joins two tables of
table_specs/quotes_config.json: the quotes are listed by tag, and the birth dates are on the authors' own pages.

Usage: python run_example.py [--config run_configs/gpt-6-luna.yml]
"""

import argparse
import subprocess
import sys
from pathlib import Path

QUESTION = ("Which authors of quotes tagged 'love' were born before 1900? "
            "Give each author's name and date of birth, oldest first.")

# Read from the website without SQLAct: 14 quotes on two pages are tagged 'love', and they have 11 authors.
EXPECTED = """\
Jane Austen           December 16, 1775
Alfred Tennyson       August 6, 1809
Friedrich Nietzsche   October 15, 1844
J.M. Barrie           May 9, 1860
André Gide            November 22, 1869
C.S. Lewis            November 29, 1898"""


def main():
    parser = argparse.ArgumentParser(description="Ask SQLAct a question about a public website.")
    parser.add_argument("--config", default="run_configs/gpt-6-luna.yml", help="YAML config file location")
    config = Path(parser.parse_args().config).resolve()
    done = subprocess.run([sys.executable, "run.py", "--config", str(config), "--site-config", "site_configs/quotes.yml",
                           "--question", QUESTION], cwd=Path(__file__).resolve().parent)
    if done.returncode:
        sys.exit(done.returncode)
    print(f"\nExpected answer:\n{EXPECTED}\n\nTo check it yourself, open https://quotes.toscrape.com/tag/love/ and follow "
          "the (about) link of each author.")


if __name__ == "__main__":
    main()
