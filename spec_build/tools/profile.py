"""Read every table of a config once and report the columns whose values look wrong, with no language model.

usage: python3 /engine/profile.py table_specs/SITE_config.json --site SITE [options]

A test task looks at the few values it asks for. This reads up to --rows rows of every table through the engine
(run_sql.py, one plain SELECT per table) and looks at all of them, column by column. It reports:

  SHORTENED   values cut by the site's listing (many end with '...' at one same length, or stop at one same length).
              For such a column it also asks the site for the rows that hold one word and compares what the site
              returned with what the engine kept: the engine checks every condition again on the value the config
              returns, so rows that the site matched on the full value are dropped when the config returns the cut one.
  ZERO        a number column that is 0 (or empty) in every row read.
  RARE        a number column that holds a value in very few of the rows read, and is empty or 0 in the others.
  EMPTY       a column with no value in any row read.
  SAME AS     two columns with the same value in every row read.
  ONE VALUE   a column with one same value in every row read (listed last, in short).

Three more look across rows and across tables; each is a fact for the column's description:

  TIES        a date or time column of a listing in which many rows share their value: an ORDER BY on it does not
              place those rows, only the site's own order does.
  MATCH       a column that names the records of another table (the same column name, or <table>_<column>): how
              many of its values that table's column holds, and whether the others match once HTML entities are
              decoded. All found = the two columns join; some not found = they do not, and the text says why.
  SUM         number columns of one table tied by a sum, a difference or a product: on every row read, or on most
              (then the rows it fails on hold something the columns do not show). Also two number columns that are
              equal on most rows and differ on some.
  WHEN        a column that is empty (or 0) for exactly the rows that hold certain values of another column of the
              table, and filled for the others.
  FORMAT      a text column whose values come in two to four layouts (digits and letters in other places).
  JOINS       (listed in short) columns whose every value read is a value of another table's column.
  REPEATS     a text column of a whole listing whose values differ in nearly every row, and not in all: it reads
              like the record's name, and it does not identify a record.
  PAIRS       two text columns of one table that go one-to-one in nearly all rows and not in all (two names of
              one thing, such as a person's name and address): one value of the one goes with several of the other.

One looks at the read itself:

  SLOW        a read of which one request took the site longer than --slow seconds (default 10): it asks for too
              many records at once (a page size far above the ones the listing's own control offers), or it waited
              behind another read that does. While such a request runs, the site answers other requests late.

A flag is a question, not a verdict: the site may really hold such values. It is closed by a fix of the config, or
by a line in the --accept file that gives the fact about the site, checked on the site, that explains it.

A table that needs a key (an entry key) is read for key values taken from the rows of a table read before it: the
table its key REFERENCES, or else a table with a column of the same name. For a table whose key values no table
holds (a date range, a search text), give them in the --keys file. Tables that could not be read, and why, are
listed at the end. Every read only reads; nothing on the site is changed.

options:
  --tables A,B       only these tables (default: all)
  --rows N           rows to read per table (default 300)
  --jobs N           tables read side by side (default 4)
  --timeout SEC      time limit of one read (default 240)
  --keys FILE        JSON, key values for tables that need them: {"table": {"key": value, ...}} (or a list of
                     such sets). Choose values that return many rows (a wide date range, a common word).
  --accept FILE      text, one flag per line that is true of the site: "table.column KIND the fact that explains it".
                     Accepted flags are listed apart and not counted as open.
  --out DIR          where the runs' files go (default profile_runs/<time>/); flags.json is written there
  --key-sets N       key values tried for a table that needs keys (default 2; more rows for TIES, MATCH and SUM)
"""

import argparse
import collections
import concurrent.futures
import html
import itertools
import json
import re
import subprocess
import sys
import time
from pathlib import Path

RUN_SQL = Path(__file__).resolve().with_name("run_sql.py")
ELLIPSES = ("...", "…")
ZEROS = {"0", "0.0", "0.00", "0.000", "0.0000", "0.000000"}
NUMBER_TYPES = ("INT", "BIGINT", "SMALLINT", "DEC", "NUM", "REAL", "FLOAT", "DOUBLE")


def parse_schema(ddl):
    """{table: [(column, type, referenced table or None, referenced column or None)]} from the config's CREATE TABLE
    text."""
    tables = {}
    ddl = re.sub(r"/\*.*?\*/", " ", re.sub(r"--[^\n]*", " ", ddl), flags=re.S)      # comments hold commas too
    for match in re.finditer(r"CREATE TABLE\s+(\w+)\s*\((.*?)\)\s*;", ddl, flags=re.S):
        parts, depth, start, body = [], 0, 0, match.group(2)
        for i, ch in enumerate(body):
            depth += ch == "("
            depth -= ch == ")"
            if ch == "," and depth == 0:
                parts.append(body[start:i])
                start = i + 1
        parts.append(body[start:])
        columns = []
        for part in parts:
            words = part.strip().split()
            if (not words or words[0].upper() in ("PRIMARY", "UNIQUE", "FOREIGN", "CHECK", "CONSTRAINT")
                    or not re.fullmatch(r"\w+", words[0])):
                continue
            ref = re.search(r"REFERENCES\s+(\w+)\s*\(\s*(\w+)\s*\)", part)
            columns.append((words[0], words[1].upper() if len(words) > 1 else "",
                            ref.group(1) if ref else None, ref.group(2) if ref else None))
        tables[match.group(1)] = columns
    return tables


def literal(value):
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return str(value)
    return "'" + str(value).replace("'", "''") + "'"


SLOWEST = {}    # folder of a run -> (seconds of its slowest single request, that request's address, its requests)


def run_sql(config, site, sql, out, timeout):
    """One read through run_sql.py. Returns (rows or None, rows the site returned, rows the engine kept, error)."""
    try:
        subprocess.run([sys.executable, str(RUN_SQL), "--exploration-config", config, "--site", site, "--rows", "0",
                        "--timeout", str(timeout), "--out", str(out), sql],
                       capture_output=True, text=True, timeout=timeout + 180)
    except subprocess.TimeoutExpired:
        return None, 0, None, "the read did not end in time"
    outcome, trace = {}, []
    try:
        outcome = json.loads((out / "agent_outcome.json").read_text())
    except (OSError, ValueError):
        return None, 0, None, "the read left no result (the config does not load, or the browser did not start)"
    try:
        for line in (out / "execution_trace.jsonl").read_text().splitlines():
            try:
                trace.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        trace = outcome.get("trace") or []
    fetched, kept = 0, None
    slowest, requests = (0.0, ""), 0
    for event in trace:
        phase = event.get("phase")
        if phase in ("read_candidates_page", "read_script_done"):
            fetched += int(event.get("rows") or 0)
        elif phase == "read_complete":
            kept = event.get("rows")
        elif phase == "endpoint_response" and not event.get("cached"):
            requests += 1
            try:
                took = float(event.get("elapsed_sec") or 0)     # the site's time; the wait for a slot is not in it
            except (TypeError, ValueError):
                took = 0.0
            if took > slowest[0]:
                slowest = (took, str(event.get("url") or ""))
    SLOWEST[str(out)] = (slowest[0], slowest[1], requests, fetched)
    rows = outcome.get("result_rows")
    error = outcome.get("error")
    if outcome.get("status") != "success" or not isinstance(rows, list):
        return None, fetched, kept, str(error or outcome.get("status") or "no rows")[:4000].replace("\n", " ")
    return [row for row in rows if isinstance(row, dict)], fetched, kept, None


def is_zero(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value == 0
    return isinstance(value, str) and value.strip() in ZEROS


def shortened(values):
    """(kind, count, length) when the text values look cut by the site, else None."""
    texts = [v for v in values if isinstance(v, str) and v.strip()]
    if len(texts) < 5:
        return None
    cut = [v.rstrip() for v in texts if v.rstrip().endswith(ELLIPSES)]
    if len(cut) >= 3:
        length, count = collections.Counter(len(v) for v in cut).most_common(1)[0]
        near = sum(1 for v in cut if abs(len(v) - length) <= 3)
        if near >= 3 and near >= 0.6 * len(cut):
            return "ellipsis", len(cut), length
        if len(cut) >= max(5, 0.3 * len(texts)):
            return "ellipsis", len(cut), None
    longest = max(len(v) for v in texts)
    at_longest = [v for v in texts if len(v) == longest]
    digits = sum(ch.isdigit() for v in at_longest for ch in v) / max(1, sum(len(v) for v in at_longest))
    if digits >= 0.15:          # dates, times and codes have one length by their format
        return None
    if (longest >= 20 and len(at_longest) >= max(5, 0.1 * len(texts)) and len(set(at_longest)) >= 3
            and sum(1 for v in at_longest if " " in v.strip()) >= 0.8 * len(at_longest)):
        return "length", len(at_longest), longest
    return None


def test_word(values):
    """A word that some, not all, of the values hold: the word the site is asked for."""
    counts = collections.Counter()
    for value in values:
        if isinstance(value, str):
            counts.update(set(re.findall(r"[A-Za-z]{5,}", value.lower())))
    total = sum(1 for v in values if isinstance(v, str) and v.strip())
    usable = [(n, w) for w, n in counts.items() if 2 <= n <= max(2, total // 3)]
    return max(usable)[1] if usable else None


def unreadable_columns(error):
    """Columns that an error names as having no value to read (filter-only and write-only columns)."""
    found = []
    for match in re.finditer(r"Required fields? (?:have no extraction rule: \[(.*?)\]|'(\w+)' has no matching)", error or ""):
        found += re.findall(r"'(\w+)'", match.group(1)) if match.group(1) else [match.group(2)]
    return found


def profile_table(name, rows, keys, numbers):
    """Flags of one table's rows: [(column, kind, text)]. numbers: the columns the schema types as numbers."""
    flags, n = [], len(rows)
    if n < 3:
        return flags
    columns = [c for c in rows[0] if c not in keys]
    values = {c: [row.get(c) for row in rows] for c in columns}
    empty = [c for c in columns if all(v in (None, "") for v in values[c])]
    for column in empty:
        flags.append((column, "EMPTY", f"no value in any of the {n} rows read"))
    constant = set()
    if n >= 10:
        for column in columns:
            if column in empty:
                continue
            distinct = {json.dumps(v, default=str, sort_keys=True) for v in values[column]}
            if len(distinct) == 1:
                constant.add(column)
                value = values[column][0]
                if is_zero(value):
                    flags.append((column, "ZERO", f"0 in all {n} rows read"))
                else:
                    flags.append((column, "ONE VALUE", f"{json.dumps(value, ensure_ascii=False, default=str)[:60]} in all {n} rows read"))
        for column in columns:
            if column in empty or column in constant:
                continue
            given = [v for v in values[column] if v not in (None, "")]
            if column not in numbers and not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in given):
                continue
            filled = sum(1 for v in given if not is_zero(v))
            if filled == 0:
                constant.add(column)
                flags.append((column, "ZERO", f"0 or empty in all {n} rows read"))
            elif n >= 20 and filled <= 0.05 * n:
                flags.append((column, "RARE", f"a value in only {filled} of the {n} rows read, empty or 0 in the others"))
        seen = {}
        for column in columns:
            if column in empty or column in constant:
                continue
            key = json.dumps(values[column], default=str, sort_keys=True)
            if key in seen:
                flags.append((column, "SAME AS", f"the same value as {seen[key]} in all {n} rows read"))
            else:
                seen[key] = column
    for column in columns:
        found = shortened(values[column])
        if found:
            kind, count, length = found
            texts = sum(1 for v in values[column] if isinstance(v, str) and v.strip())
            if kind == "ellipsis":
                text = (f"{count} of {texts} values end with '...'" + (f" at about {length} characters" if length else ""))
            else:
                text = f"{count} of {texts} values are exactly {length} characters long, and none is longer"
            flags.append((column, "SHORTENED", text))
    return flags


DATE_TYPES = ("TIMESTAMP", "DATE", "TIME")
DATE_TEXT = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2})?)?")


def shared_values(rows, keys, types):
    """TIES: [(column, text)] for the date and time columns of a table read without keys."""
    flags = []
    if keys or len(rows) < 20:
        return flags
    for column in rows[0]:
        given = [str(row.get(column)) for row in rows if row.get(column) not in (None, "")]
        if len(given) < 20:
            continue
        if not (types.get(column, "").upper().startswith(DATE_TYPES) or all(DATE_TEXT.match(v) for v in given[:60])):
            continue
        counts = collections.Counter(given)
        shared = sum(c for c in counts.values() if c > 1)
        if shared >= 0.2 * len(given):
            value, most = counts.most_common(1)[0]
            flags.append((column, f"{shared} of the {len(given)} rows read share their value with another row "
                                  f"({len(counts)} distinct values; {most} rows hold '{value}'): ORDER BY this column "
                                  f"does not place them, the site's own order does"))
    return flags


def stems(table):
    """Names a column of another table may start with to mean this table's records: admin_products -> product."""
    words, found = table.split("_"), set()
    for start in range(len(words)):
        name = "_".join(words[start:])
        found.add(name)
        for end in ("ies", "es", "s"):
            if name.endswith(end) and len(name) > len(end) + 2:
                found.add(name[: -len(end)] + ("y" if end == "ies" else ""))
    return found


def matches(read, keys_of, capped):
    """MATCH: [(table, column, text)]. A column is compared with the column of a table read without keys that
    identifies that table's rows (nearly one value per row)."""
    flags, identifying = [], {}
    for name, rows in read.items():
        if keys_of.get(name) or len(rows) < 10:
            continue
        for column in rows[0]:
            values = [str(row.get(column)) for row in rows if row.get(column) not in (None, "")]
            if len(values) >= 10 and len(set(values)) >= 0.9 * len(rows):
                identifying[(name, column)] = set(values)
    for name, rows in read.items():
        if len(rows) < 3:
            continue
        for column in rows[0]:
            mine = {str(row.get(column)) for row in rows if row.get(column) not in (None, "")}
            if len(mine) < 3:
                continue
            for (other, target), theirs in identifying.items():
                if other == name or not (column == target or any(column == f"{stem}_{target}" for stem in stems(other))):
                    continue
                found = mine & theirs
                if len(found) < 0.3 * len(mine):
                    continue                                    # another thing under the same name
                note = f" (only the first {len(read[other])} rows of {other} were read)" if other in capped else ""
                if len(found) == len(mine):
                    flags.append((name, column, f"= {other}.{target}{note}"))
                    continue
                missing = sorted(mine - theirs)
                decoded = {html.unescape(v).strip().casefold() for v in theirs}
                healed = [v for v in missing if html.unescape(v).strip().casefold() in decoded]
                text = (f"{len(found)} of its {len(mine)} distinct values are values of {other}.{target}, "
                        f"{len(missing)} are not (e.g. {json.dumps(missing[:2], ensure_ascii=False)[:120]}){note}")
                if healed:
                    text += (f"; {len(healed)} of these are the same once HTML entities, case and outer spaces are "
                             f"set aside (e.g. {json.dumps(healed[0], ensure_ascii=False)[:70]})")
                flags.append((name, column, text))
    return flags


def empty_when(rows, keys):
    """WHEN: [(column, text)]: a column empty or 0 for exactly the rows holding some values of a column with few values."""
    flags, n = [], len(rows)
    if n < 30:
        return flags
    codes = {}
    for column in rows[0]:
        values = [json.dumps(row.get(column), ensure_ascii=False, default=str) for row in rows]
        if 2 <= len(set(values)) <= 12:
            codes[column] = values
    for column in rows[0]:
        if column in keys:
            continue
        blank = [row.get(column) in (None, "") or is_zero(row.get(column)) for row in rows]
        if not 0.02 * n <= sum(blank) <= 0.98 * n or column in codes and len(set(codes[column])) <= 2:
            continue
        for other, values in codes.items():
            if other == column:
                continue
            by_value = collections.defaultdict(lambda: [0, 0])
            for value, is_blank in zip(values, blank):
                by_value[value][is_blank] += 1
            if all(min(filled, blanks) <= 0.02 * (filled + blanks) for filled, blanks in by_value.values()):
                without = sorted(v for v, (filled, blanks) in by_value.items() if blanks > filled)
                if without and len(without) < len(by_value) and min(sum(blank), n - sum(blank)) >= 5:
                    count = sum(by_value[v][1] for v in without)
                    flags.append((column, f"empty or 0 in the {count} rows whose {other} is {', '.join(without)[:160]}, "
                                          f"filled in the others ({n} rows read)"))
                    break
    return flags


def layouts(rows, keys, numbers=()):
    """FORMAT: [(column, text)]: a text column whose values come in two to four layouts."""
    flags, n = [], len(rows)
    if n < 20:
        return flags
    for column in rows[0]:
        values = [row.get(column) for row in rows if isinstance(row.get(column), str) and row.get(column).strip()]
        if (column in keys or column in numbers or len(values) < 20 or len(set(values)) < 10
                or not any(ch.isdigit() for v in values[:40] for ch in v)):
            continue
        shapes = collections.Counter(re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", v)) for v in values)
        if 2 <= len(shapes) <= 4:                               # one value in another layout is enough to miss a match
            examples = []
            for shape, count in shapes.most_common():
                example = next(v for v in values if re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "9", v)) == shape)
                examples.append(f"{count} like '{example[:40]}'")
            flags.append((column, f"{len(shapes)} layouts in the {len(values)} values read: " + ", ".join(examples)))
    return flags


def plain_text(rows, column):
    """The column's non-empty text values, or [] when they are dates or long texts (not names)."""
    values = [row.get(column) for row in rows if isinstance(row.get(column), str) and row.get(column).strip()]
    if not values or DATE_TEXT.match(values[0]) or sorted(len(v) for v in values)[len(values) // 2] > 80:
        return []
    return values


def repeats(rows, keys, numbers=()):
    """REPEATS: [(column, text)]: a name-like column of a table read without keys that is different in nearly every
    row and not in all."""
    flags, n = [], len(rows)
    if keys or n < 20:
        return flags
    for column in rows[0]:
        values = [] if column in numbers else plain_text(rows, column)
        counts = collections.Counter(values)
        if len(values) < 0.9 * n or len(counts) == len(values) or len(counts) < 0.9 * len(values):
            continue
        shared = [value for value, count in counts.most_common() if count > 1]
        examples = ", ".join(f"'{value[:40]}' in {counts[value]}" for value in shared[:3])
        flags.append((column, f"{len(shared)} values are held by two or more of the {len(values)} rows read "
                              f"({sum(counts[v] for v in shared)} rows; {examples}): the column does not identify a row"))
    return flags


def pairs(rows, keys, numbers=()):
    """PAIRS: [(column, text)]: two text columns that go one-to-one in nearly all rows and not in all."""
    flags, n = [], len(rows)
    if n < 40:
        return flags
    columns, taken = [], set()
    for column in rows[0]:
        values = [] if column in keys or column in numbers else plain_text(rows, column)
        whole = tuple(str(row.get(column)) for row in rows)       # a column equal to one already taken adds nothing
        if len(values) >= 0.5 * n and 10 <= len(set(values)) <= 0.5 * len(values) and whole not in taken:
            columns.append(column)
            taken.add(whole)
    for a, b in itertools.combinations(columns, 2):
        forth, back = collections.defaultdict(set), collections.defaultdict(set)
        for row in rows:
            x, y = row.get(a), row.get(b)
            if isinstance(x, str) and x.strip() and isinstance(y, str) and y.strip():
                forth[x].add(y)
                back[y].add(x)
        several_a = [x for x, ys in forth.items() if len(ys) > 1]
        several_b = [y for y, xs in back.items() if len(xs) > 1]
        if (len(forth) < 10 or len(back) < 10 or not (several_a or several_b)
                or len(several_a) > 0.1 * len(forth) or len(several_b) > 0.1 * len(back)):
            continue
        parts = []
        for one, other, several, table in ((a, b, several_a, forth), (b, a, several_b, back)):
            if several:
                example = max(several, key=lambda value: len(table[value]))
                parts.append(f"{len(several)} of the {len(table)} values of {one} go with two or more values of {other} "
                             f"(e.g. '{example[:40]}' with {', '.join(repr(v[:30]) for v in sorted(table[example])[:3])})")
        flags.append((a, f"goes one-to-one with {b} in most rows read, not in all: " + "; ".join(parts)))
    return flags


def number(value):
    if isinstance(value, bool) or value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def sums(rows, numbers):
    """SUM: [(column, text)]: t = a + b, a - b, a * b, a + b + c, a + b - c, a - b - c over the number columns of one
    table; an empty term counts as 0. The largest column of a relation is its left side, each relation is listed once."""
    if len(rows) < 20:
        return []
    columns = []
    for column in rows[0]:
        values = [number(row.get(column)) for row in rows]
        given = [v for v in values if v is not None]
        if (numbers and column not in numbers) or (not numbers and len(given) < len(rows) * 0.5):
            continue
        if len(given) < 2 or re.search(r"(^|_)(id|iid|line|position|page)$", column):
            continue
        raw = [row.get(column) for row in rows if row.get(column) not in (None, "")]
        if len(given) >= 20 and len(set(given)) <= 5 and not any("." in str(v) for v in raw):
            continue                                            # whole numbers with few values: a code, not an amount
        if any(values == other[1] for other in columns):
            continue                                            # the same as a column already taken (SAME AS)
        if len(set(given)) == len(rows) and all(float(v).is_integer() for v in given):
            continue                                            # a running number, not an amount
        wide = len(given) >= 20 and len(set(given)) >= 3        # only such a column can be a left side
        columns.append((column, values, sum(abs(v) for v in given) / len(given), wide))
    columns = sorted(columns, key=lambda c: (not c[3], -c[2]))[:14]
    found, seen = [], set()

    def fit(target, terms, combine):
        usable = good = 0
        for i in range(len(rows)):
            left = target[1][i]
            if left is None:
                continue
            parts = [t[1][i] or 0.0 for t in terms]
            usable += 1
            good += abs(left - combine(parts)) <= 0.011
        return usable, good

    shapes = [("{0}", lambda p: p[0], 1),
              ("{0} + {1}", lambda p: p[0] + p[1], 2), ("{0} - {1}", lambda p: p[0] - p[1], 2),
              ("{0} * {1}", lambda p: p[0] * p[1], 2), ("{0} + {1} + {2}", lambda p: p[0] + p[1] + p[2], 3),
              ("{0} + {1} - {2}", lambda p: p[0] + p[1] - p[2], 3), ("{0} - {1} - {2}", lambda p: p[0] - p[1] - p[2], 3)]
    for index, target in enumerate(columns):
        if not target[3]:
            continue
        smaller = columns[index + 1:]                           # smaller columns, then the ones filled in few rows
        if sum(1 for v in target[1] if v) < 0.5 * sum(1 for v in target[1] if v is not None):
            continue                                            # a left side that is mostly 0 fits anything
        best = None
        for text, combine, size in shapes:
            for terms in itertools.permutations(smaller, size):
                if text in ("{0} + {1}", "{0} * {1}", "{0} + {1} + {2}") and [t[0] for t in terms] != sorted(t[0] for t in terms):
                    continue
                if text == "{0} + {1} - {2}" and terms[0][0] > terms[1][0]:
                    continue
                if text == "{0} - {1} - {2}" and terms[1][0] > terms[2][0]:
                    continue
                if any(sum(1 for v in t[1] if v) < 2 for t in terms):
                    continue                                    # a term that is 0 everywhere adds nothing
                usable, good = fit(target, terms, combine)
                if usable < 20 or good < 0.6 * usable or (size == 1 and good == usable):
                    continue                                    # equal on every row is SAME AS
                if text == "{0} * {1}" and any(not t[3] for t in terms):
                    continue
                key = frozenset([target[0]] + [t[0] for t in terms])
                rank = (good == usable, -size, good)
                if best is None or rank > best[0]:
                    best = (rank, key, text.format(*[t[0] for t in terms]), usable, good)
        if best and best[1] not in seen:
            seen.add(best[1])
            _, _, formula, usable, good = best
            if good == usable:
                found.append((target[0], f"= {formula} on all {usable} rows read"))
            elif "+" not in formula and "-" not in formula and "*" not in formula:
                found.append((target[0], f"= {formula} on {good} of the {usable} rows read and differs on the other "
                                         f"{usable - good}"))
            else:
                found.append((target[0], f"= {formula} on {good} of the {usable} rows read; the other {usable - good} "
                                         f"hold something these columns do not show"))
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--site", required=True)
    parser.add_argument("--tables")
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--keys")
    parser.add_argument("--accept")
    parser.add_argument("--out")
    parser.add_argument("--key-sets", type=int, default=2)
    parser.add_argument("--slow", type=float, default=10,
                        help="seconds: a read is flagged SLOW when one of its requests took the site longer")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    tables = config.get("tables") or {}
    schema = parse_schema(config.get("schema") or "")
    wanted = [t.strip() for t in args.tables.split(",")] if args.tables else list(tables)
    out = Path(args.out or f"profile_runs/{time.strftime('%Y%m%dT%H%M%S')}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    keys_of = {name: list((tables.get(name) or {}).get("entry_keys") or []) for name in tables}
    given_keys = {}
    if args.keys:
        for name, sets in json.loads(Path(args.keys).read_text()).items():
            given_keys[name] = [s for s in (sets if isinstance(sets, list) else [sets]) if isinstance(s, dict) and s]
    accepted = {}
    if args.accept and Path(args.accept).exists():
        for line in Path(args.accept).read_text().splitlines():
            match = re.match(r"\s*(\w+)\.(\w+)\s+(SHORTENED|ZERO|RARE|EMPTY|SAME AS|ONE VALUE|TIES|MATCH|SUM|WHEN|FORMAT|JOINS|REPEATS|PAIRS|SLOW)\s+(\S.*)", line)
            if match:
                accepted[(match.group(1), match.group(2), match.group(3))] = match.group(4).strip()

    read, failed, counter, slow = {}, {}, itertools.count(1), {}

    def read_table(name, where):
        """SELECT * of one table; columns that the engine says no read fills are left out and the read is tried again."""
        names, dropped, select = [c for c, *_ in schema.get(name, [])], [], "*"
        for _ in range(4):
            sql = f"SELECT {select} FROM {name}" + (f" WHERE {where}" if where else "") + f" LIMIT {args.rows}"
            folder = out / f"{next(counter):03d}_{name}"
            result = run_sql(args.config, args.site, sql, folder, args.timeout)
            timing = SLOWEST.get(str(folder))
            if timing and timing[0] > slow.get(name, (0,))[0]:
                slow[name] = timing
            more = [c for c in unreadable_columns(result[3]) if c in names and c not in dropped]
            if result[0] is not None or not more:
                return result
            dropped += more
            kept = [c for c in names if c not in dropped]
            if not kept:
                return result
            select = ", ".join(kept)
        return result

    def key_rows(name):
        """Up to two sets of key values for a table that needs keys: the given ones, or from tables already read."""
        keys = keys_of[name]
        if given_keys.get(name):
            return given_keys[name][:args.key_sets]
        references = {column: (table, target) for column, _, table, target in schema.get(name, []) if table}
        sources = []
        parents = {references[k][0] for k in keys if k in references}
        if len(parents) == 1 and all(k in references for k in keys):
            parent = parents.pop()
            sources.append((parent, {k: references[k][1] for k in keys}))
        for other, rows in read.items():
            if rows and all(k in rows[0] for k in keys):
                sources.append((other, {k: k for k in keys}))
        for parent, mapping in sources:
            rows = read.get(parent) or []
            found = []
            for row in rows:
                picked = {k: row.get(c) for k, c in mapping.items()}
                if all(v not in (None, "") for v in picked.values()) and picked not in found:
                    found.append(picked)
                if len(found) == args.key_sets:
                    break
            if found:
                return found
        return []

    free = [n for n in wanted if n in tables and not keys_of[n]]
    keyed = [n for n in wanted if n in tables and keys_of[n]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for name, result in zip(free, pool.map(lambda n: read_table(n, None), free)):
            rows, _, _, error = result
            if rows is None:
                failed[name] = error
            else:
                read[name] = rows
        pending = list(keyed)
        for _ in range(3):                      # a keyed table may take its keys from another keyed table
            jobs = [(n, key_rows(n)) for n in pending]
            jobs = [(n, k) for n, k in jobs if k]
            if not jobs:
                break

            def read_keyed(job):
                name, picks = job
                rows, errors = [], []
                for pick in picks:
                    where = " AND ".join(f"{k} = {literal(v)}" for k, v in pick.items())
                    got, _, _, error = read_table(name, where)
                    if got is None:
                        errors.append(error)
                    else:
                        rows.extend(got)
                return rows, errors

            for (name, _), (rows, errors) in zip(jobs, pool.map(read_keyed, jobs)):
                pending.remove(name)
                if rows:
                    read[name] = rows
                elif errors:
                    failed[name] = errors[0]
                else:
                    read[name] = []
        for name in pending:
            failed.setdefault(name, "needs " + ", ".join(keys_of[name]) + ": no table read before it holds these "
                              "values; give a set of values for this table in the --keys file")

        flags = []
        for name in wanted:
            if name in read:
                numbers = {c for c, kind, *_ in schema.get(name, []) if kind.startswith(NUMBER_TYPES)}
                for column, kind, text in profile_table(name, read[name], keys_of[name], numbers):
                    flags.append({"table": name, "column": column, "kind": kind, "text": text})
                types = {c: kind for c, kind, *_ in schema.get(name, [])}
                for column, text in shared_values(read[name], keys_of[name], types):
                    flags.append({"table": name, "column": column, "kind": "TIES", "text": text})
                for column, text in sums(read[name], numbers):
                    flags.append({"table": name, "column": column, "kind": "SUM", "text": text})
                for column, text in empty_when(read[name], keys_of[name]):
                    flags.append({"table": name, "column": column, "kind": "WHEN", "text": text})
                for column, text in layouts(read[name], keys_of[name], numbers):
                    flags.append({"table": name, "column": column, "kind": "FORMAT", "text": text})
                for column, text in repeats(read[name], keys_of[name], numbers):
                    flags.append({"table": name, "column": column, "kind": "REPEATS", "text": text})
                for column, text in pairs(read[name], keys_of[name], numbers):
                    flags.append({"table": name, "column": column, "kind": "PAIRS", "text": text})
        for name in wanted:
            took, address, requests, fetched = slow.get(name, (0.0, "", 0, 0))
            if took >= args.slow:
                flags.append({"table": name, "column": "read", "kind": "SLOW", "text": (
                    f"one request of this read took the site {took:.0f} s ({address.split('?')[0][-80:]}); the read made "
                    f"{requests} request{'s' if requests != 1 else ''} for {fetched} rows. A request that long asks for "
                    f"too much at once, or is slowed by another read that does: read the listing page by page, in a "
                    f"page size its own control offers, and run the profile again")})
        capped = {name for name, rows in read.items() if not keys_of[name] and len(rows) >= args.rows}
        for name, column, text in matches({n: read[n] for n in wanted if n in read}, keys_of, capped):
            flags.append({"table": name, "column": column, "kind": "JOINS" if text.startswith("= ") else "MATCH", "text": text})

        def condition(flag):
            """Ask for the rows that hold one word of a cut column: what the site returned against what was counted."""
            name, column = flag["table"], flag["column"]
            if keys_of[name]:
                return None
            word = test_word([row.get(column) for row in read[name]])
            if not word:
                return None
            sql = f"SELECT COUNT(*) AS n FROM {name} WHERE {column} ILIKE '%{word}%'"
            rows, fetched, _, error = run_sql(args.config, args.site, sql, out / f"{next(counter):03d}_{name}_word",
                                                args.timeout)
            try:
                counted = int(rows[0]["n"])
            except (TypeError, ValueError, KeyError, IndexError):
                return None
            if error or not fetched:
                return None
            if fetched < len(read[name]):
                if counted < fetched:
                    return (f"Asked for the rows whose {column} holds '{word}', the site returned {fetched} rows and "
                            f"the count came out {counted}: the site matches the full value, the engine checks the "
                            f"condition again on the cut one, so rows the site found are dropped")
                return None
            return (f"A condition on this column is checked on the cut value only (no filter of the site was asked: "
                    f"the count for '{word}' came out {counted} over {fetched} rows fetched), so a row whose match "
                    f"lies past the cut is missed")

        short = [f for f in flags if f["kind"] == "SHORTENED"]
        for flag, extra in zip(short, pool.map(condition, short)):
            if extra:
                flag["text"] += ". " + extra

    for flag in flags:
        reason = accepted.get((flag["table"], flag["column"], flag["kind"]))
        if reason:
            flag["accepted"] = reason
    (out / "flags.json").write_text(json.dumps({"flags": flags, "not_read": failed}, indent=1, ensure_ascii=False))
    print(f"profile of {args.config}: {len(wanted)} tables; {len(read)} read ({sum(len(r) for r in read.values())} rows), "
          f"{len(failed)} not read")
    kinds = ("SLOW", "SHORTENED", "ZERO", "RARE", "SAME AS", "EMPTY", "TIES", "MATCH", "SUM", "WHEN", "FORMAT", "REPEATS", "PAIRS")
    open_flags = [f for f in flags if f["kind"] in kinds and "accepted" not in f]
    for kind in kinds:
        for flag in open_flags:
            if flag["kind"] == kind:
                print(f"{kind:9} {flag['table']}.{flag['column']}: {flag['text']}")
    ones = collections.defaultdict(list)
    for flag in flags:
        if flag["kind"] == "ONE VALUE" and "accepted" not in flag:
            ones[flag["table"]].append(flag["column"])
    for table, columns in ones.items():
        print(f"ONE VALUE {table}: {', '.join(columns)}")
    joins = collections.defaultdict(list)
    for flag in flags:
        if flag["kind"] == "JOINS" and "accepted" not in flag:
            joins[flag["table"]].append(f"{flag['column']} {flag['text']}")
    for table, columns in joins.items():
        print(f"JOINS     {table}: {'; '.join(columns)}")
    for name, error in failed.items():
        print(f"not read  {name}: {error if len(error) <= 420 else error[:160] + ' ... ' + error[-240:]}")
    done = [f for f in flags if "accepted" in f]
    if done:
        print(f"accepted  {len(done)} flags explained in {args.accept}")
    print(f"{len(open_flags)} open flags ({', '.join(kinds)}), {sum(len(c) for c in ones.values())} columns with one "
          f"value, {len(failed)} tables not read. files: {out}")


if __name__ == "__main__":
    main()
