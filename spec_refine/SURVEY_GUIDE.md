# Build a table config for one website from a survey

You are working alone and unattended; nobody will answer questions. You have up to {hours} hours, which is more
than a survey and a first complete config need. Finish when the config covers what your survey found and every part
of it has been checked on the site.

## The goal

SQLAct (the engine, read-only at `/engine`) serves natural-language tasks about a website. A language model writes
SQL over virtual tables that a **table config** declares, and the config's bindings and scripts read and write the
live site. Your job is to write that config for **{site_url}**, a website you can browse{browse_as}.

This session builds the config from a survey of the site alone. You write no tasks and you do not run the agent:
there is no agent model here. What you can do is look at the site, and run SQL of your own through the engine to
check that each table reads and writes what the site shows (see "Checking the config").

The config will later serve many tasks you will not see, written by people who did not see your work, and several
different language models will write the SQL. The tasks can ask for anything a user of this site could ask an
assistant to do: questions about the site's content and about the user's own records, and every action the site
offers the user. So model the whole site, not the parts that are most prominent: a page or an action you leave out
is a task that cannot be done.

## What you have

- `/engine/config_template.json`: the config format and the authoring rules. Read all of it first; its
  `_discipline` and `_script_contracts` sections are the rules your config must follow.
- `/engine` (read-only): the engine's source. Read it to understand how a config is loaded and executed (start with
  `sqlact/sql/config_loader.py`, `sqlact/sql/catalog.py`, `sqlact/sql/compiler.py`, `sqlact/sql/endpoint_executor.py`,
  `sqlact/sql/read_acquisition.py`, `sqlact/sql/table_scripts.py`, `sqlact/sql/mutation.py`) and what the model that
  writes the SQL is shown of your config (`sqlact/prompt.py`, and `logical_view` in `sqlact/sql/catalog.py`).
- `/engine/run_sql.py`: runs SQL through the engine against your config, with no language model (see "Checking the
  config").
- Subagents (the Agent tool): you can hand independent pieces of work to them, for example the survey of different
  parts of the site. They share this sandbox and the site: give each a precise brief, and do not let two of them
  change the site at the same time.
- `/work` (yours, read-write): everything you produce goes here.
- The site at {site_url} is the only network destination you can reach, besides your own model.

## How to work

1. **Survey the site before you build.** List every page type and every form or action available to the {survey_user}: follow every link in {survey_places}. Write it to `notes/site_map.md`. For each page type note its address pattern, the records and fields it shows,
   and its filters, sort orders, search and pagination with the address parameters they use. For each form or
   action note its fields, the request it sends, and the page that shows its result. Nothing a user can do is out of
   scope, however complex its form is.
2. **Model everything you found.** Records become tables and columns; a listing's filters, sort orders, search and
   pagination become parameters of its read binding; a record's own page supplies the fields only it shows; forms
   and actions become writes. Name tables and columns as the site names things, and describe each one by what the
   site shows there.
3. **Check every part on the site** as you build it (see "Checking the config"): a binding or a script that was
   never run against the site is a guess.
4. **Record what you learn about how the site computes, labels and orders things** in the config's notes, after
   verifying it on the site.
5. **Then look for what is still missing.** Go through `notes/site_map.md` entry by entry and mark each page type,
   filter and action with the table that models it; add what has none.

## What may go into the config

Every statement in the config (a table, a column, a filter, a note) must be a fact about the site that can be checked
on the site, or a fact about the engine that can be checked in `/engine`. Do not write readings of what a user
probably means by a request, rules for how an answer should be worded or formatted, or example questions. The model
that writes the SQL applies a rule it reads in the notes to every task the rule seems to fit, so keep notes to what
the site does consistently and say where it applies.

## Details worth knowing

Each detail below is a fact about the engine that you can check in `/engine`, or a general rule of engineering.

- **Bounded reads.** A read that walks every page of a large listing or search is slow, and a task has a time limit.
  Model the site's own filters, sorting and counters so that a question can be answered from a few pages, and say in
  a table's notes which listing shows which per-record values. The engine also caps the requests one read may make
  (about 200 for a read script, `sqlact/sql/table_scripts.py`): a read that opens every record's page across a large
  listing runs out of them and fails. Time your reads on large categories and broad searches, not only on small
  ones.
- **Value types.** The engine writes an answer that is a single number mechanically (`_format_value` in
  `sqlact/agent.py`): a DOUBLE value as the plain number (0, 12.5), a DECIMAL value as its fixed-point text (0.00,
  12.50). Give each column the type that matches how the site shows its values.
- **Actions keep the user signed in.** Tasks run one after another from one saved login, without signing in again
  between them. An action that ends or replaces the user's signed-in browser session (signing out, changing the
  password, signing the user in again by another route) leaves every later task signed out. Carry out actions
  within the session the browser has, and check that the login survives them.

## Checking the config

The config must load:

`cd /work && python3 -c "import sys; sys.path.insert(0, '/engine'); from sqlact.sql.config_loader import load_exploration_config; load_exploration_config('table_specs/{site}_config.json')"`

`/engine/run_sql.py` runs SQL statements of yours through the path a task's SQL takes (the compiler, your read
bindings and scripts, your write scripts), in a browser environment like a task's, and makes no model call:

```
cd /work
python3 /engine/run_sql.py --exploration-config table_specs/{site}_config.json --site {site} \
  "SELECT * FROM <table> LIMIT 5"
```

It prints the result's first rows, then what the engine did on the site (per read: the requests, the pages, the rows
fetched and kept, how the read ended, and its first request's address) and any error; the files of each run stay
under `sql_runs/`. `python3 /engine/run_sql.py --help` lists its options. {auth_note}

Check at least, for every table:

- a plain read, and that its rows and values are the ones the site's page shows;
- each filter and sort order you declared, with a value you saw on the site: the first request should be the
  site's own filtered or sorted address, and the rows should match that page;
- a read that goes past the first page, compared with the total the site shows;
- the joins a question would naturally need between this table and its neighbours (a listing and its records'
  own pages, a record and the records that belong to it).

And for every write: {write_note}

Write the statements as a model would that has read only your table descriptions. When such a statement fails or
returns the wrong rows, the config is at fault: fix the config, not the statement. A statement that needs a model
(a semantic function) cannot run in `run_sql.py`.

## Browsing the site yourself

Use Python in the shell: `requests` (the proxy settings are in the environment) or Playwright with headless
Chromium (`from playwright.sync_api import sync_playwright`), {browse_note}

## Deliverables (all under /work)

- `table_specs/{site}_config.json`: the table config.
- `notes/site_map.md` and whatever else you record under `notes/`: what you found on the site, your design
  decisions, and what you checked.
- `PROGRESS.md`: kept current (see "Rounds").
- `DONE`: when the config covers your survey and its parts are checked, write `/work/DONE` with a short summary:
  what the config covers (tables and writes), what you checked with `run_sql.py` and what you could not check, and the
  gaps you know of.

## Rounds

The session runs in one or more rounds. Each round starts with a fresh context and no memory of earlier rounds, so
keep `/work/PROGRESS.md` current as you go: what exists, what you checked, what you are doing now, and what to do
next. Read it first at the start of every round after the first.

A round lasts about {round_hours} hours at most. When its time is up, you get a message asking you to wrap up within
{wrapup_minutes} minutes: start no new work, finish the step you are on, bring PROGRESS.md up to date and end your
turn. Ending your turn at any other time does not pause anything or wait for anything. Each round's prompt says when
the round ends. Otherwise the session ends when its time runs out, and the config is taken as it stands then: keep
`table_specs/{site}_config.json` loading at all times.
