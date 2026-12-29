# A task failed twice: decide why, and improve the table config so that tasks like it succeed

You are working alone and unattended; nobody will answer questions. This is one call in a long series: each call
starts with a fresh context and no memory of earlier calls. What carries over is `/work/notes/` (yours: read it
first, keep it current) and the config itself.

## The situation

SQLAct (the engine, read-only at `/engine`) serves a stream of natural-language tasks about **{site_url}**, a
website you can browse{browse_as}. A language model writes SQL over the virtual tables that a **table config**
declares, and the config's bindings and scripts read and write the live site. The config is
`/work/table_specs/{site}_config.json`. Tasks arrive one after another; each is attempted once on the config as it
stands.

The task in `/work/failure/` was attempted twice on the config as it stands, and the grader marked both attempts as
failed. (A task that passes on its second attempt is not sent to you: the model that writes the SQL does not behave
the same way on every run, and one failed run says little about the config.) Your job is to decide why, and to
improve the config whenever a better config would have led to success: because it lacks something, or because what
it has is not direct enough for a model to use correctly.

The config is the model's whole picture of the site. Different language models will use it, some weaker than the one
that just failed, and each reads only the tables' descriptions (the logical view). A config is good when most models
that read it write the right statement on the first try, not merely when a right statement exists.

## What you have

- `/work/failure/task.json`: the task as the user gave it (`intent`), the page it starts on, and `ground_truth`,
  the check the grader applied: the expected answer (`reference_answers`), the page the browser must end on
  (`reference_url`), or the pages and contents that must show after an action (`program_html`).
- `/work/failure/attempt/` and `/work/failure/repeat/`: what SQLAct did in the first and in the second attempt.
  `task.log` (the SQL the model wrote, what the bindings fetched, the
  outcome of each turn, the answer), `execution_trace.jsonl` (every request and read), `agent_outcome.json` (status,
  error, the last result's rows) and `result.json` (the answer, the final page, how each check came out).
- `/work/table_specs/{site}_config.json`: the current config. `/engine/config_template.json` is its
  format and its authoring rules (`_discipline`, `_script_contracts`).
- `/engine` (read-only): the engine's source (start with `sqlact/sql/config_loader.py`, `sqlact/sql/catalog.py`,
  `sqlact/sql/compiler.py`, `sqlact/sql/endpoint_executor.py`, `sqlact/sql/read_acquisition.py`,
  `sqlact/sql/table_scripts.py`, `sqlact/sql/mutation.py`; what the model is shown of the config: `sqlact/prompt.py`
  and `logical_view` in `sqlact/sql/catalog.py`).
- `/engine/run_sql.py`: runs SQL of yours through the engine against the config, with no language model.
- `/engine/run_task.py`: runs the failed task again, with the agent model, on the config as it stands now, and
  tells you whether the grader's check passed (see "Checking a change"). The run is carried out outside this
  sandbox: there is no agent model here.
- `/work/notes/`: what earlier calls recorded about the site and the config (for example `site_map.md`, the pages
  and actions of the site and which table models each; `refinements.md`, one entry per call).
- The site at {site_url} is the only network destination you can reach, besides your own model.

## Step 1: the verdict

Read the task, the ground truth and both attempts, look at the site, and find the step where each attempt went
wrong. When the two attempts went wrong at different steps, the model is unsteady on this task, and that is rarely
the config's doing. Then ask what the config had to do with the wrong step, and choose one:

- **`spec_gap`**: the config lacks or misstates something. It does not model something of the site that the task
  needs (a page, a field, a filter or sort order, an action), a binding or script reads or writes the wrong thing,
  or a fact about the site that the task depends on is missing or stated wrongly.
- **`spec_indirect`**: the config holds what the task needs, but its form did not lead the model there. Look at the
  wrong step and at the text the model had in front of it: what made the wrong step look right, or kept the right
  step out of sight? The usual forms:
  - a table or column whose name or description suggests it does more, less or something other than it does;
  - one action of the site spread over several tables or statements, with nothing at the place where a model
    starts that says what completes it;
  - a fact the task depends on that is stated only where a model has no reason to look for this task (in a general
    note, on another table), and not on the table or column it is about;
  - a description that allows two readings, or that leaves open which values a column can hold, so the model
    matches a word of the task to the nearest value it was shown;
  - two tables, columns or filters that reach similar data with nothing that tells a model when each applies;
  - a read that is correct but costs far more requests than the site requires, because the config does not declare
    the filter, the sort order or the end of the listing that the site offers.
- **`agent_fault`**: the config is direct about everything the task needs, and the model still went wrong in a way
  that no form of the config would prevent (it miscounted, dropped part of what it had read, contradicted a
  description it was plainly given, worded the answer differently from what was asked). Change nothing.
- **`infeasible`**: the task cannot be done on this site as it is (what it asks about does not exist, the site
  offers no such action), or the expected result cannot be reached from what the site shows. Change nothing.

That a correct statement can be written is not enough to rule the config out. Ask instead: would most models,
reading only the logical view, have written it? Read `/work/notes/refinements.md` before you decide: when the same
kind of failure has come up before on the same table, the config is leading models there, whatever the earlier call
concluded. Be equally honest in the other direction: a model's slip that no config prevents is not the config's.

## Step 2 (for `spec_gap` and `spec_indirect`): improve the config, broadly

Do not just fit this task. The failure shows where the config's model of the site is incomplete or hard to use: use
it to find what else of that kind is wrong.

- For a gap: look at the part of the site the task touched and at `/work/notes/site_map.md` (write it if it does
  not exist yet, and keep it current), and add what is missing there: tables, columns, filters and sort orders,
  pagination, actions, and facts about how the site computes, labels and orders things.
- For an indirect form: change the form of the schema, so that the right statement is the natural one to write. You
  may rename, merge or split tables and columns, shape a write so that one statement does the whole action, declare
  the values a column can hold in the schema itself (a CHECK), not only in a description, and declare the filters
  and sort orders that make the cheap read the natural one.
  Describe what you changed in its descriptions. Then look for the same weakness in the rest of the config and fix
  it there too.

One call may change several tables. Fix what you find wrong on the way.

Rules for every change:

- **Facts only.** Every statement in the config (a table, a column, a filter, a note) must be a fact about the site
  that can be checked on the site, or a fact about the engine that can be checked in `/engine`. Making the config
  more direct means giving its facts a form in the schema that is hard to miss. It never means advice: no readings
  of what a user probably means, no rules for how an answer should be worded or formatted, no example questions,
  no "when asked X, do Y".
- **Only what the website shows or does.** A table is a page or a listing of the site, a column is a field the site
  shows there (or the address or key that reaches it), the values a column can hold are the ones this site shows, a
  filter or sort order is one the site offers, and a write is an action of the site, which may run through to the
  action's end (a reorder through its checkout). Do not add a table or a column whose values the site does not
  show: a value computed from other columns, a table that filters, joins or ranks for one kind of question.
  Computing is the job of the SQL that the model writes. State nothing that you know of the platform in general but
  cannot see on this site.
- **The ground truth is for judging the failure, not for the config.** Never write the expected answer, or anything
  you know only from it, into the config, and add no rule made for this task. A fact about the site stays a fact
  when it happens to match the answer; a value that is in the config only because the answer needed it is not one.
  When a description needs an example value, take one that the failed task does not ask about.
- **Shape it for any model.** Do not add text that only counters a habit of the model that failed. A change is good
  when a model that never saw this task would use the changed part correctly.
- **Do not overfit to this one task.** You decide what to change, and how much. Make a change when you see a real
  gap between the config and the website for this type of task, and when the change is general to a group or type
  of tasks, not to this one task alone. When the failure looks more like run-to-run variance, or like the model
  misreading a part of the config that is correct about the website, change sparingly and with care. An improvement
  may make clear what is unclear, but do not fit the config to one model or one task.
- **Change the schema, not the wording.** A change must alter what the config declares (a table, a column, the
  values a column can hold, a filter or sort order, a write, a binding or a script), or correct a statement that is
  wrong about the site, or add a fact about the site that the config states nowhere. Rewording, moving or repeating
  a statement that is already correct is not a change on its own. So when the config is correct and the model still
  went wrong, do not stop at the wording and do not give up either: look for a form of the schema that would make
  the right statement the natural one, and make that change. Only when there is none is the verdict `agent_fault`.
  The stream checks this too: a change that alters only descriptions and notes is discarded unless the verdict is
  `spec_gap`.
- **Lose nothing a task could need.** Other tasks rely on what is there. When you rename, merge or split, every
  fact and every column, filter and write that the old form carried must still have a home, unless it was wrong on
  the site. When a table is itself what misleads, you may fold it into another table or remove it, as long as
  everything of the site that it reached can still be read and done through the config. A config that no longer
  loads is discarded, and the old one stays.
- The model applies a rule it reads in the notes to every task the rule seems to fit: keep notes to what the site
  does consistently, and say where it applies.

## Checking a change

The config must load:

`cd /work && python3 -c "import sys; sys.path.insert(0, '/engine'); from sqlact.sql.config_loader import load_exploration_config; load_exploration_config('table_specs/{site}_config.json')"`

Run SQL of your own through the engine, without a model:

```
cd /work
python3 /engine/run_sql.py --exploration-config table_specs/{site}_config.json --site {site} \
  "SELECT * FROM <table> LIMIT 5"
```

It prints the result's first rows, what the engine did on the site (requests, pages, rows, how each read ended)
and any error. {auth_note} Check every table, column and filter you add or change against what the site's page
shows, and write the statements as a model would that has read only the table descriptions.

Then run the failed task again on your changed config:

```
cd /work
python3 /engine/run_task.py
```

It attempts the task with the agent model exactly as the stream does, on the config file as it is when you give the
command, and on a clean site: the site is first returned to its original state when the first attempt, an earlier
run or a write with `run_sql.py` changed it. It prints whether the run passed the grader's check, the answer and the page the
browser ended on, and leaves the new attempt in `/work/failure/rerun_NN/` (the same files as
`/work/failure/attempt/`). A run usually takes one to three minutes and can take up to twenty: give the command a
timeout of 10 minutes, and when it reports that the run is still going, give the same command again (it waits for
that run and starts no new one). Do not use the site while a run is going, with `run_sql.py` or by browsing: one job
may use the site at a time. A config that does not load is not run, and that does not count as a run.

You have {task_runs} runs in this call. Use them like this:

- Run it after a change, not before: the two attempts already show what the old config leads to.
- Read the statement the model wrote, not only the outcome. The run confirms your change when the model took the
  path the change was meant to open and the task succeeded. A success by another path says nothing about your
  change, and one run of a model is one sample.
- When the run fails, your change did not take effect. Find the wrong step again, and look at what the model still
  had in front of it when it took that step. Then try a different form, not more text on the same one: another
  arrangement of the tables, another shape for the write, another place for the fact. Your runs are for this.
- You judge when to stop. Stop when a run succeeds by the path your change opened, or when you are convinced that
  the wrong step that remains is one no form of the config prevents. Say in the verdict which of the two it was.
- **A change is kept only when the task then succeeds.** When no run of yours succeeds by the path your change
  opened, put the config back exactly as it was (`/work/failure/config_before.json`), give the verdict
  `agent_fault`, and record in the notes what you tried. The stream also checks this: a changed config without a
  passing run of yours is discarded. The passing run must be on the config exactly as you leave it: after your last
  edit, however small, run the task once more.
- Every change must satisfy the rules above whether or not it makes this task pass. A change that passes the task
  but breaks a rule is removed.

**Do not change the site yourself.** The stream continues on it after this call: browse and read only, and submit
no form. `run_task.py` takes care of the site's state around its own runs. The one other exception is a write you
added or repaired: you may run it once with `run_sql.py --write` on a record you can spare, and undo it
where the site lets you. Resetting the site takes time, so do this only when the change is a write.

## Browsing the site yourself

Use Python in the shell: `requests` (the proxy settings are in the environment) or Playwright with headless
Chromium (`from playwright.sync_api import sync_playwright`), {browse_note}

## What to leave behind

1. `/work/notes/`: keep `site_map.md` current, and add an entry to `refinements.md` for this call (the task in a
   few words, the step where the attempt went wrong, the verdict, what you changed and what you checked, how the
   reruns came out, what you saw is still missing or indirect but did not get to). Write the entry for an
   `agent_fault` too: a later call needs it to see a failure that repeats.
2. For `spec_gap` and `spec_indirect`: the improved `/work/table_specs/{site}_config.json`, loading.
3. Last of all, `/work/verdict.json`:

```json
{{
  "verdict": "spec_gap | spec_indirect | agent_fault | infeasible",
  "reason": "<two or three sentences: the step where the attempt went wrong, what the config had to do with it, and how you know>",
  "changes": [
    {{"kind": "table_added | column_added | filter_added | write_added | binding_fixed | script_fixed | note_added | note_fixed | table_reshaped | description_reworded | fact_moved",
      "table": "<table>", "detail": "<what, in a few words>", "needed_by_this_task": true}}
  ],
  "checked": "<what you ran or looked at to check the changes>",
  "reruns": "<for each run of the task: did it succeed, and did the model take the path the change opened>",
  "still_missing": "<what you noticed the config still lacks or states indirectly, if anything>"
}}
```

`changes` is empty for `agent_fault` and `infeasible`. Then end your turn: the call is over when `verdict.json`
exists. The prompt says how much time the call has; when you are told the time is up, finish the step you are on,
make sure the config loads, write `verdict.json` and end your turn.
