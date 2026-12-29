# Build a table config for one website in {hours} hours

You are working alone and unattended; nobody will answer questions. The session ends {hours} hours after it started,
and the config is taken as it stands then. That is enough time for a complete, tested config if you follow the plan
below and its clock, and hand the independent pieces to subagents from the first minute. Keep
`table_specs/{site}_config.json` loading at all times once it exists.

## The goal

SQLAct (the engine, read-only at `/engine`) serves natural-language tasks about a website. A language model writes
SQL over virtual tables that a **table config** declares, and the config's bindings and scripts read and write the
live site. Your job is to write that config for **{site_url}**, a website you can browse{browse_as}.

The config will later serve many tasks that you will not see, written by people who did not see your work, and
several different language models will write the SQL, some weaker than the one you test with. The tasks can ask for
anything a user of this site could ask an assistant to do: questions about the site's content and about the user's
own records, pages to open (a listing searched, filtered or sorted as asked), and every action the site offers the
user. A task starts with the browser on some page of the site, not always the home page, and may speak about that
page ("the products on this page", "this thread"); the model is told the page's address. So model the whole site,
not its most prominent parts: a page or an action you leave out is a task that cannot be done.

The model sees only the config's logical view: the table and column names and their descriptions and notes, never a
binding or a script (`python3 /engine/view.py table_specs/{site}_config.json` prints exactly what it sees). The
config is the model's whole picture of the site. It is good when most models that read it write the right statement
on the first try, not merely when a right statement exists.

## What may go into the config

Every statement in the config (a table, a column, a filter, a note) must be a fact about the site that can be checked
on the site, or a fact about the engine that can be checked in `/engine`. Making the config direct means arranging and
wording facts so that they are hard to miss. It never means advice: no readings of what a user probably means by a
request, no rules for how an answer should be worded or formatted, no example questions, no "when asked X, do Y", and
nothing that is in the config only because one of your own test tasks needed it. The model applies whatever it reads
in the notes to every task that seems to fit, so keep notes to what the site does consistently, and say where it
applies.

## What you have

- `/engine/config_template.json`: the config format and its authoring rules. Read all of it first; its
  `_discipline` and `_script_contracts` sections are the rules your config must follow.
- `/engine/reference_specs/`: complete table configs of **other** websites ({reference_list}), written by hand and in
  use. They show the format at work: how a site is cut into tables, what descriptions and notes say, how read
  bindings declare filters, sort orders and pagination, how write scripts confirm their effect. Read one of them in
  full early (`reddit_config.json` when it is there: reads, searches and form writes in a moderate size) and consult
  the others when you need a pattern. Nothing in them is about this website: take their form, not their content.
- `/engine` (read-only): the engine's source. The reference configs answer most questions about the format faster
  than the source does; read the source to settle a specific question (`sqlact/sql/config_loader.py`,
  `sqlact/sql/catalog.py`, `sqlact/sql/compiler.py`, `sqlact/sql/endpoint_executor.py`,
  `sqlact/sql/read_acquisition.py`, `sqlact/sql/table_scripts.py`, `sqlact/sql/mutation.py`; what the model is shown:
  `sqlact/prompt.py`).
- `/engine/run_sql.py`: runs SQL of yours through the engine against your config, with no language model.
- `/engine/run.py` with the profile {profile_list}: runs the agent on task files of yours. `/engine/report.py`
  summarizes such a run.
- `/engine/profile.py`: reads every table of your config once, with no language model, and reports the columns whose
  values look wrong (a text the site cut short, a number that is empty for nearly every record, two columns alike).
  You run it in step 5; `--help` explains its flags.
- Subagents (your subagent tool). They share this sandbox, the site and the clock. Give each a precise brief, the files
  it needs and a time by which it must be done.
- `/work` (yours, read-write): everything you produce goes here.
- The site at {site_url} and the model APIs are the only network destinations you can reach.

## The plan and its clock

Times are minutes since the session started; `/work/clock` holds the start (`cat /work/clock`, then `date -u`). The
launcher also tells you the time at a few points. When a step runs late, cut its scope and move on: the test rounds
and the final checks must happen, and an untested table is worth much less than a tested one. When a step is done
early, the time gained goes to more test rounds (step 4): step 5 begins at about minute {t_batch2}, not before, and
the session ends at minute {t_end}, not when the planned steps have each been done once. A session that ends early
has left out tests and fixes it had time for.

**What a step costs.** The session also has a token allowance. The launcher tells you when half and when three
quarters of it are used; when it is used up you are asked to wrap up, whatever the clock says. Each step an agent
takes (one command, one file read) re-reads everything that agent has seen so far. So an agent's cost grows with the
square of its length: one subagent that runs 120 steps costs about as much as six that run 40 steps each, and your
own steps cost most, because your history is the longest. Work accordingly:

- Give a subagent one narrow job that fits in about 40 steps (one part of the site to survey, one group of an
  audit's checks on about fifteen tables, ten tasks to write, the five most serious findings of one audit file to
  fix), and the file it writes to as it goes. Divide a large job among several subagents instead of giving it to
  one. Say in every brief: after about 50 steps, write what is done and what is left to your file and end. Start
  another subagent for what is left when it still matters.
- Keep long output out of every history, yours first. Send a command's output to a file and print the few lines you
  need (a count, the rows that differ, the first error); search a config, a view, a log or a page, do not print it.
- Do in one command what belongs together (build, load and run a statement; start a run and wait for its summary). Do not
  look at a run or at a subagent every minute: each look is a step on your whole history.
- A subagent's answer to you is a few lines and the path of its file.

**Step 1, survey (to about minute {t_survey}).** In your first minutes, before any long reading, start two to four
subagents that each survey one part of the site ({survey_places}). Each writes `notes/site_map_<part>.md`: every
page type with its address pattern, the records and fields it shows (those behind its menus, dropdowns, tabs and
copy buttons included, and the selectors that change what it lists), its filters, sort orders, search and pagination
with the address parameters they use, each address copied from the browser after using the control; every form or action available to the {survey_user} with its fields, the
request it sends and the page that shows its result. Nothing a user can do is out of scope, however complex its form
is.

Each surveyor also writes `notes/controls_<part>.tsv`: one line for every control of every page type of its part,
with four fields separated by tabs: the page; the kind of control (filter, column, sort order, page size, tab,
section of a form, button or menu action, parameter of a report); its label as the site shows it; and what using it
does (the address it leaves in the address bar, or that the address stays the same and the page keeps the choice,
or the request it sends). A control counts whether or not it is in view when the page opens: the surveyor opens
every panel, menu and chooser of the page (the panel of filters, the list of columns that can be switched on, a
"more" menu, each tab, each folded section of a form) and lists what is in them, one line each. For every listing it
also writes how many records the listing holds.

While they work, read the template and one reference config. Then merge their findings into `notes/site_map.md`, and
put their control files together as `notes/controls.tsv`, the listings that hold the most records first.

**Step 2, first complete config (to about minute {t_spec}).** Model everything in the site map. Records become
tables and columns; a listing's filters, sort orders, search and pagination become parameters of its read binding; a
record's own page supplies the fields only it shows; forms and actions become writes. Records are reached by what
they are (a category's products, a user's posts, the results of a search for some words), read to the end where
the listing is a set. Beside that, what one page shows must be readable for exactly that page's address: for a
listing, a table that takes the given address (with its page number, page size, view and filters) and returns that
page's rows in the order shown. Two tables that reach the same records hold the same columns with the same
meaning: a value that only one of them returns, or returns shortened (the first of several names), sends the model
to the wrong one. A table is entered by what a task gives: the name, the path or the address of the record or of
its parent as the site shows it, never only a number that the site uses internally and a user never sees (see
"Entered by what the user gives"). Name tables and columns as the site names things, and
describe each by what the site shows there. Every table name starts with `{prefix}` (for example
`{prefix}orders`; columns take no prefix): for tasks that span websites this config is loaded together with other
websites' configs, and a table name may not repeat among them. You may have subagents draft the tables of separate parts into separate
files (never two writers on the config file) and merge them yourself. Check every table with `run_sql.py` as you build
it: a binding or a script that was never run against the site is a guess. Record how the site computes, labels and
orders things in the notes, after verifying it on the site.

**What a write that creates something does with the values a statement leaves out.** For every operation that
creates a record: open the site's own form for it in a browser, fill in only the fields the form requires, submit
it, and look at the record it made. Whatever the form filled in by itself (an option it had selected, a date it had
entered, a box it had ticked, the address it made from the name) is what your write produces when the statement
does not give that value, and the operation's sentence names each such default. An invented example: the form for
a new calendar event has "remind me 10 minutes before" selected and "visible to everyone" ticked; an INSERT that
gives only the title and the time creates an event with that reminder and that visibility, and the sentence says
so. Do this when you write the operation, not when a test fails on it.

**The controls list says when the config is complete.** As you build, add two fields to each line of
`notes/controls.tsv`: the table and the column, parameter or write of the config that carries the control, and `ok`
once a statement run with `run_sql.py` has used it and its result agreed with the site (for a filter: as many rows as the site
counts when the filter is set by hand). A line without `ok` is unfinished work, not a gap to write down, and
`grep -vc 'ok$' notes/controls.tsv` counts them. Close the lines of the listings that hold the most records first,
all of them, before the small parts of the site get more than a plain table: those listings are what most requests
are about, and each of their controls is something a user will ask for in words. What each kind of control needs:

- *A filter, a sort order or a column of a listing*, also one that is switched off or folded away when the page
  opens: a column of the listing's table whose condition is passed to the site's own filter. Where the site filters
  by a code and shows a label, the column's description lists the codes with their labels.
- *A listing as its page shows it*: the rows of one page in the order shown, each with its position. The order among
  records that have the same value of the sort column is the site's own, and no statement can rebuild it from the
  column. So count, for each sort order, the rows that share their value with another row (`GROUP BY` the sort
  column): where they are many, the position is read from the site's page, for each filter and each page size the
  page offers, because the site can order equal records differently under each filter.
  State this where the model reads first: the description of the sort column says how many of the listing's
  records share their value with another record, and which column holds their position in the site's own order.
- *A page in a chosen state* (a listing with a filter set, a summary page for a chosen period): the page itself can
  be opened in that state, not only its rows read. Where the site writes the state into the address, the address is
  a column value (see "Pages a task ends on"). Where the address stays the same and the site keeps the choice, a
  write sets the choice as the page's own control does and leaves the browser on the page.
- *A button, a menu action or a section of a form*: a write. A section that creates or changes records of another
  kind than the form's own (the members of a group, the lines of a document, the choices of a poll) is a table of
  those records, with its own read and its own writes, not a field of the parent record.

As soon as the site map exists (do not wait for the config), start the **task writers** for the first batch: two to
four subagents that work from the site alone and do not read your config. Together they write about {batch_tasks}
tasks into `task_configs/heldout/`, about three quarters questions and pages, one quarter actions (see "Task
files" and "What a batch should contain"). They find every expected answer by browsing the site themselves. Ask
them to put most of their questions to two different records, as two tasks made from one template (see "Every
binding gets tasks").

**Step 3, first test round (to about minute {t_batch1}).** Run the batch on the config as it stands (see "Running
the agent on your tasks"), read the report, and record the first-attempt score in `PROGRESS.md`. For every failure
find the step where the attempt went wrong, decide what the config had to do with it (see "Judging a failure"), and
fix the config broadly: a failure shows a weak place, so fix that kind of weakness wherever the config has it. Look
also at passes that took many turns or many requests: the config made them hard. Rerun the tasks you fixed and a
few that passed. While you work on the fixes, a second set of task writers prepares the next batch: give them the
logical view (`view.py`) and the site map, and ask for tasks aimed at what the first batch did not cover, at parts of
the site that have tables but no test yet, and at holes they can see between the site and the logical view. Run
`coverage.py` after the first batch and give them its open lines too (see "Every binding gets tasks").

**The auditors (from the start of step 3).** Your tasks test what their writers thought of; the auditors test what
the config claims. When the first complete config exists, start auditors that work beside the test rounds and never
see your tasks. Each auditor takes one part of the site, as the survey was divided, and one of the three groups of
checks below (the reads, the pages, the writes), on about fifteen tables at most. Give each the config, the site map,
`run_sql.py` and a browser, and have it check its tables against the site one by one, writing
`notes/audit_<part>_<group>.md` as it goes, the most serious findings first. Each auditor also gets the lines of
`notes/controls.tsv` for its tables: a line marked `ok` whose control the config does not really carry (the
statement returns another number of rows than the site counts), and a control of a page that the list does not
have, are findings.

The reads, with `run_sql.py` beside the pages:

- every column on every kind of page the table reads (each kind of listing, a search result, a user's page, a
  record with and without the optional parts): does the read return the value the page shows? `run_sql.py` names the
  columns that came back empty or the same in every row. A table that returns no rows for a record whose page shows
  some is a finding, however the page builds that part;
- each field that holds several values for one record and that the site can filter by (labels, tags, categories,
  people): does a condition on ONE value, written as a model would write it, reach the site's own filter, on the
  largest listing? A statement that must read the whole listing to test that field is a finding;
- completeness: on the largest case of each table that it can find on the site, does a full read return as many
  rows as the site counts?
- cost: the statements a question would most naturally lead to (a search for several words with a further
  condition, a whole large category, a count, a first or last by some order), on the largest case: how many requests,
  how many seconds?
- going from one table's rows to another's: wherever a page shows a record that another table also reads (the
  lines of an order and the catalog's records, a comment and its post, a record and its author), take ten real rows
  of the first and, in one statement, look each of them up in the second by what the first shows of it (its full
  name as written there, however long; its code; its address), once also with the name as a search's only text and
  no LIMIT, and ask for something only the second holds: how many requests, how many seconds, and does every row
  come back? A property that the site shows for a record (the group, category or project it belongs to) and that
  no table returns for the record's own name, code or address is a finding;
- each declared order and each declared filter: exactly true over several pages of real data?
- each order and each filter that the site's own menu offers on a listing, the default one included: can one
  statement read the listing in that order to its end, the table's read following the pages itself? A table that
  returns one page for that page's address, with the address of the next page in a column, does not do that: the
  pages must then be chained read by read, and a question about more than a page or two of the listing does not
  survive it. An order or filter of the site that only such a table reaches is a finding;
- each statement of the notes about how the site computes, counts, labels or orders something: true on a second
  example chosen by the auditor?
- the same record through every table that shows it: the same values?

The pages, in a browser:

- each address the config gives (in columns and in navigation notes): character for character the one in the
  page's own link or the one its control leads to? For a listing, use each filter, each sort order and the search
  of the page in a browser, as a user does, and read the address bar after each: that address, the same path (a
  slash at its end included) and the same parameter names, is the one the config gives for the listing narrowed or
  ordered that way, and no other address that loads the same list stands anywhere in the config. A listing that the
  site narrows by a value (a label, a category, an author, a state) whose address no column returns for that value
  is a finding;
- every value a page shows that no column holds: open each kind of page in a browser as the {survey_user} and go
  through all it shows, including what a menu, a dropdown, a tab, or a "copy" or "show" control of the page reveals
  (an address or a command to copy, a token or key of the account, the people and numbers in a side panel or under
  a chart), and each selector that changes what the page lists (a branch, a version, a period). A value or a
  selector that no table returns is a finding;
- every action a page offers that no write carries out: go through each page's buttons, menus and forms in a
  browser, each tab or choice of a form included (a new record started empty, from a template the site offers, as
  a copy or an import) and each field of each form. An action, a choice or a field with no write is a finding;
- names as users give them: for each kind of record that a read or a write takes by name (a person, a project, a
  branch, a category, a file), try a part of a real name, a first name alone, and the name in other letter case.
  A record that a user would recognise from it and that no statement finds is a finding;
- pages of the site whose content no table can read for that page's own address.

The writes:

- each write, carried out once with values as a user would type them (an address without its "http://", a name
  with spaces, a date in the form the page's field takes) and then looked at in a browser: does the page show what
  was typed, character for character, and does the site now hold what the table's name and
  the operation promise a user (a table named for a result that the control only prepares, such as a button that
  fills a cart under a name that says ordered, is a finding: the write belongs to the table whose rows it changes)?
  Is the browser left at the address the site itself leads to after the action, character for character, and not
  at another address of the same record that the script went to?
- each write that creates a record, with only the fields a user would name: is the new record what the page's own
  form creates when the other fields are left alone? Then the write a user would give next on the new record (the
  first item put into a new container, a member added to a new group), in the same run, from what the first
  statement returned or the user named;
- each write once with a value the site refuses (a record that already exists, a value the field does not accept):
  does the statement end as a rejection that carries the site's own message, and name the existing record where
  there is one? A refusal that ends as an unknown outcome or as a failed check is a finding: it ends the task.

Fix what they report as the reports come in, with the same care as a failed task, and have each fix rechecked: by
its auditor if it is still at work, else by a new subagent that is given the finding and the fix. A finding about cost or about a wrong value is never left as a known gap.

**Step 4, second test round (to about minute {t_batch2}).** The same with the fresh batch: run it once on the
unchanged config, record the first-attempt score, fix, rerun. Move tested batches to `task_configs/mytasks/`. Until
minute {t_batch2}, keep running further batches the same way, each from fresh writers, however early the first two
were done: the number of batches is not fixed. Run `coverage.py` after each batch: every batch after the first
is aimed at its open lines, the bindings of the site's main records first. A batch that passes almost entirely on its
first attempt has taught you little: ask the next writers for harder tasks of the kinds in "What a batch should
contain" (answers computed over many records or pages, positions and ranks in the site's own listings, conditions
that combine several fields, actions with many fields or steps), on the parts of the site that have had no failing
test yet.

**Step 5, finish (to minute {t_end}).** Rerun all your tasks once on the final config (the ones that only read the
site in parallel) and fix what a late change broke. Run
`python3 /engine/coverage.py table_specs/{site}_config.json --out notes/coverage.tsv`: it lists the bindings that
still lack tasks (see "Every binding gets tasks"). Have the tasks they lack written and run now (ask for a reset
afterwards if a write left something behind); the only bindings that may stay open are those in
`notes/coverage_exempt.tsv`, named in `DONE` with their reasons.
At the start of this step, run the value profile in the background (it takes several minutes):
`cd /work && python3 /engine/profile.py table_specs/{site}_config.json --site {site} --out notes/profile > notes/profile.txt 2>&1 &`
A test task looks at the few values it asks for; the profile looks down every column. Close each flag of the
listings that hold the most records, then the others as time allows. SHORTENED (the listing gives a text cut short):
return the whole value where the site gives it for a whole listing; otherwise the listing keeps the cut value under
a name that says it is a preview, with no filter bound to it, the table that reads one record returns the whole
text, and the site's own search of the whole text is reached through an entry key that takes the words searched
for. ZERO, RARE and EMPTY: open two records' pages; when the page shows a value, the read is wrong and is repaired;
when the site really has no value there for nearly all records, remove the column or rename it to what it holds
("A name is read before its description"). SAME AS: one binding reads the other's field and is repaired, or one of
the two columns goes. Then count the open lines of `notes/controls.tsv` again and close what you can, from the top.
Have a subagent that has not seen your tasks read the logical
view and list every sentence that is not a checkable fact about the site or the engine (advice, a reading of a
request, an answer format, an example question, a value that only a test task needed); remove what it rightly
flags. Read the last state of each audit file: a finding still open there is fixed and rechecked now, not listed as a gap.
Minutes and tokens that are left go to these open findings, in this order: a wrong value or a wrong order; a way
the site offers to create one of its main records (each tab or choice of the form) that no write carries out; a
value of the signed-in account's own pages that no table returns; then the rest. `DONE` names as gaps only what
was still open when the clock or the token allowance ended.
If all of this is done with more than twenty minutes left before minute {t_end}, do not end the session: run one
more batch as in step 4, on the parts of the site with the fewest tests, and repeat this step after it.
Make sure the config loads, bring `PROGRESS.md` up to date, and write `/work/DONE` (see "Deliverables").

## What a batch should contain

Tasks that a user of this site might really give an assistant, in the words users use, not a list of easy lookups.
Vary:

- **what is checked**: exact values; answers that name several items; free-text answers that a model judges; tasks
  that must end on the right page, such as a listing searched, filtered or sorted as asked; actions that change the
  site, checked on the page that shows their completed result;
- **difficulty**: single lookups, but also tasks that combine several pages or records, count, sum, compare or rank
  them, and actions with several steps or form fields;
- **phrasing**: the different ways users word the same need, including vague or informal wording;
- **outcome**: some tasks whose honest answer is that the thing does not exist or cannot be done (expected answer
  "N/A");
- **how far an action goes**: most actions are carried out to their completed result ("buy", "send", "change");
  some ask to prepare something without committing it (a message drafted in a form and left unsent), checked on the
  page the browser ends on (`"url": "last"`);
- **starting point**: most tasks start on the home page; some start on an inner page (`start_url`: a listing with a
  page number, a page size, a view or a filter in its address, or one record's page) and ask about what that page
  shows.

Tell the task writers to cover every part of the site map between them, to write each expected answer from what the
site shows and never from the agent's output, and to note for each task the page where they found the answer
(`string_note`). For a task that must end on a page, the expected address is the one a user reaches through the
site's own controls (the search box, a filter, a sorter, a menu), taken from a browser after using them on the
listing's own page, and the task's `string_note` names the controls used. An expected address that a task writer
put together from parameter names is worse than no task: it passes against a config that made the same guess, and
the wrong address is then never found. Before the first batch runs, open one page-ending task per listing yourself
and compare its expected address with what the listing's controls write. A task with a wrong expected answer costs
you more time than it gives: ask for fewer, verified tasks rather than many guessed ones.

## Every binding gets tasks

A binding that no task has used is a guess, and one that worked on a single record may work on that record only.
`cd /work && python3 /engine/coverage.py table_specs/{site}_config.json --out notes/coverage.tsv` reads the runs of
your tasks and lists every binding of the config with the passed tasks that used it. A binding is the read of a
table, each filter a table declares for the site, and each write operation. It is covered when:

- **one question was put to two different records**: two tasks made from the same template (the same
  `intent_template` and `intent_template_id`, a different `instantiation_dict`), both passed, both used the
  binding. The second record is chosen for its difference from the first, as far as the site has such records: for
  a read, the largest record of its kind (one whose list runs over several pages), or one that belongs to another
  user or is in another state; for a write, a target that holds nothing yet, and a name or a text with capitals,
  spaces, punctuation marks and letters outside ASCII. Where the site has only one record of the kind (the
  signed-in account's own settings), the two tasks differ in the values they ask about or set;
- **a task of another difficulty used it too**: a passed task from another template that asks more of the binding
  (a condition on several fields, a count, a sum, a comparison or a rank over many records, a combination with
  another table, an action with several steps);
- **for an operation that creates a record, one task gives only the required values** and is marked
  `"only_required": true` in its file: its check looks also at what the site's own form fills in when a user leaves
  the other fields alone (see step 2), taken from a record made through the form.

One task counts for every binding its run used: a task that filters a listing, orders it and then changes one of
its records counts for four. The tool reads what a run did from its trace (a read that returned rows, a write the
site confirmed, a request that carried the filter's parameter), and a task that failed counts for nothing.

A binding that cannot be covered on this site (a write that would end the login, a table whose listing is empty on
this site) goes into `notes/coverage_exempt.tsv`, one line with four fields separated by tabs: the kind (read,
filter, insert, update or delete), the table, the filter's parameter or nothing, and the reason. "Rare" and "too
costly" are no reasons. The launcher runs the same tool when `/work/DONE` appears: while bindings are open and time
is left, it sets the `DONE` aside and the session goes on.

## Judging a failure

Read the statement the model wrote (`task.log`), not only the outcome, and look at the site. Then decide:

- **the config lacks or misstates something**: it does not model something of the site that the task needs (a page,
  a field, a filter or sort order, an action), a binding or script reads or writes the wrong thing, or a fact about
  the site that the task depends on is missing or wrong. Add or repair it, and look at the same part of the site for
  what else is missing.
- **the config holds what the task needs, but its form did not lead the model there.** Look at the wrong step and at
  the text the model had in front of it: what made the wrong step look right, or kept the right one out of sight?
  The usual forms: a table or column whose name or description suggests it does more, less or something other than
  it does; one action of the site spread over several tables or statements, with nothing at the place where a model
  starts that says what completes it; a fact stated only where a model has no reason to look for this task; a
  description that allows two readings or leaves open which values a column holds; two tables or filters that reach
  similar data with nothing that tells when each applies; a read that is correct but costs far more requests than
  the site requires, because the config does not declare the filter, the sort order or the end of the listing that
  the site offers. Change the form: rename, merge or split tables and columns, rewrite a description, move a fact to
  the table or column it is about, say what a write does and what it leaves undone, list the values a column can
  hold. Then fix the same weakness elsewhere in the config.
- **the task is at fault**: an ambiguous request, or an expected answer that is wrong or that the site no longer
  matches (your own actions change the site). Fix or drop the task.
- **the model slipped** in a way no form of the config prevents (it miscounted, dropped part of what it read,
  contradicted a description it was plainly given). Change nothing; one run of a model is one sample, so rerun the
  task when you are unsure.

A failure that shows the config saying something inexact about the site (an order the listing follows only roughly, a
count that is sometimes off, a filter that also returns near matches) is always the first kind, however rare the
case looked in your test: correct the statement or the table's form until what the config says is exactly what the
site does. Such a thing is never a "known gap" to write down and leave.

That a correct statement can be written is not enough to rule the config out: ask whether most models, reading only
the logical view, would have written it. When two tasks fail the same way on the same table, the config is leading
models there. Do not add text that only counters a habit of the test model, and never encode the answer to one of
your own tasks. When you rename, merge or split, everything the old form reached must still be reachable.

## Details worth knowing

Each is a fact about the engine that you can check in `/engine`, or a general rule of engineering.

- **Bounded reads.** A read that walks every page of a large listing or search, or runs a model check on every row
  it fetches, is slow, and a task has a time limit. Model the site's own filters, sorting and counters so that a
  question is answered from a few pages, and say in a table's notes which listing shows which per-record values. The
  engine caps the requests one read may make (about 200 for a read script, `sqlact/sql/table_scripts.py`): a read
  that opens every record's page across a large listing runs out of them and fails. Time your reads on large
  categories and broad searches, not only on small ones. For scale: with a mature config for a website, the agent
  typically needs 10 to 30 seconds for a task and seldom more than two minutes. A task that is unusually slow by
  that scale may point to a defect in the config even when it passes: check whether a better config would make it
  efficient. A search that ranks its results and matches any one of the words is not a set to read to
  its end: a few words match a large part of the site, and nobody means the ten-thousandth result. No statement a
  model would naturally write over such a search may read all of it: bind the site's own sort to ORDER BY with
  LIMIT and its own filters to conditions, read in the order of relevance only while rows that satisfy the
  statement's other conditions keep appearing, and state that bound in the table's description, where the model
  sees what a count or an extreme over the search covers. The most common read of all is finding one record by its
  name: it must take a request or two in whichever of the natural forms a model writes it (the name as the search
  text, as a condition on the name column, or both at once). A field that holds several values for one record
  (labels, tags, categories) is tested by a model one value at a time: give the table a column that takes one
  value and passes it to the site's own filter, beside the column that shows them all, because a condition on the
  joined text reaches no filter and reads the whole listing. A read that nothing narrows stops at a bound the
  table's description states; it never runs until the task's time is over.
- **A declared order or filter is a promise.** The engine relies on what a binding declares: with a declared order
  and a LIMIT it stops after the first pages, and it takes the rows a declared filter returns as all the rows that
  can match (it replays the predicate on them, so extra rows do no harm, but a row the site's filter leaves out is
  lost). A declaration that is only roughly true therefore gives wrong answers with no error. Declare an order only on
  the column the listing is really sorted by, checked over several pages of real data: dates of imported or edited
  records often do not follow a listing's order, and equal values are ordered by something else. When the site's
  order is not what the column names suggest (its "newest" record is not the one with the latest date), give the
  table the column the listing does follow and state the fact on the columns a reader would otherwise take for it.
- **A name is read before its description.** The model picks tables and columns by their names and often reads no
  further. A column that holds nothing useful for most records (a counter the site keeps only for recent activity,
  a field most pages leave empty) under a name that promises the usual meaning draws the model away from the
  column that has the data. Leave such a column out, or give it a name that says what it holds.
- **Value types.** The engine writes an answer that is a single number mechanically (`_format_value` in
  `sqlact/agent.py`): a DOUBLE value as the plain number (0, 12.5), a DECIMAL value as its fixed-point text (0.00,
  12.50). Give each column the type that matches how the site shows its values.
- **Pages a task ends on.** A task that asks to see or browse something ends on a page of the site, and its check
  compares the browser's final address with the expected page's path and query parameters. The model ends a task
  on a page by returning that page's address, and it returns reliably only an address it read from a column: asked
  to put one together from a note, it gets a character wrong (a slash, a parameter's name) or answers with the rows
  instead of the page. So every address a user can be sent to is a column value. Each table's rows carry the
  address of their own page. Where the site shows a listing narrowed by a value that a table holds (the items with
  one label, of one category, by one author, of one group), that table's rows also carry the address of the listing
  narrowed to them. For a listing narrowed or ordered by several conditions at once, the listing table's notes give
  the full address pattern, with every parameter the listing's controls write.
  Two addresses that show the same page are different addresses to such a check, and a site often has both: a link
  on another page and the listing's own filter, sort and search controls can write different addresses for the same
  list. The address of a narrowed or ordered listing is the one the listing's own controls leave in the address bar,
  because a user asked for a narrowed list narrows it there: use the controls in a browser and copy the address,
  never compose one from parameters you know. Give that one form in every column and every note, and the other
  form nowhere.
- **Names as users give them.** A task names a record the way people do: a person by a first name or a part of
  the name, a branch, a file or a product by a part of its name, a project by its title. For each kind of record,
  a table finds it from a part of any of its names through the site's own search or the suggestion list of the
  form that takes it. A write that is given a name no record has exactly stops and names the records that come
  close in its message (the model reads that message and writes its next statement from it); it neither guesses
  one nor fails with only "not found".
- **Entered by what the user gives.** A task names a record's parent the way the site shows it (a project by its
  path, a forum by its name, an order by its number), not by an internal number that appears on no page. A table
  whose only key is such a number costs every task a lookup first and a number copied by hand, and the statement
  after a create cannot name the new record at all. Let the binding or the script resolve the shown name, path or
  address itself, keep the internal number as an ordinary column, and make sure that a record just created can be
  written to and read by the key the user gave it.
- **A write sends what the page's own form sends.** Another interface of the site (a programming interface the
  page does not use) accepts, rejects and stores values differently from the form, and the page then shows
  something else than the user typed. Use such an interface for a write only where the page itself uses it.
  A field the statement does not set gets what the form sends when a user leaves it alone, so a new record is
  what the page's own "create" makes by default. A value given as people say it (an address without its
  "https://") is turned into what the field accepts. When the site refuses a write (the record exists already,
  the value is not accepted), the write ends as a rejection with the site's own message, and names the existing
  record: an outcome reported as unknown ends the task with no second try. The check after a write compares with
  what the site then shows, including what the site fills in by itself.
- **A write finishes what the user asked for.** A request names a result (bought, reordered, sent, changed), and a
  model, a weaker one especially, stops at the first write the site confirms. Where the site reaches the result in
  several steps (items into a cart, then a checkout), either let one write carry the action to its end, or say in
  each write's own description what it produces, what it leaves undone and which statement completes it; a note
  elsewhere is not in view at that moment. A table named after the user's word for the action must do what that
  word means to a user. Test every such action with tasks that name only the final result, checked on the page that
  shows the completed result.
- **Unsent forms.** A user can ask to prepare a message or a form without sending it ("draft a message to the
  seller about ..."): the result is then the form filled in and left unsent, with the browser on it. For a form that
  sends something to other people, model both sending and filling in without sending.
- **Actions keep the user signed in.** Tasks run one after another from one saved login, without signing in again
  between them. An action that ends or replaces the user's signed-in session (signing out, changing the password,
  signing in again by another route) leaves every later task signed out. Carry out actions within the session the
  browser has, and check that the login survives them.
- **One statement of a fact.** The model reads the whole logical view for every task: a long view costs every task
  time and attention. Say each fact once, where it belongs (the template's placement rules). Measure the view
  whenever you build (`python3 /engine/view.py table_specs/{site}_config.json | wc -c`): the views of the reference
  configs are between 8,000 and 48,000 characters, the largest for a site with some forty tables. A view far beyond
  that has the same record in several tables, long notes about how addresses are put together (an address belongs
  in a column, where the model reads it and does not compose it), or columns no page shows: merge and cut before
  you add. The view gets shorter by saying each thing once and briefly, never by leaving out something the site
  shows or does: a page's value or an action is not dropped to save characters.

## Checking the config without a model

The config must load:

`cd /work && python3 -c "import sys; sys.path.insert(0, '/engine'); from sqlact.sql.config_loader import load_exploration_config; load_exploration_config('table_specs/{site}_config.json')"`

`/engine/run_sql.py` runs SQL statements of yours through the path a task's SQL takes (the compiler, your read
bindings and scripts, your write scripts), in a browser environment like a task's, and makes no model call:

```
cd /work
python3 /engine/run_sql.py --exploration-config table_specs/{site}_config.json --site {site} \
  "SELECT * FROM <table> LIMIT 5"
```

It prints the result's first rows and the columns that came back empty, or the same, in every row (true of the
site, or a column the read does not fill on this kind of page?), then what the engine did on the site (the requests
and the seconds; per read: the requests, the pages, the rows fetched and kept, how the read ended, and its first
request's address) and any error. `--help` lists its options.
Check for every table: a plain read against what the site's page shows; each filter and sort order you declared,
with a value you saw on the site (the first request should be the site's own filtered or sorted address); a read
that goes past the first page, against the total the site shows; the largest case the site has (the record with
the most rows, the longest listing), where a full read must return as many rows as the site counts: a read that
fetches a fixed number of pages, or trusts a page-size parameter to return everything, cuts longer cases short
without any error; the joins a question would naturally need. For
every write: {write_note} Write the statements as a model would that has read only the logical view. A statement
that needs a model (a semantic function) cannot run in `run_sql.py`.

## Running the agent on your tasks

```
cd /work
python3 /engine/run.py --config /engine/run_configs/{example_profile} \
  --exploration-config table_specs/{site}_config.json --task-dir heldout --task-ids 1,2,3 \
  --workers 6 --task-timeout-sec 600 --refresh-auth --include-call-details --note <label>
python3 /engine/report.py results/<the run's folder>
```

`--task-dir` is a folder under `/work/task_configs/` (`heldout` for a fresh batch, `mytasks` afterwards);
`--task-ids all` runs the whole folder. Each run writes `results/<timestamp>_<label>/` with, per task, `task.log`
(the SQL of each turn, what the bindings fetched, the outcome shown to the model, the answer), `result.json` and
`execution_trace.jsonl`. `report.py` prints one line per task and, for each failure, the answer, what the check
expected and the path of its log; with `--all` it also lists passes that took many turns, requests or seconds.
{auth_note}

Tasks that only read the site may run side by side: `--workers 6` (the site slows down beyond that). Tasks that
change the site interfere with each other and with tasks that read what they change: run those with `--workers 1`,
in their own run. Start runs in the background and keep working while they go: results appear task by task. To wait
for a run, use a blocking command that checks for its results, for example
`until [ -f results/<folder>/e2e_summary.json ]; do sleep 20; done` (a single command can wait up to 10 minutes; a
plain long `sleep` is refused; a loop on `pgrep -f <name>` finds the waiting command itself and only ends at the time
limit). Ending your turn does not wait for anything.

A task run costs {profile_costs} (the agent and the judge of free-text answers). The session's runs may spend about
{spend_cap} dollars in all, which is several times what the plan needs.

{state_note}

## Task files

One JSON file per task, named `<id>.json` with a numeric id, unique across `heldout/` and `mytasks/`. An invented
example:

```json
{{
  "sites": ["{site}"],
  "task_id": 1,
  "require_login": true,
  "storage_state": {storage_state},
  "start_url": "{site_url}",
  "geolocation": null,
  "intent_template": "How many items are in the {{{{list}}}} list?",
  "instantiation_dict": {{"list": "example"}},
  "intent": "How many items are in the example list?",
  "require_reset": false,
  "eval": {{
    "eval_types": ["string_match"],
    "reference_answers": {{"must_include": ["3"]}},
    "reference_url": "",
    "program_html": [],
    "string_note": "",
    "reference_answer_raw_annotation": "3"
  }},
  "intent_template_id": 1
}}
```

Two tasks that put one question to two different records have the same `intent_template` and `intent_template_id`,
and each its own `instantiation_dict` and `intent`; every other task has an `intent_template_id` of its own. A task
that carries out a creating operation with only the required values also has `"only_required": true` beside its
`task_id` (see "Every binding gets tasks").

Pick the check that fits what the task asks for (`/engine/evaluation_harness/evaluators.py` implements them; every
check listed in `eval_types` must pass):

- `string_match`, for answers. `reference_answers` takes `exact_match` (the answer must equal a value),
  `must_include` (a list of strings the answer must contain) or `fuzzy_match` (a reference that a model compares the
  answer to, for free-text answers; `"N/A"` when the honest answer is that it cannot be found or done).
- `url_match`, for tasks that must end on a page: `reference_url` is that page, with `"url_note": "GOLD in PRED"`
  (the reference's path and each of its query parameters must appear in the browser's final address).
- `program_html`, for actions: a list of checks, each opening a `url` (or `"last"`, the page the browser ended on)
  and evaluating a `locator` (a JavaScript expression such as `document.querySelector(...).outerText`, or `""` for
  the whole page) whose text must contain `required_contents`, for example
  `{{"url": "{site_url}/<page that shows the result>", "locator": "document.querySelector('<selector>').outerText",
  "required_contents": {{"must_include": ["<text the page shows after the action>"]}}}}`. Check the page that shows
  the completed result, not an intermediate step.

## Browsing the site yourself

Use Python in the shell: `requests` (the proxy settings are in the environment) or Playwright with headless
Chromium (`from playwright.sync_api import sync_playwright`), {browse_note}

## Deliverables (all under /work)

- `table_specs/{site}_config.json`: the table config, loading.
- `task_configs/mytasks/<id>.json` (and `heldout/` for a batch not yet run): the tasks, with their checks.
- `notes/site_map.md`, `notes/controls.tsv` (every control of every page, and what carries it), `notes/coverage.tsv`
  (every binding and the passed tasks that used it, as `coverage.py` wrote it last) and whatever else you record
  under `notes/`.
- `PROGRESS.md`: kept current as you go: what exists, each batch's makeup and first-attempt score, what you changed
  after it, what is still open. If the session is interrupted, it continues from this file with a fresh context.
- `DONE`, written last: what the config covers (tables and writes), each batch's first-attempt score and the final
  rerun's score, what the fact check removed, how many lines of the controls list are still open and on which
  pages, the profile's flags and how each was closed, the last line of `coverage.py` with every binding that is
  still open or exempt, and the gaps you know of: parts of the site you did not model. A
  statement of the config that you know to be inexact is not a gap to list; it is corrected before you finish.

About {wrapup_minutes} minutes before the end you get a message asking you to wrap up: start no new work, stop or
finish your runs, make sure the config loads, bring `PROGRESS.md` up to date, write `DONE` and end your turn.
