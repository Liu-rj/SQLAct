# SQLAct: SQL as the Action Space for Web Agents

SQLAct is a web agent whose only action is a SQL statement. A *table spec* describes a website as tables and says how
to read and change them through the website's own requests. The agent answers a task by writing SQL over these tables,
and a web SQL engine runs each statement on the live website and returns the result rows. For example, "How much did I
spend on food in March 2023?" on a shopping site becomes:

```sql
SELECT SUM(i.total_price)
FROM   orders o
JOIN   order_product i USING (order_number)
JOIN   product_categories c USING (SKU)
WHERE  o.date >= DATE '2023-03-01'
  AND  o.date <  DATE '2023-04-01'
  AND  c.category = 'Grocery & Gourmet Food'
```

Questions are `SELECT` statements. Actions that change the website, such as placing an order or writing a post, are
`INSERT`, `UPDATE` and `DELETE` statements.

This repository contains the SQLAct agent, the web SQL engine, the table specs of the six WebArena websites, and scripts to run
and grade all 812 tasks of [WebArena](https://github.com/web-arena-x/webarena) and all 532 tasks of
[WebChoreArena](https://github.com/WebChoreArena/WebChoreArena).

## Try an example

`run_example.py` asks a question about [quotes.toscrape.com](https://quotes.toscrape.com), a public website made for
practicing web scraping. It needs only the [installation](#1-install) and an OpenAI [API key](#3-set-the-api-keys), no
login and no WebArena website:

```bash
uv run python run_example.py
```

> Which authors of quotes tagged 'love' were born before 1900? Give each author's name and date of birth, oldest first.

The website lists quotes by tag, but shows the birth dates only on the authors' own pages, so the agent joins two
tables:

```sql
SELECT DISTINCT a.name, a.born
FROM   quotes q
JOIN   authors a ON a.author_page_url = q.author_page_url
WHERE  q.tag = 'love'
  AND  a.born < DATE '1900-01-01'
ORDER BY a.born
```

The script prints the SQL, the result, the agent's answer and the expected answer, which you can check on the website:
Jane Austen, Alfred Tennyson, Friedrich Nietzsche, J.M. Barrie, André Gide and C.S. Lewis. The table spec,
[table_specs/quotes_config.json](table_specs/quotes_config.json), is also a small example of how to describe a website.

To ask a question of your own, use `run.py`:

```bash
uv run python run.py --config run_configs/gpt-6-luna.yml --site-config site_configs/quotes.yml \
  --question "Who wrote the most quotes tagged 'life'?"
```

## Repository layout

```
├── run_example.py             # A question about a public website, without WebArena
├── run.py                     # Answers a question, or runs and grades tasks, on one website
├── run_webarena.py            # Runs all WebArena tasks
├── run_webchorearena.py       # Runs all WebChoreArena tasks
├── run_baseline.py            # Runs a baseline
├── run_configs/               # Settings of a run, one file per model
├── site_configs/              # Name, address, table spec and login of each website
├── table_specs/               # Table specs, one file per website
├── task_configs/              # Tasks of the two benchmarks and our corrections
├── sqlact/
│   ├── agent.py               # The agent: first SQL, its rewrite, and the final answer
│   ├── sqlact.py              # The agent loop, whose only action is SQL
│   ├── prompt.py              # Prompts
│   └── sql/                   # Web SQL engine
│       ├── compiler.py        # Checks a statement and splits it into website and local steps
│       ├── read_planner.py    # Plans the reads of a table
│       ├── read_acquisition.py  # Fetches the pages of a read
│       ├── mutation.py        # Prepares INSERT, UPDATE and DELETE
│       ├── table_scripts.py   # Runs the read and write scripts of a table spec
│       └── runtime.py         # Runs the steps of a statement
├── browser_env/               # Browser environment of WebArena, modified
├── evaluation_harness/        # Graders of WebArena, modified
├── runner_utils/              # Helpers of the run scripts, and the sandbox for Claude Code
├── spec_build/                # Builds the table spec of a website
├── spec_refine/               # Refines a table spec on a stream of tasks
├── baselines/                 # Claude Code, Codex, Codex with functions, and OpenAI's computer tool
├── experimental_results/      # The paper's results, one line per task
└── tests/
```

## Setup

### 1. Install

You need Linux and [uv](https://docs.astral.sh/uv/). uv installs Python 3.10 if it is missing.

```bash
uv sync --locked
uv run playwright install chromium
uv run python -m nltk.downloader -d .venv/nltk_data punkt_tab        # used to grade answers
```

If Chromium does not start because system libraries are missing, install them with `uv run playwright install-deps chromium` (Ubuntu or Debian, needs sudo).

`uv run pytest` checks the installation. The tests need no website and no API key.

### 2. Start the websites

Both benchmarks run on the self-hosted websites of WebArena. Start them as described in
[WebArena's guide](https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md), then set their
addresses in every shell you run SQLAct from:

```bash
export SHOPPING="http://<host>:7770"
export SHOPPING_ADMIN="http://<host>:7780/admin"
export REDDIT="http://<host>:9999"
export GITLAB="http://<host>:8023"
export WIKIPEDIA="http://<host>:8888/wikipedia_en_all_maxi_2022-05/A/User:The_other_Kiwix_guy/Landing"
export MAP="http://<host>:3000"
```

You only need the websites whose tasks you run. If your shell uses an HTTP proxy, add the websites' hosts to `NO_PROXY`.

SQLAct reads the Map website through the search and routing services behind it. By default it expects them on the host
of `MAP`, on WebArena's standard ports. If yours run elsewhere, for example on a separate map backend server, set their
addresses too:

```bash
export MAP_SEARCH="http://<map-backend>:8085"   # Nominatim
export MAP_CAR="http://<map-backend>:5000"      # OSRM, one server per way of travel
export MAP_BIKE="http://<map-backend>:5001"
export MAP_FOOT="http://<map-backend>:5002"
```

### 3. Set the API keys

Put the keys into a file `.env` in this folder, or export them:

```bash
OPENAI_API_KEY=...
OPENROUTER_API_KEY=...
```

| Run config | Agent model | Keys |
| --- | --- | --- |
| `run_configs/deepseek-v4.1-flash.yml` | DeepSeek V4.1 Flash | both |
| `run_configs/gpt-6-luna.yml` | GPT-6 Luna | OpenAI only |
| `run_configs/gpt-6.1-sol.yml` | GPT-6.1 Sol | both |
| `run_configs/sonnet-5.5.yml` | Claude Sonnet 5.5 | both |
| `run_configs/opus-5.5.yml` | Claude Opus 5.5 | both |

Every config needs the OpenAI key, because GPT-6.1 Sol grades the answers that the benchmarks do not check by rule. To
check that the keys of a config are set, without calling a model:

```bash
uv run python -m runner_utils.llm_backends --config run_configs/gpt-6-luna.yml
```

### 4. Generate the task files

```bash
uv run python -m task_configs.generate_tasks
```

This writes one file per task with the addresses of your websites, so run it again when an address changes. We corrected
some of the benchmarks' tasks, mostly wrong expected answers. [task_configs/README.md](task_configs/README.md) lists the
changes and how to generate the original tasks instead.

## Run SQLAct

### Run tasks of one website

A file in [site_configs/](site_configs/README.md) describes each website. `--site-config` selects the tasks on this
website and the table spec that the file names:

```bash
# One task
uv run python run.py --config run_configs/gpt-6-luna.yml \
  --site-config site_configs/shopping.yml --task-dir webarena/tasks --task-ids 23

# All WebArena tasks on Shopping
uv run python run.py --config run_configs/gpt-6-luna.yml \
  --site-config site_configs/shopping.yml --task-dir webarena/tasks
```

For WebChoreArena, use `--task-dir webchorearena/tasks`. These are the websites and their numbers of tasks:

| Tasks on | Options | WebArena | WebChoreArena |
| --- | --- | --- | --- |
| Shopping | `--site-config site_configs/shopping.yml` | 187 | 117 |
| Shopping Admin | `--site-config site_configs/shopping_admin.yml` | 182 | 132 |
| GitLab | `--site-config site_configs/gitlab.yml` | 180 | 127 |
| Reddit | `--site-config site_configs/reddit.yml` | 106 | 91 |
| Map | `--site-config site_configs/map.yml` | 109 | |
| Two websites | `--multi-site --exploration-config table_specs/webarena_config.json` | 48 | 65 |

`webarena_config.json` holds the tables of all six websites. It is generated from the other files: after changing one of
them, run `uv run python -m runner_utils.config_compose`.

`--exploration-config` also replaces the table spec of a site config, for example to try another one. The runner signs in
to the websites by itself.

### Run a whole benchmark

These scripts call `run.py` once per website, each time with that website's table spec:

```bash
uv run python run_webarena.py --config run_configs/gpt-6-luna.yml          # all 812 tasks
uv run python run_webchorearena.py --config run_configs/gpt-6-luna.yml     # all 532 tasks
```

They print the results of each website and of the whole benchmark at the end, and write them to `summary.json` in the
results folder. `--sites shopping gitlab` runs only these websites, `--run-dir DIR` continues an interrupted run, and
all other options are passed on to `run.py`. For a quick test, `--limit 1 --read-only` runs one task per website and
changes nothing.

The branch [`experiments`](https://github.com/Liu-rj/SQLAct/tree/experiments) contains the code to run Claude Code, Codex and
OpenAI's computer tool on the same tasks, and per-task results from our paper.

### Reset the websites

Many tasks change the websites, and `run.py`, `run_webarena.py` and `run_webchorearena.py` do not reset them. Reset a
website as described in
[WebArena's guide](https://github.com/web-arena-x/webarena/blob/main/environment_docker/README.md#environment-reset).
Run one task at a time on each website, and reset it at least as follows:

| Website | Reset |
| --- | --- |
| Shopping | Before its tasks. On WebArena, also before the tasks that write. |
| Shopping Admin, GitLab | Before its tasks, and before each task with `"require_reset": true` in its task file. |
| Reddit | Before its tasks, and before each task that writes, because Reddit limits how often a user can post. |
| Map, Wikipedia | Never. No task changes them. |

Tasks on different websites can run at the same time, in separate runs.

### Useful options

| Option | Meaning |
| --- | --- |
| `--run-dir DIR --resume` | Continue an interrupted run and skip the tasks that already have a result. |
| `--read-only` | Refuse every SQL statement that would change a website. |
| `--task-timeout-sec N` | The time limit per task. The default is 1200 seconds. |
| `--workers N` | Run N tasks at the same time. The default is 1. |
| `--note LABEL` | The label in the name of the results folder. |

`uv run python run.py --help` lists all options. The model, the reasoning effort and the number of turns are set in the
run config.

## Results of a run

Each run writes a new folder `results/<UTC time>_<note>/`:

| File | Content |
| --- | --- |
| `e2e_summary.json` | Number of solved tasks, mean latency, total tokens and cost, and the outcome of each task |
| `e2e_metrics.jsonl` | One line per task with all measurements |
| `run.log`, `run_manifest.json` | The console output, and the settings and tasks of the run |
| `tasks/task_<id>/<attempt>/answer.txt` | The agent's answer |
| `tasks/task_<id>/<attempt>/execution_trace.jsonl` | Every step of the agent and the engine, with the SQL |

A task is solved if its `reward` is 1. These are the results in our paper, all with low reasoning effort:

| Model | WebArena solved | Latency | Cost | WebChoreArena solved | Latency | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| Claude Opus 5.5 | 733 of 812 (90.3%) | 19.9 s | $0.0570 | 478 of 532 (89.8%) | 30.2 s | $0.0667 |
| GPT-6.1 Sol | 710 of 812 (87.4%) | 20.6 s | $0.0185 | 470 of 532 (88.3%) | 28.8 s | $0.0210 |
| DeepSeek V4.1 Flash | 708 of 812 (87.2%) | 26.8 s | $0.0059 | 433 of 532 (81.4%) | 39.4 s | $0.0081 |
| Claude Sonnet 5.5 | 692 of 812 (85.2%) | 14.9 s | $0.0281 | 431 of 532 (81.0%) | 27.6 s | $0.0340 |
| GPT-6 Luna | 667 of 812 (82.1%) | 24.8 s | $0.0018 | 404 of 532 (75.9%) | 43.4 s | $0.0021 |

Latency and cost are means per task. The latency is the agent's own time, without sign-in, resets and grading. The cost is the warm-start cost, which assumes that the part of the prompt shared by all tasks of a website is already in the provider's cache.

## Build and refine table specs

A Claude Code session can write the table spec of a website, or improve one while tasks are served:

- [spec_build/](spec_build/README.md) builds a spec from scratch. The session looks through the website, writes the spec,
  and tests and repairs it with tasks of its own.
- [spec_refine/](spec_refine/README.md) serves a stream of tasks and lets a session change the spec when a task fails.

Both need Claude Code, and copies of the websites that nothing else uses.

To use SQLAct on another website:

1. Describe the website in a [site config](site_configs/README.md), a short file like
   [site_configs/quotes.yml](site_configs/quotes.yml).
2. Build its table spec with `spec_build`, or write one by hand.
3. Name the spec as `table_spec` in the site config, and ask questions with `run.py --question`.

## Baselines and experimental results

`run_baseline.py` runs Claude Code, Codex and OpenAI's computer tool on the same tasks, with the same graders.
[baselines/README.md](baselines/README.md) explains how.

[experimental_results/](experimental_results/README.md) holds the paper's results for every method and task.

## License

SQLAct is released under the [MIT License](LICENSE). The files that come from other projects keep those projects'
licenses. [NOTICE](NOTICE) lists them.
