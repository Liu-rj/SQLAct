# Baselines

`run_baseline.py` gives the benchmarks' tasks to other agents and grades them with the same graders as SQLAct:

| Baseline | The agent | Models in the experiments |
| --- | --- | --- |
| `claude_code` | Claude Code. It writes and runs scripts that control the browser or send requests to the website. | `claude-opus-5-5`, `claude-sonnet-5-5` |
| `codex` | Codex, which works in the same way. | `gpt-6.1-sol`, `gpt-6-luna` |
| `codex_functions` | Codex with a Python module for the website, generated from SQLAct's table spec: a function for each table and each write. | `gpt-6.1-sol`, only at low effort |
| `computer_use` | OpenAI's computer tool. The model gets screenshots and returns mouse and keyboard actions. | `gpt-6.1-sol`, `gpt-6-luna` |

Except for `codex_functions`, each model ran at `high` and at `low` effort.

The paper also compares SQLAct with WALT and Agent JIT. Their results are in
[experimental_results/](../experimental_results/README.md), but their code is not in this folder.

## Before you start

1. Follow the [setup in the main README](../README.md#setup): install SQLAct, start the websites and generate the task
   files. `OPENAI_API_KEY` is needed for every baseline, because GPT-6.1 Sol grades some of the answers. `codex_functions`
   also needs `OPENROUTER_API_KEY`, for the model behind its semantic functions.
2. Install [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`). The agents run in a Bubblewrap sandbox.
3. Install the agent and sign in:

| Baseline | Install | Sign in |
| --- | --- | --- |
| `claude_code` | [Claude Code](https://code.claude.com/docs) | `claude auth login`. For a long run, a token from `claude setup-token` in `CLAUDE_CODE_OAUTH_TOKEN` is safer, because a saved login can expire. |
| `codex`, `codex_functions` | [Codex CLI](https://github.com/openai/codex) | `codex login` |
| `computer_use` | Nothing | It uses `OPENAI_API_KEY`. |

Claude Code and Codex use the plan of this login. To pay by API key instead, add `--api-key`: Claude Code then uses
`ANTHROPIC_API_KEY`, and Codex uses `OPENAI_API_KEY`.

`versions.json` in the results of each task records the version of the agent.

## Run

```bash
# One task
uv run python run_baseline.py codex --model gpt-6.1-sol --effort low \
  --task-dir webarena/tasks --site-config site_configs/shopping.yml --task-ids 23

# All WebArena tasks on Shopping
uv run python run_baseline.py claude_code --model claude-opus-5-5 --effort high \
  --task-dir webarena/tasks --site-config site_configs/shopping.yml

# All WebArena tasks on two websites
uv run python run_baseline.py computer_use --model gpt-6-luna --effort low \
  --task-dir webarena/tasks --multi-site
```

For WebChoreArena, use `--task-dir webchorearena/tasks`. Without `--site-config` and `--multi-site`, all tasks of the
folder run.

| Option | Meaning |
| --- | --- |
| `--limit N` | Run only the first N tasks. |
| `--workers N` | Run N tasks at the same time. The default is 1. |
| `--task-timeout-sec N` | The agent's time per task. The default is 1200 seconds. |
| `--run-dir DIR` | Continue an earlier run and skip the tasks that have a result. |
| `--note LABEL` | The label in the name of the results folder. |

The runner signs in to the websites, but does not reset them. The agents can change a website in any task, so use your own
copies of the websites and [reset them](../README.md#reset-the-websites) as for SQLAct.

A run stops when the plan or the budget of a model account is used up, or a key is refused. The task that met the limit
gets no result, and `--run-dir` continues with it.

`config.yml` in this folder holds the settings of all baselines, such as the time limits and the grading model. The
`config.yml` in the folder of a baseline adds its own.

## How a task runs

1. The runner starts Chromium in a sandbox, signs in, and opens the task's start pages.
2. The agent works in a second sandbox and controls this browser. It gets the prompt with the task's question and start
   pages ([prompt.txt](prompt.txt), or the file `prompt.txt` of the baseline). It sees no other part of the task file, and
   none of your files except a copy of its own login.
3. From both sandboxes, only the benchmarks' websites and the API of the agent's model can be reached. The runner checks
   this before each task, and `network.jsonl` lists the refused requests.
4. The graders check the agent's answer and the page it ends on.

`codex_functions` adds the generated module, its guide and the list of functions in the prompt. The functions run outside
the sandbox, on the same engine code as SQLAct's tables. To see what the agent gets for a website:

```bash
uv run python -m baselines.codex_functions.generator site_configs/shopping.yml --show index    # or module, actions, guide
```

## Results

A run writes the same files as [run.py](../README.md#results-of-a-run) to `results/<UTC time>_<note>/`. The folder of a
task also holds:

| File | Content |
| --- | --- |
| `result.json` | All measurements of the task |
| `prompt.txt`, `answer.txt` | The agent's prompt and answer |
| `stdout.jsonl` or `stdout.log`, `stderr.log` | The output of the agent's program |
| `workspace/` | The files the agent wrote, such as its scripts |
| `final_page.json`, `final.html`, `final.png` | The page that was graded |
| `functions.jsonl` | Only `codex_functions`: every call of a function |

The latency is the agent's own time, without the start of the browser and the grading. The cost is at the providers' list
prices, with the cache use of this run. The [paper's cost](../experimental_results/README.md) assumes instead that the part
of the prompt shared by all tasks is already in the cache.
