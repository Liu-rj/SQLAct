# Refine a table spec on a stream of tasks

`refine_stream.py` serves tasks one after another and improves the table spec when a task fails. The starting spec can
be any spec, for example one that `survey_build.py` writes from a look through the website alone.

Both scripts start Claude Code sessions in the sandbox of `spec_build/`, so prepare what
[spec_build/README.md](../spec_build/README.md#before-you-start) lists. They also change the website: use your own copy,
and run nothing else on it.

## Build a spec from a survey

```bash
uv run python -m spec_refine.survey_build site_configs/shopping.yml --reset-command ./my_reset.sh
```

The argument is the website's [site config](../site_configs/README.md). The session looks through the
website and writes the spec, following `SURVEY_GUIDE.md`. Unlike the sessions of
`spec_build/`, it runs no tasks. It has up to 8 hours (`--hours`). The spec is
`results/spec_survey/shopping/work/table_specs/shopping_config.json`. The same command continues a build that was
stopped, and `--smoke` only checks the sandbox and the website.

## Refine it

```bash
uv run python -m spec_refine.refine_stream \
  results/spec_survey/shopping/work/table_specs/shopping_config.json site_configs/shopping.yml \
  --config run_configs/deepseek-v4.1-flash.yml --reset-command ./my_reset.sh
```

This works for the websites of the benchmarks, because it needs tasks with a checked answer. For each task:

1. **First attempt.** SQLAct runs the task on the current spec. Only this attempt counts for the score.
2. **Repeat.** If it failed, it runs once more on the same spec. If it passes now, the spec stays as it is.
3. **Builder call.** If both attempts failed, a Claude Code session sees the task with its expected result, both attempts
   and the spec. It decides why the task failed, and can change the spec and have the task run again, up to five times.
4. **Keep or drop.** The changed spec is used for the next tasks only if
   - the session blames the spec: a fact is missing or wrong, or the tables make the task needlessly hard,
   - a run of the task passed on exactly this spec,
   - the spec loads and keeps the website's address and at least four fifths of its tables, and
   - a change that only touches descriptions and notes closes a real gap.

The website is reset before an attempt whenever an earlier step changed it.

| Option | Meaning |
| --- | --- |
| `--tasks webarena:21 webchorearena:40001 ...` | Serve these tasks in this order. By default, all tasks of the website are served: those of WebArena first, then those of WebChoreArena, each in a random but fixed order. |
| `--seed N` | The seed of that order |
| `--frozen` | Never change the spec. Run this once to see what the refinement gains. |
| `--site-notes DIR` | Notes about the website for the builder, such as `results/spec_survey/shopping/work/notes` |
| `--run-dir DIR` | Continue a stream that was stopped |
| `--api-key` | Run Claude Code on `ANTHROPIC_API_KEY` instead of its login |

## Results

A stream writes a new folder in `results/`:

| File | Content |
| --- | --- |
| `summary.json` | The number of tasks solved at the first attempt, of builder calls, and of changes kept |
| `stream_log.jsonl` | One line per task: its score, the repeat, the builder's verdict, and whether the change was kept |
| `specs/v000.json`, `v001.json`, ... | Every version of the spec. The last one is the refined spec. |
| `runs/` | The attempts, in the format of `run.py` |
| `builder/` | The sessions, with their transcripts and notes |

The builder sees the expected result of a failed task. `REFINE_GUIDE.md` forbids it to write answers into the spec, and
`expected_texts_added` in `stream_log.jsonl` lists expected texts that a kept change added. Look at these lines before you
use the spec.
