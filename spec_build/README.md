# Build a table spec

`build.py` writes the table spec of a website from scratch. It starts a Claude Code session that nobody has to watch.
The session looks through the website, writes the spec, invents its own test tasks, runs SQLAct on them, and repairs the
spec where they fail. The benchmarks' tasks are never shown to it, nor is the released spec of the website or, for the two
store websites (Shopping and Shopping Admin), that of the other one.

## Before you start

- Install SQLAct as described in the [main README](../README.md#setup).
- Choose or write the [site config](#describe-the-website) of the website.
- Install [Bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) and
  [Claude Code](https://code.claude.com/docs). The session runs in a Bubblewrap sandbox. It sees none of your files, and
  it can reach only the website and the model APIs.
- Sign in to Claude Code with `claude auth login`. For a long build, a token from `claude setup-token` in
  `CLAUDE_CODE_OAUTH_TOKEN` is safer, because a saved login can expire during the session. To pay by API key instead, set
  `ANTHROPIC_API_KEY` and add `--api-key` to the commands below.
- Set `OPENAI_API_KEY`: SQLAct runs the test tasks on GPT-6 Luna.
- Write a command that resets a website to its original state (see
  [Reset the websites](../README.md#reset-the-websites)). It gets the website's name as its last argument, for example
  `./my_reset.sh gitlab`. Without `--reset-command` nothing is reset, and what the session tries out stays on the
  website. A read-only website needs no reset.

**The session changes the website** unless its site config says `read_only: true`: it places orders, writes posts and
edits records to test the spec. Use your own copy of the website, and run nothing else on it during a build.

## Describe the website

A short file in `site_configs/` describes the website: its name, its address, and whether the session may change it.
[site_configs/README.md](../site_configs/README.md) explains the fields. The files of the six WebArena websites are there.

The address needs a host name or `localhost`, because other IP addresses do not work in the sandbox. A session reads many
pages, several at a time. For a public website, make sure that its owner allows this.

## Build

```bash
# Check the sandbox, the website and the test model first. This takes a minute.
uv run python -m spec_build.build site_configs/gitlab.yml --smoke

uv run python -m spec_build.build site_configs/gitlab.yml --reset-command ./my_reset.sh
```

The finished spec is `results/spec_build/gitlab/work/table_specs/gitlab_config.json`. To use it, name it as `table_spec` in
the site config, or give it to `run.py`:

```bash
uv run python run.py --config run_configs/gpt-6-luna.yml --task-dir webarena/tasks \
  --site-config site_configs/gitlab.yml \
  --exploration-config results/spec_build/gitlab/work/table_specs/gitlab_config.json
```

It holds the addresses of your websites, not the placeholders of the released specs. A table spec can contain Python
scripts, which the engine runs outside the sandbox when you use the spec. Look through them first.

The same command continues a build that was stopped. To start again from nothing, delete the folder or choose another one
with `--workspace`.

| Option | Meaning |
| --- | --- |
| `--hours N` | The session's time. The default is 7. |
| `--token-budget M` | The session's own tokens in millions, weighted by their price. The default is 35. |
| `--spend-cap USD` | What the test runs may cost. The default is 10. |
| `--batch-tasks N` | The number of tasks per test batch. The default is 40. |
| `--workspace DIR` | The build's folder. The default is `results/spec_build/<name>`. |

When one of these limits is near, or the login's five-hour usage window is 90% full, the session is asked to finish.

## How it works

1. **Survey.** The session looks through the website and lists its records, filters and forms.
2. **First spec.** It writes the tables and checks each against the pages, running its own SQL without a model.
3. **Test rounds.** It writes tasks in batches, runs SQLAct on them, and repairs the spec where the spec caused a failure.
4. **Finish.** A program, not the session, decides when the build is complete. Every read, filter and write of the spec
   must be covered by tasks that passed: the same question about two different records, and a different question. Creating
   a record also needs a task that gives only the required values. If something is still open, the session continues.

| File | Content |
| --- | --- |
| `build.py` | Starts or continues a build, and keeps it to its time and limits |
| `SESSION_GUIDE.md` | The instructions of the session |
| `config_template.json` | The format of a table spec, with the rules for writing one |
| `tools/run_sql.py` | Runs SQL on a spec without a model |
| `tools/view.py` | Prints what the agent's model sees of a spec |
| `tools/profile.py` | Reads the tables and reports suspicious columns, such as empty ones |
| `tools/report.py` | Summarizes a test run |
| `tools/coverage.py` | Lists what is not yet covered by passed tasks |
| `session.py` | The sandbox, the resets and the control of a session, shared with `spec_refine/` |
| `check_build.py` | Checks a finished spec |

## Check a finished spec

```bash
uv run python -m spec_build.check_build results/spec_build/gitlab site_configs/gitlab.yml
```

This prints the size of the spec next to the one that the site config names, sentences that sound like advice instead of facts about the
website, expected answers of benchmark tasks that occur in the spec, and tasks of the session that resemble benchmark
tasks. The last two need the [task files](../README.md#4-generate-the-task-files), and only work for the benchmarks'
websites.
