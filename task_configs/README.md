# Tasks

The two benchmarks SQLAct is evaluated on. Both run on the websites of WebArena.

| Folder | Benchmark | Tasks |
| --- | --- | --- |
| `webarena/` | [WebArena](https://github.com/web-arena-x/webarena) (Apache License 2.0) | 812 |
| `webchorearena/` | [WebChoreArena](https://github.com/WebChoreArena/WebChoreArena) (Apache License 2.0) | 532 |

`test.raw.json` holds all tasks of a benchmark, with placeholders for the site addresses. The runner reads one file per
task, `<benchmark>/tasks/<task_id>.json`. Set the addresses of your sites, then generate these files:

```bash
export SHOPPING=http://your-server:7770   # and SHOPPING_ADMIN, REDDIT, GITLAB, WIKIPEDIA, MAP, HOMEPAGE
uv run python -m task_configs.generate_tasks
```

## Changes from the original benchmarks

`test.raw.json` is the original file of each benchmark: `config_files/test.raw.json` of WebArena (commit `bb6e4c6`), and
the five files `AgentOccam/config_files/test_<site>.raw.json` of WebChoreArena (commit `542abc5`) joined into one.

`corrections.json` lists every task we changed, with the reason and the new values of the changed fields. The generator
applies it, and all results we report use the changed tasks. We corrected an expected answer or check only where it
contradicts the website, is a slip in copying, or can never pass.

| Change | WebArena | WebChoreArena |
| --- | --- | --- |
| Corrected expected answer or check | 71 | 42 |
| The check reads every page of the wish list, not only the first | 15 | |
| The site is reset before the task | 9 | |
| Clearer or corrected task text only | 2 | |
| Start page and login | 2 | |
| **Changed tasks** | **99** of 812 | **42** of 532 |

To generate the original tasks instead, add `--original`. In both cases the generator adds the login fields that
WebArena's tasks have and WebChoreArena's lack.
