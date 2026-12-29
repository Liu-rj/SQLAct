# Experimental results

The results behind the paper's tables and figures, one line per task.

## Results per method

One file per method, with one line per task, model and effort. WebArena has 812 tasks and WebChoreArena 532, all graded with
our [corrections](../task_configs/README.md).

| File | Method | Models | Efforts |
| --- | --- | --- | --- |
| `sqlact.csv` | SQLAct | Opus, Sonnet, Sol, Luna, DeepSeek | low |
| `claude_code.csv` | Claude Code | Opus, Sonnet | high, low |
| `codex.csv` | Codex | Sol, Luna | high, low |
| `codex_functions.csv` | Codex with SQLAct's table specs as Python functions | Sol | low |
| `computer_use.csv` | OpenAI's computer tool | Sol, Luna | high, low |
| `walt.csv` | WALT | Sol, Luna, DeepSeek | low |
| `agent_jit.csv` | Agent JIT | Sol, Luna, DeepSeek | high, low |

The models are Claude Opus 5.5, Claude Sonnet 5.5, GPT-6.1 Sol, GPT-6 Luna and DeepSeek V4.1 Flash.
[baselines/](../baselines/README.md) holds the code of the first four baselines.

| Column | Meaning |
| --- | --- |
| `site` | The website, or `Multi-site` for a task on two websites. `CMS` is Shopping Admin. |
| `score` | The benchmark's score, from 0 to 1. A task is solved if it is 1. |
| `latency_s` | The agent's time in seconds, without sign-in, resets and grading. |
| `model_time_s` | The part of it spent waiting for the model. For Agent JIT it is the planning phase. |
| `cost_warm` | The warm-start cost in dollars at list prices. It assumes that the part of the prompt shared by all tasks is already in the provider's cache. |
| `model_calls`, `input_tokens`, `output_tokens` | The agent's use of its model, without the calls that grade answers. |

An empty cell means that the value was not recorded. The means leave it out.

For example, the solved tasks, the mean latency and the mean cost of a method:

```python
import pandas as pd

results = pd.read_csv("experimental_results/sqlact.csv")
results["solved"] = results["score"] == 1
print(results.groupby(["benchmark", "model", "effort"])[["solved", "latency_s", "cost_warm"]]
      .agg({"solved": "sum", "latency_s": "mean", "cost_warm": "mean"}))
```

## SQL patterns

`query_shapes.csv` describes the SQL that SQLAct with GPT-6.1 Sol wrote for each task. The columns from `aggregate` on are 1
or 0.

| Column | Meaning |
| --- | --- |
| `shape` | `write`: an `INSERT`, `UPDATE` or `DELETE`. `read_one`, `read_many`: only `SELECT`, on one web table or on several. `no_web_table`: only `SELECT`, without a web table. `no_sql`: no SQL. |
| `aggregate` | The SQL has an aggregate function or `GROUP BY`. |
| `two_sites` | The task spans two websites. |
| `empty_result` | The last statement returned no rows. This can be right, for example if the answer is zero or "none". |
| `no_valid_operation` | By our inspection, the website offers no way to do the task or has no such data. |
| `no_matching_record` | By our inspection, the task asks for a record that does not exist. |

## Refining a table spec on a stream of tasks

`streaming_refinement.csv` holds the 304 Shopping tasks of both benchmarks in the order in which they arrived. SQLAct ran
with DeepSeek V4.1 Flash. `score` is the score of the first attempt.

| Run | Table spec |
| --- | --- |
| `main_frozen` | The released spec of Shopping, never changed. These are the results in `sqlact.csv`. |
| `main_refined` | It starts from the released spec, and the builder may refine it after a failed task. |
| `survey_frozen` | A spec that the builder wrote after a single survey of the website, never changed |
| `survey_refined` | It starts from the spec of `survey_frozen`, and the builder may refine it after a failed task. |

`position` is a task's place in the stream, and `spec_changed` is 1 if the spec was refined after the task.
