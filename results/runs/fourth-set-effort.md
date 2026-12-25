# How long to reason

25 December 2026. Runs of the fourth set of weights with other strengths of reasoning in the system message, short context, one stream, on the Xeon of this work.
The table with the seconds is in the [notes of the engine](../../engines/glimmer/README.md).

`ttl-cache` is a cache with a time limit, and so on: the names are those of the programs in [`long/useful`](../../engines/glimmer/long/useful/). The replies themselves are not here.

| Greedy | Strength | Seconds | Right |
|---|---:|---:|---:|
| 19 tasks | 1 | 145 | 19 |
| 19 tasks | 16 | 306 | 19 |
| 8 programs | 2 | 360 | 6 |
| 8 programs | 4 | 386 | 6 |
| 8 programs | 8 | 386 | 7 |
| 8 programs (`fourth-set-131k-programs`, behind 131,619 tokens) | 16 | 554 | 8 |

Sampled programs that failed one hidden test or more, with the first complaint. Up to 16 each program was written three times, with 32 and above once:

| Strength | Program | Try | Checks passed | First complaint |
|---|---|---:|---:|---|
| none | ttl-cache | 1 | hangs |  |
| none | dependency-order | 1 | 11 of 13 | `cycle 3 : AssertionError ['b', 'c', 'a', 'a']` |
| none | cli-parser | 2 | 13 of 14 | `add defaults : AttributeError 'Namespace' object has no attribute 'text'` |
| none | ttl-cache | 2 | hangs |  |
| none | cli-parser | 3 | 13 of 14 | `add defaults : AttributeError 'Namespace' object has no attribute 'text'` |
| none | ttl-cache | 3 | hangs |  |
| none | calculator | 3 | 28 of 40 | `1 + 2 * 3 : ValueError cannot access local variable 'pos' where it is not associated with a value` |
| none | fix-bugs | 3 | 20 of 21 | `free busy outside : AssertionError False` |
| 2 | ttl-cache | 1 | hangs |  |
| 2 | dependency-order | 1 | 10 of 13 | `cycle 3 : NameError name 'visited_global' is not defined` |
| 2 | ttl-cache | 2 | hangs |  |
| 2 | calculator | 2 | 8 of 40 | `1 + 2 * 3 : UnboundLocalError cannot access local variable 'pos' where it is not associated with a value` |
| 2 | ttl-cache | 3 | hangs |  |
| 8 | ttl-cache | 1 | 10 of 11 | `t_speed : KeyError 0` |
| 8 | dependency-order | 2 | 0 of 1 | `import : SyntaxError invalid syntax (solution.py, line 1)` |
| 8 | ttl-cache | 3 | hangs |  |
| 8 | calculator | 3 | 33 of 40 | `1 + 2 * 3 : ValueError unexpected '*'` |
| 16 | dependency-order | 2 | 0 of 1 | `import : SyntaxError invalid syntax (solution.py, line 1)` |
| 16 | cli-parser | 3 | 12 of 14 | `add defaults : AttributeError 'Namespace' object has no attribute 'tag'` |
| 32 | calculator | 1 | 31 of 40 | `(1 + 2) * 3 : ValueError Unexpected token` |
