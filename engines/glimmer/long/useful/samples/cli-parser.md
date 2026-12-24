# cli-parser

**Task**

Using the argparse module whose source is in Document 3, write a module with a function build_parser() that returns the ArgumentParser of a small to-do list tool called `todo`. It has a global flag --db PATH (default 'todo.json') and -v/--verbose that can be repeated and is counted. Three subcommands, stored in the attribute `command`: `add TEXT` with --priority (an int from 1 to 5, default 3) and --tag that may be given several times (a list, default empty list); `list` with --all (a flag) and --sort with choices 'priority', 'date' (default 'date'); `done ID [ID ...]` taking one or more ints. Calling the tool without a subcommand must be an error.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (368 tokens, started after 177.5 s, complete after 275.4 s, ended by itself)

```python
import argparse


def _priority(value):
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            f"invalid priority value: {value!r} (expected an integer from 1 to 5)"
        )
    if not 1 <= number <= 5:
        raise argparse.ArgumentTypeError(
            f"invalid priority value: {value!r} (expected an integer from 1 to 5)"
        )
    return number


def build_parser():
    parser = argparse.ArgumentParser(prog="todo")
    parser.add_argument("--db", metavar="PATH", default="todo.json")
    parser.add_argument("-v", "--verbose", action="count", default=0)

    subparsers = parser.add_subparsers(dest="command", required=True)

    add_parser = subparsers.add_parser("add")
    add_parser.add_argument("text", metavar="TEXT")
    add_parser.add_argument(
        "--priority", type=_priority, default=3, metavar="PRIORITY"
    )
    add_parser.add_argument("--tag", action="append", default=[], metavar="TAG")

    list_parser = subparsers.add_parser("list")
    list_parser.add_argument("--all", action="store_true")
    list_parser.add_argument(
        "--sort", choices=["priority", "date"], default="date"
    )

    done_parser = subparsers.add_parser("done")
    done_parser.add_argument("ids", metavar="ID", nargs="+", type=int)

    return parser
```

The parser uses `required=True` subparsers stored in `command`, a counted `-v/--verbose` flag, and validated `add`, `list`, and `done` arguments as specified.

<details><summary>Thinking (362 tokens)</summary>

Below are four documents. Read them; question follows.

Need write module with function build_parser() returns ArgumentParser of small to-do list tool called `todo`. Global flag --db PATH (default 'todo.json') and -v/--verbose that can be repeated and is counted. Three subcommands, stored in attribute `command`: `add TEXT` with --priority (int 1 to 5, default 3) and --tag that may be given several times (list, default empty list); `list` with --all (flag) and --sort choices 'priority','date' (default 'date'); `done ID [ID ...]` taking one or more ints. Calling tool without subcommand must be error.

Reply with one complete Python 3 file in single ```python code block (standard library only), then at most three sentences explanation.

Need use argparse module whose source is in Document 3 - presumably just import argparse standard.

Need ensure priority validation 1 to 5. Use type function? Could define function check_priority raising ArgumentTypeError.

--tag action='append', default=[] ? But mutable default shared? argparse copies? Safer default None? Spec says default empty list. Tests may check args.tag == [] . If use default=[] in add_argument, argparse will use same list? For append, _copy_items copies. So okay. But to be safe set default=[].

verbose: action='count', default=0

subparsers required=True, dest='command'

add: positional TEXT, --priority type=..., default 3, --tag action append

list: --all action store_true, --sort choices...

done: ID nargs='+' type=int

prog='todo'

Return parser.

Provide file.

<|eom|><|start|>assistant to=user

</details>
