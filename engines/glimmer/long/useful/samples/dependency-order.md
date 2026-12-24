# dependency-order

**Task**

This task has nothing to do with the documents.

Write a function install_order(packages: dict[str, list[str]]) -> list[str]. The dict maps a package name to the names it depends on. Return an order in which every package comes after all its dependencies; among packages that are ready at the same time the alphabetically smallest comes first, so the result is unique. A dependency that is not a key of the dict is a package without dependencies of its own and must appear in the result. If there is a cycle, raise a ValueError whose message contains one cycle written like 'a -> b -> c -> a'. It must handle 100,000 packages in a chain without hitting the recursion limit.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (563 tokens, started after 300.3 s, complete after 467.2 s, ended by itself)

```python
import heapq


def install_order(packages: dict[str, list[str]]) -> list[str]:
    # Collect all nodes: keys plus dependencies that are not keys.
    deps: dict[str, list[str]] = {}
    nodes: set[str] = set()

    for name, dependencies in packages.items():
        nodes.add(name)
        # Deduplicate dependencies while preserving a deterministic set.
        unique_deps = list(dict.fromkeys(dependencies))
        deps[name] = unique_deps
        nodes.update(unique_deps)

    for node in nodes:
        if node not in deps:
            deps[node] = []

    # Build reverse edges: dependency -> dependents, and indegree counts.
    dependents: dict[str, list[str]] = {node: [] for node in nodes}
    indegree: dict[str, int] = {node: 0 for node in nodes}

    for name, dependencies in deps.items():
        for dep in dependencies:
            dependents[dep].append(name)
            indegree[name] += 1

    # Kahn's algorithm with a heap for alphabetical tie-breaking.
    heap = [node for node in nodes if indegree[node] == 0]
    heapq.heapify(heap)

    result: list[str] = []
    processed: set[str] = set()

    while heap:
        node = heapq.heappop(heap)
        result.append(node)
        processed.add(node)
        for dependent in dependents[node]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                heapq.heappush(heap, dependent)

    if len(result) == len(nodes):
        return result

    # A cycle exists. Find one by walking dependency edges among
    # unprocessed nodes; every such node has an unprocessed dependency.
    remaining = nodes - processed
    start = min(remaining)
    path: list[str] = []
    position: dict[str, int] = {}
    current = start

    while current not in position:
        position[current] = len(path)
        path.append(current)
        # Choose the alphabetically smallest remaining dependency
        # for determinism.
        next_nodes = [d for d in deps[current] if d in remaining]
        if not next_nodes:  # Should not happen for a cyclic remainder.
            break
        current = min(next_nodes)

    if current in position:
        cycle = path[position[current]:] + [current]
    else:
        cycle = path + [current]

    raise ValueError("dependency cycle detected: " + " -> ".join(cycle))
```

The function uses Kahn's algorithm with a heap for deterministic alphabetical ordering and iterative cycle detection, avoiding recursion for long chains.

<details><summary>Thinking (446 tokens)</summary>

Write function install_order(packages: dict[str, list[str]]) -> list[str]. Topological sort, dependencies first, alphabetical tie-break among ready. Dependencies not key are packages without dependencies, must appear. Cycle raise ValueError message contains one cycle like 'a -> b -> c -> a'. Handle 100k chain without recursion.

Need Kahn with heap. Need detect cycle and produce cycle path.

We have graph edges dep -> package. Indegree? Need ready when all deps processed.

Build nodes set: keys + all deps.

Adj list: dep -> dependents.

indegree count distinct? Dependencies may duplicate? Assume dedup? Safer dedup per package using set? But preserve? Use set for deps to avoid double count.

Kahn heap.

If result length < nodes, need find cycle. Need extract a cycle from remaining nodes. Do DFS iterative on remaining subgraph following dependency edges? Need cycle representation a -> b -> c -> a meaning? Probably dependency chain? Need define: a depends on b, b depends on c, c depends on a ? Or edge direction? Example 'a -> b -> c -> a' ambiguous. Likely follow dependency relation: a depends on b etc. Or follow ??? Safer to produce cycle following depends-on edges: start node, follow a dependency that is still unprocessed, loop.

We can do iterative DFS to find cycle in remaining graph using depends edges.

Use visited state.

Simpler: pick remaining node, walk following first unprocessed dependency repeatedly, keep path index map, when revisit node in path, extract cycle. Since each remaining node has at least one unprocessed dependency (otherwise would be processed), walk will eventually repeat. That yields cycle.

Implement walk: path=[], pos dict. cur = start. while cur not in pos: pos[cur]=len; path.append(cur); choose next dep among deps[cur] that is in remaining set (unprocessed). If none? shouldn't. cur=next. When repeat, cycle = path[pos[cur]:] + [cur] . Format join ' -> '.

Need deps dict for all nodes: default [].

Heap Kahn.

Complexities O(N log N).

Provide file.

<|eom|><|start|>assistant to=user

</details>
