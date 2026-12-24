# trimmed-mean

**Task**

In the style of the statistics module in Document 3 (same error type, same handling of iterators and of empty data), write a function trimmed_mean(data, proportion=0.1) that sorts the data, drops int(n * proportion) values from each end and returns the arithmetic mean of the rest as a float. It must accept any iterable, raise statistics.StatisticsError if data is empty, and raise ValueError if proportion is not in the range 0 <= proportion < 0.5. Also write winsorized_mean(data, proportion=0.1) that replaces the dropped values by the nearest kept value instead of dropping them.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (424 tokens, started after 195.3 s, complete after 305.9 s, ended by itself)

```python
import statistics


def trimmed_mean(data, proportion=0.1):
    """Return the mean after trimming a proportion from each end.

    The data are sorted, ``int(n * proportion)`` values are dropped
    from each end, and the arithmetic mean of the remaining values
    is returned as a float.
    """
    if not 0 <= proportion < 0.5:
        raise ValueError("proportion must satisfy 0 <= proportion < 0.5")

    values = sorted(data)
    n = len(values)
    if n == 0:
        raise statistics.StatisticsError("trimmed_mean requires at least one data point")

    k = int(n * proportion)
    trimmed = values[k:n - k] if k else values
    return float(sum(trimmed) / len(trimmed))


def winsorized_mean(data, proportion=0.1):
    """Return the mean after winsorizing a proportion from each end.

    The data are sorted, ``int(n * proportion)`` values are replaced
    by the nearest kept value, and the arithmetic mean of the
    resulting values is returned as a float.
    """
    if not 0 <= proportion < 0.5:
        raise ValueError("proportion must satisfy 0 <= proportion < 0.5")

    values = sorted(data)
    n = len(values)
    if n == 0:
        raise statistics.StatisticsError("winsorized_mean requires at least one data point")

    k = int(n * proportion)
    if k == 0:
        return float(sum(values) / n)

    winsorized = (
        [values[k]] * k
        + values[k:n - k]
        + [values[n - k - 1]] * k
    )
    return float(sum(winsorized) / len(winsorized))
```

Both functions accept any iterable by materializing and sorting it, validate `proportion`, raise `statistics.StatisticsError` for empty data, and return a `float` mean.

<details><summary>Thinking (400 tokens)</summary>

Below are four documents. Read them; question follows.

Need write function trimmed_mean(data, proportion=0.1) sorts data, drops int(n*proportion) values from each end and returns arithmetic mean of rest as float. Accept any iterable, raise statistics.StatisticsError if data empty, raise ValueError if proportion not in 0 <= proportion <0.5. Also winsorized_mean replaces dropped values by nearest kept value instead of dropping.

Style of statistics module in Document 3 (same error type, same handling of iterators and empty data) - Document 3 is argparse, not statistics? Wait maybe hidden? Probably just use statistics.StatisticsError.

Need one complete Python 3 file in single ```python code block, then at most three sentences explanation.

Implement: convert to list? Need handle iterators: list(data). If empty raise StatisticsError("...") . Validate proportion first? Order? Probably check proportion before? If empty and bad proportion? Unclear. Likely check proportion first? Safer check proportion then empty? Might test both separately. Do proportion check first.

Compute k = int(n * proportion). If k*2 >= n? But proportion <0.5 ensures k < n/2? int could... if n=1 proportion 0.4 k=0 ok. n=2 proportion 0.49 k=0. So fine. But if k*2 >= n due? Not possible? n=3 prop 0.49 k=1 =>2<3 ok.

trimmed: sorted_data[k:n-k] if k else sorted. Mean sum/len float.

winsorized: replace first k with sorted[k], last k with sorted[n-k-1] (nearest kept). If k=0 return mean of all. Need handle when k>0 but kept exists.

Use statistics module import? Define functions.

Provide file with import statistics.

Ensure return float.

<|eom|><|start|>assistant to=user

</details>
