# fix-bugs

**Task**

This task has nothing to do with the documents.

The following module is meant to schedule meetings, but it has several bugs. Find and fix all of them and return the corrected module with the same function names and signatures. Times are minutes from midnight; intervals are half-open [start, end).

```python
def merge_busy(intervals):
    """Merge overlapping or touching busy intervals; return them sorted."""
    intervals.sort()
    merged = []
    for start, end in intervals:
        if merged and start < merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def free_slots(busy, day_start, day_end, duration):
    """All free gaps of at least `duration` minutes inside [day_start, day_end)."""
    slots = []
    cursor = day_start
    for start, end in merge_busy(busy):
        if start - cursor > duration:
            slots.append((cursor, start))
        cursor = end
    if day_end - cursor > duration:
        slots.append((cursor, day_end))
    return slots


def first_common_slot(calendars, day_start, day_end, duration):
    """Earliest (start, start + duration) free for everyone, or None."""
    everyone = []
    for calendar in calendars:
        everyone += calendar
    slots = free_slots(everyone, day_start, day_end, duration)
    return slots[0] if slots else None
```

Requirements the fixed code must meet: merge_busy must not modify its argument and returns a list of (start, end) tuples; busy intervals may lie partly or wholly outside the day; a gap of exactly `duration` minutes counts as free.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (356 tokens, started after 263.4 s, complete after 337.1 s, ended by itself)

```python
def merge_busy(intervals):
    """Merge overlapping or touching busy intervals; return them sorted."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def free_slots(busy, day_start, day_end, duration):
    """All free gaps of at least `duration` minutes inside [day_start, day_end)."""
    slots = []
    cursor = day_start
    for start, end in merge_busy(busy):
        start = max(start, day_start)
        end = min(end, day_end)
        if end <= day_start or start >= day_end:
            continue
        if start - cursor >= duration:
            slots.append((cursor, start))
        if end > cursor:
            cursor = end
    if day_end - cursor >= duration:
        slots.append((cursor, day_end))
    return slots


def first_common_slot(calendars, day_start, day_end, duration):
    """Earliest (start, start + duration) free for everyone, or None."""
    everyone = []
    for calendar in calendars:
        everyone += calendar
    slots = free_slots(everyone, day_start, day_end, duration)
    if not slots:
        return None
    start = slots[0][0]
    return (start, start + duration)
```

Fixed in-place sorting, touching/overlapping merges, exact-duration gaps, clipping to the day, and returning a duration-length slot instead of the whole gap.

<details><summary>Thinking (358 tokens)</summary>

Find bugs.

merge_busy: sorts in place modifies argument. Should copy. Also condition start < merged[-1][1] should be <= ? Touching merge: start <= last end. Also need max end: if overlapping but end smaller, shouldn't shrink. Use max.

Also return tuples.

free_slots: uses > duration should be >= . Also need handle busy outside day: cursor logic? If start < day_start? Need clip. Also if end < cursor? Need handle intervals before day_start, after day_end. Also cursor should be max(cursor, end) ? And if start < cursor? Actually merged sorted. Need skip intervals ending <= cursor? Also start may be < day_start, then gap negative. Should clamp.

Also first_common_slot: returns slots[0] which is (cursor, start) not (start, start+duration). Requirement: Earliest (start, start+duration) free for everyone. So need convert first slot to that. Also if slots empty None ok. But free_slots returns gap intervals, need pick first gap's start.

Also merge_busy should handle? Probably intervals may be tuples/lists.

Fix free_slots: iterate merged, clip: if end <= day_start or start >= day_end continue? Simpler: effective start = max(start, day_start), effective end = min(end, day_end). If effective end <= day_start etc skip. Then if effective_start - cursor >= duration add. cursor = max(cursor, effective_end)

Also need handle cursor beyond day_end.

Also merge_busy not modify: intervals = sorted(intervals) ??? sorted returns new list. But need copy inner? Use list of tuples.

Implement.

Return code block then at most three sentences explanation.

<|eom|><|start|>assistant to=user

</details>
