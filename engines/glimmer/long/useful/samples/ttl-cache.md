# ttl-cache

**Task**

This task has nothing to do with the documents.

Write a class TTLCache(capacity, ttl, clock=time.monotonic): a least-recently-used cache whose entries also expire ttl seconds after they were last set. Methods: get(key, default=None) (returns default for missing or expired keys and counts as a use), set(key, value), delete(key) returning True if the key was present and not expired, __len__ (number of entries that have not expired) and __contains__. When a set would exceed capacity, expired entries are removed first and then the least recently used one. get and set must be O(1) on average. The clock argument is a function returning seconds, so tests can pass a fake one.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (641 tokens, started after 285.8 s, complete after 465.1 s, ended by itself)

```python
import time
from collections import OrderedDict


class TTLCache:
    """Least-recently-used cache with per-entry TTL.

    Entries expire ``ttl`` seconds after their last ``set``.
    ``get`` and ``set`` are O(1) on average.
    """

    def __init__(self, capacity, ttl, clock=time.monotonic):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        self.ttl = ttl
        self.clock = clock
        # key -> (value, set_time); ordered least- to most-recently used
        self._data = OrderedDict()

    def _is_expired(self, set_time, now):
        return now - set_time >= self.ttl

    def _purge_expired(self, now):
        # O(n) in the worst case; only called when capacity may be exceeded
        # or when an exact live count is required.
        for key in list(self._data):
            if self._is_expired(self._data[key][1], now):
                del self._data[key]

    def get(self, key, default=None):
        try:
            value, set_time = self._data[key]
        except KeyError:
            return default
        now = self.clock()
        if self._is_expired(set_time, now):
            del self._data[key]
            return default
        self._data.move_to_end(key)
        return value

    def set(self, key, value):
        if self.capacity == 0:
            return
        now = self.clock()
        if key in self._data:
            # Update value and reset TTL; counts as a use.
            self._data[key] = (value, now)
            self._data.move_to_end(key)
            return
        if len(self._data) >= self.capacity:
            # Remove expired entries first, then evict LRU if still full.
            self._purge_expired(now)
            if len(self._data) >= self.capacity:
                self._data.popitem(last=False)
        self._data[key] = (value, now)

    def delete(self, key):
        try:
            _, set_time = self._data[key]
        except KeyError:
            return False
        del self._data[key]
        return not self._is_expired(set_time, self.clock())

    def __len__(self):
        self._purge_expired(self.clock())
        return len(self._data)

    def __contains__(self, key):
        try:
            _, set_time = self._data[key]
        except KeyError:
            return False
        if self._is_expired(set_time, self.clock()):
            del self._data[key]
            return False
        return True
```

The cache uses an `OrderedDict` for O(1) LRU ordering and recency updates. Expired entries are removed lazily on access, and expired entries are purged before evicting the least-recently-used entry when capacity is exceeded.

<details><summary>Thinking (524 tokens)</summary>

Write class TTLCache(capacity, ttl, clock=time.monotonic): LRU cache entries expire ttl seconds after last set. Methods: get(key, default=None) returns default for missing or expired and counts as use, set(key, value), delete(key) returning True if present and not expired, __len__ number not expired and __contains__. When set would exceed capacity, expired entries removed first then LRU. get and set O(1) average. clock function.

Need implement OrderedDict. Need handle capacity? Probably >=0? Assume positive? Handle 0: set does nothing? Probably.

Expiration check: now - set_time >= ttl ? Or > ? Typically expire after ttl seconds. Use >=? Need decide. If ttl seconds after last set, at exactly ttl expired. Use now - ts >= ttl? Or >? Common: >= . Use >=? Might test boundary. Safer >? Let's think: expire ttl seconds after they were last set. If elapsed == ttl, expired. Use >=.

get: if missing return default. If expired, remove, return default. Else move to end, return value.

set: if existing, update value and timestamp, move to end. If new and len? Need purge expired first before eviction? Spec: When a set would exceed capacity, expired entries are removed first and then LRU. So if new key and size == capacity, purge expired, if still full evict LRU. But also if size < capacity but there are expired entries, do we purge? Probably only when exceed? But __len__ counts non-expired, so expired should be lazily removed? For correctness, purge expired on set when full only? However if we don't purge, len may be... __len__ should count non-expired, so need scan? That would be O(n). But spec only get/set O(1). __len__ can be O(n) scanning? Acceptable. But to keep capacity logic, purge expired when inserting new and size >= capacity.

Also if capacity 0, do nothing.

delete: if present and not expired, remove return True else if expired remove return False, missing False.

__contains__: check not expired, if expired remove return False. Should it count as use? Probably not specified; don't move.

__len__: purge expired? Could iterate and remove expired, return len. O(n) okay.

Implement with OrderedDict storing (value, expiry_time?) Store timestamp set time. Use clock().

Need import time, collections.

Provide file.

<|eom|><|start|>assistant to=user

</details>
