# sqlite-orders

**Task**

This task has nothing to do with the documents.

Using the sqlite3 module, write: create_schema(conn) creating tables customers(id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT NOT NULL) and orders(id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), amount_cents INTEGER NOT NULL, created TEXT NOT NULL) where created is an ISO date 'YYYY-MM-DD'; add_order(conn, customer_id, amount_cents, created) returning the new order id and raising ValueError if the customer does not exist or the amount is not positive; top_customers(conn, n, since=None) returning a list of (name, total_cents, order_count) for the n customers with the highest total, counting only orders with created >= since when since is given, highest total first, ties by name ascending, customers without counted orders left out; and monthly_revenue(conn, country) returning a dict {'YYYY-MM': total_cents} for that country's customers. Use parameterised queries only.

Reply with one complete Python 3 file in a single ```python code block (standard library only), then at most three sentences of explanation.

**Answer** (593 tokens, started after 167.5 s, complete after 280.0 s, ended by itself)

```python
import sqlite3


def create_schema(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            country TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL REFERENCES customers(id),
            amount_cents INTEGER NOT NULL,
            created TEXT NOT NULL
        )
        """
    )
    conn.commit()


def add_order(conn, customer_id, amount_cents, created):
    if not isinstance(amount_cents, int) or amount_cents <= 0:
        raise ValueError("amount_cents must be a positive integer")
    row = conn.execute(
        "SELECT 1 FROM customers WHERE id = ?", (customer_id,)
    ).fetchone()
    if row is None:
        raise ValueError("customer does not exist")
    cursor = conn.execute(
        "INSERT INTO orders (customer_id, amount_cents, created) VALUES (?, ?, ?)",
        (customer_id, amount_cents, created),
    )
    conn.commit()
    return cursor.lastrowid


def top_customers(conn, n, since=None):
    if n is None or n <= 0:
        return []
    if since is None:
        rows = conn.execute(
            """
            SELECT c.name, SUM(o.amount_cents), COUNT(o.id)
            FROM customers AS c
            JOIN orders AS o ON o.customer_id = c.id
            GROUP BY c.id, c.name
            ORDER BY SUM(o.amount_cents) DESC, c.name ASC
            LIMIT ?
            """,
            (n,),
        ).fetchall()
    else:
        rows = conn.execute(
            """
            SELECT c.name, SUM(o.amount_cents), COUNT(o.id)
            FROM customers AS c
            JOIN orders AS o ON o.customer_id = c.id
            WHERE o.created >= ?
            GROUP BY c.id, c.name
            ORDER BY SUM(o.amount_cents) DESC, c.name ASC
            LIMIT ?
            """,
            (since, n),
        ).fetchall()
    return [(name, total, count) for name, total, count in rows]


def monthly_revenue(conn, country):
    rows = conn.execute(
        """
        SELECT substr(o.created, 1, 7), SUM(o.amount_cents)
        FROM orders AS o
        JOIN customers AS c ON c.id = o.customer_id
        WHERE c.country = ?
        GROUP BY substr(o.created, 1, 7)
        ORDER BY substr(o.created, 1, 7) ASC
        """,
        (country,),
    ).fetchall()
    return {month: total for month, total in rows}
```

The module implements the required schema and functions using only parameterised queries.

<details><summary>Thinking (341 tokens)</summary>

Below are four documents... task has nothing to do with documents.

Using sqlite3 module, write: create_schema(conn) creating tables customers... and orders... ; add_order(conn, customer_id, amount_cents, created) returning new order id and raising ValueError if customer does not exist or amount not positive; top_customers(conn, n, since=None) returning list of (name, total_cents, order_count) for n customers with highest total, counting only orders with created >= since when since given, highest total first, ties by name ascending, customers without counted orders left out; and monthly_revenue(conn, country) returning dict {'YYYY-MM': total_cents} for that country's customers. Use parameterised queries only.

Reply with one complete Python 3 file in single ```python code block (standard library only), then at most three sentences explanation.

Need implement functions.

create_schema: execute CREATE TABLE IF NOT EXISTS? Probably. Use executescript? Parameterised only for queries? Schema no params.

add_order: check amount positive: if not isinstance? Probably <=0 raise. Check customer exists SELECT 1. If not raise. Insert, return lastrowid. Commit? Probably conn.commit() ? Safer commit.

top_customers: query join. If since None no filter else >= ?. Order by total DESC, name ASC LIMIT ?. n handling? If n <=0 return []? Use LIMIT ?.

monthly_revenue: SELECT substr(created,1,7) as month, SUM(amount_cents) FROM orders JOIN customers ... WHERE country=? GROUP BY month ORDER BY month. Return dict.

Ensure functions signatures.

Provide file.

<|eom|><|start|>assistant to=user

</details>
