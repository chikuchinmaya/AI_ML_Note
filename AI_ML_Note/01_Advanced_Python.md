# Advanced Python for backend engineers

Suppose a deployment produces a million log lines. You need to find slow requests without loading the entire file into memory. This lab combines type hints, generators, immutable records and error handling. Use Python 3.11 or later.

## Process one record at a time

```python
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

@dataclass(frozen=True, slots=True)
class Request:
    route: str
    milliseconds: int

def slow_requests(lines: Iterable[str], limit: int = 500) -> Iterator[Request]:
    for number, line in enumerate(lines, start=1):
        try:
            route, raw = line.split()
            elapsed = int(raw)
            if elapsed < 0:
                raise ValueError("Negative duration")
        except ValueError as exc:
            raise ValueError(f"Invalid record at line {number}") from exc
        if elapsed >= limit:
            yield Request(route, elapsed)

rows = ["/health 12", "/search 500", "/ask 810"]
assert [r.route for r in slow_requests(rows)] == ["/search", "/ask"]
```

1. A dataclass creates the constructor and comparison methods. Freezing prevents accidental field reassignment. Slots restrict instance attributes.
2. An iterable supplies values. An iterator remembers where it stopped. The generator pauses at each yield and resumes when the caller asks for another item.
3. The parser expects two fields. Exception chaining preserves the original cause and adds a line number without exposing the raw log.
4. The inclusive threshold catches exactly 500 ms. Type annotations help reviewers and static checkers. Runtime validation still matters.

For a real file, consume the generator inside a context manager so the file stays open. Counting results keeps memory use bounded.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    path = Path(folder) / "requests.log"
    path.write_text("\n".join(rows), encoding="utf-8")
    with path.open(encoding="utf-8") as stream:
        assert sum(1 for _ in slow_requests(stream)) == 2
```

## Add timing without changing business logic

```python
from functools import wraps
from time import perf_counter

def timed(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(fn.__name__, round(perf_counter() - start, 4))
    return wrapper

@timed
def count_slow(lines):
    return sum(1 for _ in slow_requests(lines))

assert count_slow(rows) == 2
```

The wrapper forwards positional and keyword arguments. The closure remembers the original function. Finally runs on success and failure. Timing the generator constructor alone would miss the work done during iteration.

## Bound concurrent I/O

```python
import asyncio

async def check_all(names):
    slots = asyncio.Semaphore(2)
    async def check(name):
        async with slots:
            async with asyncio.timeout(1):
                await asyncio.sleep(0.01)  # Simulate a network wait
                return name.upper()
    async with asyncio.TaskGroup() as group:
        jobs = [group.create_task(check(name)) for name in names]
    return [job.result() for job in jobs]

assert asyncio.run(check_all(["api", "db", "cache"])) == ["API", "DB", "CACHE"]
```

Two operations can enter the protected section at once. A failing task can cancel its siblings in a TaskGroup. Choose whether the whole operation should fail or individual checks should report errors. In an existing async endpoint use await directly. For large workloads use a bounded queue so pending tasks also stay limited.

| Problem | Choose | Reason |
|---|---|---|
| Many HTTP waits | Async client with timeouts | Other requests progress during waits |
| Blocking library | Bounded thread pool | Keeps blocking work off the event loop |
| Heavy pure Python calculations | Process workers | Workers can compute in parallel |

## Practice and interview check

- Change the threshold to 811. Expect zero matches.
- Pass a broken row and iterate the result. Expect a ValueError containing the line number. Errors appear when iteration begins.
- Explain why a mutable default argument can leak state across calls. Python evaluates defaults once when defining a function. Use None and construct a fresh collection inside.
- Split parsing and reporting into separate modules. Inject the input stream so tests need no production logs.
