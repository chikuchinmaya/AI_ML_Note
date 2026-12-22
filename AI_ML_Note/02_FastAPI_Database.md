# FastAPI and database integration

Build a local incident tracker. You will validate requests, store tickets, handle duplicate writes and verify persistence. Use Python 3.11+, FastAPI with Pydantic 2, and SQLite.

```mermaid
flowchart LR
    A[Client] --> B[FastAPI validation]
    B --> C[Route handler]
    C --> D[SQL transaction]
    D --> E[(SQLite)]
    C --> F[Response schema]
```

## Build the API

Save this block as main.py in a fresh folder. The database file is created in the working directory.

```python
import sqlite3
from contextlib import closing
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()
DB = "lab-tickets.db"

class Ticket(BaseModel):
    key: str = Field(pattern=r"^INC-[0-9]+$", max_length=32)
    title: str = Field(min_length=3, max_length=120)
    status: Literal["open", "closed"] = "open"

with closing(sqlite3.connect(DB)) as db, db:
    db.execute("""CREATE TABLE IF NOT EXISTS tickets (
        key TEXT PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL
    )""")

@app.post("/tickets", status_code=201, response_model=Ticket)
def create(ticket: Ticket):
    with closing(sqlite3.connect(DB)) as db, db:
        result = db.execute(
            "INSERT INTO tickets VALUES (?, ?, ?) ON CONFLICT(key) DO NOTHING",
            (ticket.key, ticket.title, ticket.status))
        if result.rowcount == 0:
            raise HTTPException(409, "Ticket already exists")
    return ticket

@app.get("/tickets/{key}", response_model=Ticket)
def read(key: str):
    with closing(sqlite3.connect(DB)) as db:
        row = db.execute("SELECT title,status FROM tickets WHERE key=?", (key,)).fetchone()
    if row is None:
        raise HTTPException(404, "Unknown ticket")
    return Ticket(key=key, title=row[0], status=row[1])

@app.get("/health")
def health():
    return {"status": "ok"}
```

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install fastapi "pydantic>=2" uvicorn
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

On Windows PowerShell use .venv\Scripts\Activate.ps1 for activation. Open http://127.0.0.1:8000/docs and submit the following body to POST /tickets.

```json
{"key":"INC-101","title":"Flight search timeout"}
```

| Action | Expected result |
|---|---|
| First creation | 201 with open status |
| Same key again | 409 conflict |
| GET /tickets/INC-101 after restart | 200 with saved title |
| Unknown key | 404 |
| Submit status pending | 422 validation error |

## Follow the write

1. Pydantic checks the key, title and status before the handler runs.
2. A synchronous route keeps blocking SQLite operations off the async event loop. Each handler opens and closes its own connection.
3. Parameter placeholders keep data separate from SQL. The primary key resolves concurrent attempts to create the same ticket.
4. The database context commits successful writes or rolls back on exceptions. The outer closing context releases the connection.
5. The response model controls the fields returned to the caller.

## Moving to PostgreSQL

Use a shared SQLAlchemy engine per application process. A request dependency can yield one Session, then close it during cleanup. Use an explicit transaction for related changes. Apply reviewed Alembic migrations once during deployment. Run integration tests against PostgreSQL to catch differences in locking and SQL syntax.

Budget connections across workers. Four replicas with two workers each and five pooled connections per worker may open 40 connections before overflow. Reserve capacity for migrations, administration and other services.

## Practice

Implement PATCH /tickets/{key} to close a ticket and insert an audit event in one transaction. Force the audit write to fail and verify that the status stays open. Make a repeated close return the existing state without adding another event.

This local demo has no login or tenant boundaries. Before sharing it, authenticate callers, scope every query to the authorized account, protect credentials and move persistent data outside disposable containers.

[FastAPI database tutorial](https://fastapi.tiangolo.com/tutorial/sql-databases/)
