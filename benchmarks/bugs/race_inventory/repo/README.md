# inventory-service (demo)

Async, all-or-nothing order reservations over an in-memory store with a
write-ahead persistence backend.

Bug report: during a flash sale we sold more units than we had. `available()`
went negative in production. Run `python -m pytest -q` to reproduce.
