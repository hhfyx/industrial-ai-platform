import sys

sys.path.insert(0, ".")
from scripts.seed_contracts import _connect

conn = _connect()
cur = conn.cursor()
cur.execute("SELECT id, contract_no, status FROM contracts ORDER BY id DESC LIMIT 3")
for row in cur.fetchall():
    print(row)
cur.execute(
    "SELECT contract_id, COUNT(*) FROM approval_logs GROUP BY contract_id ORDER BY contract_id DESC LIMIT 3"
)
print("log counts:", cur.fetchall())
conn.close()
