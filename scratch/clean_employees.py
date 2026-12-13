import sqlite3

conn = sqlite3.connect('server/smartwork.db')
cur = conn.cursor()

# Get the latest real embedding for Amrisha
cur.execute("SELECT emp_id, name, role, department, workstation, embedding FROM employees WHERE name LIKE '%Amrisha%' ORDER BY emp_id DESC LIMIT 1")
row = cur.fetchone()
print("Found Amrisha record:", row[:5] if row else None)

# Delete all dummy seed employees (Alex Rivera, Sarah Chen, Marcus Brody, Elena Rostova)
cur.execute("DELETE FROM employees WHERE emp_id IN ('EMP001', 'EMP002', 'EMP003', 'EMP004')")
# Delete duplicate Amrisha if multiple
cur.execute("DELETE FROM employees WHERE name LIKE '%Amrisha%' AND emp_id != ?", (row[0],) if row else ('',))

# Ensure the remaining record has clean workstation WS-01
if row:
    cur.execute("UPDATE employees SET workstation = 'WS-01', role = 'AI' WHERE emp_id = ?", (row[0],))

conn.commit()

# Print current employees
cur.execute("SELECT emp_id, name, role, department, workstation, face_enrolled, (embedding IS NOT NULL) as has_emb FROM employees")
print("Clean registered employees in DB:")
for r in cur.fetchall():
    print(r)

conn.close()
