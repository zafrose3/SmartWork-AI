import sqlite3

conn = sqlite3.connect('server/smartwork.db')
cur = conn.cursor()

# Merge EMP005 logs into EMP006
cur.execute("UPDATE activity_logs SET emp_id = 'EMP006' WHERE emp_id = 'EMP005'")
try:
    cur.execute("UPDATE telemetry_events SET emp_id = 'EMP006' WHERE emp_id = 'EMP005'")
except Exception:
    pass

# Delete dummy logs for sample employees
cur.execute("DELETE FROM activity_logs WHERE emp_id IN ('EMP001', 'EMP002', 'EMP003', 'EMP004')")
try:
    cur.execute("DELETE FROM telemetry_events WHERE emp_id IN ('EMP001', 'EMP002', 'EMP003', 'EMP004')")
except Exception:
    pass

conn.commit()

cur.execute("SELECT emp_id, COUNT(*) as cnt, SUM(duration_sec) as total_dur FROM activity_logs GROUP BY emp_id")
print("Cleaned Activity Logs:")
for r in cur.fetchall():
    print(r)

conn.close()
