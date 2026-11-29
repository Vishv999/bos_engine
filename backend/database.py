import sqlite3
import datetime

DB_NAME = "bos_local_data.db"

def init_db():
    """Creates the gas_shift_logs table if it doesn't exist yet."""
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS gas_shift_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            max_intensity REAL,
            avg_intensity REAL,
            status TEXT
        )
    ''')
    conn.commit()
    conn.close()

def log_gas_shift(max_val, avg_val):
    """Logs the data only if a significant gas disturbance is detected."""
    # Threshold: Only save to database if the optical flow shift is notable
    if max_val > 2.0:  
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Label the severity of the gas leak/heat wave
        status = "High Disturbance" if max_val > 5.0 else "Minor Shift"
        
        c.execute('''
            INSERT INTO gas_shift_logs (timestamp, max_intensity, avg_intensity, status)
            VALUES (?, ?, ?, ?)
        ''', (timestamp, float(max_val), float(avg_val), status))
        
        conn.commit()
        conn.close()
        print(f"[{timestamp}] DB Logged: {status} | Max: {max_val:.2f}")
