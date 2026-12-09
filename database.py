import sqlite3
from datetime import datetime 

class CarParkDB:
    def __init__(self, db_path="ANPR.db"):
        self.db_path = db_path
        self.init_DB()

    #Helpers
    @staticmethod
    def _normalise(plate):
        return plate.replace(" ", "").upper()

    @staticmethod
    def _now():
        return datetime.now().isoformat()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    #Database tables
    def init_DB(self):
        conn = self._get_connection()
        with conn:
            conn.execute("""
                            CREATE TABLE IF NOT EXISTS students (
                                student_id INTEGER PRIMARY KEY,
                                student_first_name TEXT NOT NULL,
                                student_last_name TEXT NOT NULL
                            )
                        """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS vehicles (
                    plate TEXT PRIMARY KEY,
                    is_banned INTEGER NOT NULL DEFAULT 0,
                    student_id INTEGER,
                    reason TEXT,
                    updated_at TEXT,
                    FOREIGN KEY (student_id) REFERENCES students(student_id)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ban_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT NOT NULL,
                    action TEXT NOT NULL,   -- 'ban' or 'unban'
                    reason TEXT,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (plate) REFERENCES vehicles(plate)
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS actions (
                    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plate TEXT NOT NULL,
                    action TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
            """)
        conn.close()

    #Operations
    def is_banned(self, plate):
        conn = self._get_connection()
        plate = self._normalise(plate)
        row = conn.execute("SELECT is_banned FROM vehicles WHERE plate = ?", (plate,)).fetchone()
        conn.close()
        return bool(row and row["is_banned"])

    def ban(self, plate, reason, student_first_name, student_last_name, student_id):
        plate = self._normalise(plate)
        now = self._now()
        conn = self._get_connection()
        with conn:
            conn.execute("""
                INSERT INTO students (student_id, student_first_name, student_last_name)
                VALUES (?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    student_first_name = excluded.student_first_name,
                    student_last_name = excluded.student_last_name
            """, (student_id, student_first_name, student_last_name))
            conn.execute("""
                INSERT INTO vehicles (plate, is_banned, student_id, reason, updated_at)
                VALUES (?, 1, ?, ?, ?)
                ON CONFLICT(plate) DO UPDATE SET
                    is_banned = 1,
                    student_id = excluded.student_id,
                    reason = excluded.reason,
                    updated_at = excluded.updated_at
            """, (plate, student_id, reason, now))
            conn.execute("""
                INSERT INTO ban_events (plate, action, reason, timestamp)
                VALUES (?, 'ban', ?, ?)
            """, (plate, reason, now))
        conn.close()

    def unban(self, plate):
        plate = self._normalise(plate)
        now = self._now()
        conn = self._get_connection()
        with conn:
            conn.execute("""
                UPDATE vehicles SET is_banned = 0, reason = NULL, updated_at = ?
                WHERE plate = ?
            """, (now, plate))
            conn.execute("""
                INSERT INTO ban_events (plate, action, timestamp)
                VALUES (?, 'unban', ?)
            """, (plate, now))
        conn.close()

    def add_vehicle(self, plate, student_id, student_first_name, student_last_name):
        plate = self._normalise(plate)
        now = self._now()
        conn = self._get_connection()
        with conn:
            existing = conn.execute("""
                SELECT plate FROM vehicles WHERE plate = ?
            """, (plate,)).fetchone()
            conn.execute("""
                INSERT INTO students (student_id, student_first_name, student_last_name)
                VALUES (?, ?, ?)
                ON CONFLICT(student_id) DO UPDATE SET
                    student_first_name = excluded.student_first_name,
                    student_last_name = excluded.student_last_name
            """, (student_id, student_first_name, student_last_name))
            conn.execute("""
                INSERT INTO vehicles (plate, is_banned, student_id, updated_at)
                VALUES (?, 0, ?, ?)
                ON CONFLICT(plate) DO UPDATE SET
                    student_id = excluded.student_id,
                    updated_at = excluded.updated_at
            """, (plate, student_id, now))

            if existing:
                action = "Update Vehicle"
            else:
                action = "Add Vehicle"

            conn.execute("""
                INSERT INTO actions (plate, action, timestamp)
                VALUES (?, ?, ?)
            """, (plate, action, now))
        conn.close()

    def add_upload_action(self, plate):
        plate = self._normalise(plate)
        now = self._now()
        conn = self._get_connection()
        with conn:
            conn.execute("""
                INSERT INTO actions (plate, action, timestamp)
                VALUES (?, 'Upload', ?)
            """, (plate, now))
        conn.close()

    def get_details(self, plate):
        conn = self._get_connection()
        plate = self._normalise(plate)
        row = conn.execute("""
            SELECT vehicles.plate, vehicles.is_banned, vehicles.student_id, vehicles.reason, vehicles.updated_at, students.student_first_name, students.student_last_name
            FROM vehicles
            LEFT JOIN students ON vehicles.student_id = students.student_id
            WHERE vehicles.plate = ?
        """, (plate,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def get_vehicle_details(self):
        #gets all vehicles in the database, ordered by plates
        conn = self._get_connection()
        rows = conn.execute("""
            SELECT vehicles.plate, vehicles.is_banned, vehicles.student_id, vehicles.updated_at, students.student_first_name, students.student_last_name
            FROM vehicles
            LEFT JOIN students ON vehicles.student_id = students.student_id
            ORDER BY vehicles.plate
        """).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_vehicle_history(self, plate):
        #kind of realising now I mislabelled this, would be history for a specific plate
        #changed now for a specific plate - its a little tricky to see my vision sorry
        conn = self._get_connection()
        plate = self._normalise(plate)
        rows = conn.execute("SELECT action, reason, timestamp FROM ban_events WHERE plate = ? ORDER BY timestamp DESC", (plate,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def recent_events(self, limit=50):
        #DB-wide history (every plate), most recent first - the history tab
        conn = self._get_connection()
        rows = conn.execute("""
                            SELECT plate, action, timestamp
                            FROM ban_events
                            UNION ALL
                            SELECT plate, action, timestamp
                            FROM actions
                            ORDER BY timestamp DESC
                            LIMIT ?
                        """, (limit,)).fetchall()
        conn.close()
        return [dict(r) for r in rows]