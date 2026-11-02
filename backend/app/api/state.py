"""Durable application state; independent of retrieval/model implementations."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class AppState:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS history (
                    query_id TEXT PRIMARY KEY, document_id TEXT, question TEXT,
                    answer TEXT, created_at TEXT);
                CREATE TABLE IF NOT EXISTS archived (document_id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, payload TEXT);
            ''')
            db.commit()

    def archived(self):
        with closing(sqlite3.connect(self.path)) as db:
            return {row[0] for row in db.execute('SELECT document_id FROM archived')}

    def archive(self, document_id, restore=False):
        with closing(sqlite3.connect(self.path)) as db:
            if restore:
                db.execute('DELETE FROM archived WHERE document_id=?', (document_id,))
            else:
                db.execute('INSERT OR IGNORE INTO archived VALUES (?)', (document_id,))
            db.commit()

    def add_answer(self, document_id, question, answer):
        query_id = uuid4().hex
        answer['query_id'] = query_id
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('INSERT INTO history VALUES (?,?,?,?,?)',
                       (query_id, document_id, question, json.dumps(answer, ensure_ascii=False),
                        datetime.now(timezone.utc).isoformat()))
            db.commit()
        return query_id

    def history(self, document_id):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT query_id,question,answer,created_at FROM history '
                              'WHERE document_id=? ORDER BY created_at DESC', (document_id,)).fetchall()
        return [{'query_id': r[0], 'question': r[1], 'answer': json.loads(r[2]),
                 'created_at': r[3]} for r in rows]

    def save_job(self, job):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('INSERT OR REPLACE INTO jobs VALUES (?,?)',
                       (job['job_id'], json.dumps(job, ensure_ascii=False)))
            db.commit()

    def job(self, identity):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT payload FROM jobs WHERE job_id=?', (identity,)).fetchone()
        return json.loads(row[0]) if row else None

    def recover_interrupted_jobs(self):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute('SELECT job_id,payload FROM jobs').fetchall()
            for identity, payload in rows:
                job = json.loads(payload)
                if job['stage'] in {'queued', 'parsing', 'indexing', 'saving'}:
                    job.update(stage='failed', error='Ứng dụng dừng trước khi xử lý xong; tải lại PDF để thử lại.')
                    db.execute('UPDATE jobs SET payload=? WHERE job_id=?',
                               (json.dumps(job, ensure_ascii=False), identity))
            db.commit()
