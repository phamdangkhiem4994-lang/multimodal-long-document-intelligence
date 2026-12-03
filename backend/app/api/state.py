"""Durable application state; independent of retrieval/model implementations."""
import json
import hashlib
import secrets
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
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
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS guest_sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspaces (
                    workspace_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS workspace_documents (
                    workspace_id TEXT NOT NULL,
                    document_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    PRIMARY KEY (workspace_id, document_id)
                );
                CREATE TABLE IF NOT EXISTS workspace_rounds (
                    round_id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, question TEXT NOT NULL,
                    created_at TEXT NOT NULL, status TEXT NOT NULL, synthesis TEXT, error TEXT, resolved_question TEXT
                );
                CREATE TABLE IF NOT EXISTS workspace_round_results (
                    round_id TEXT NOT NULL, ordinal INTEGER NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY (round_id, ordinal)
                );
                CREATE TABLE IF NOT EXISTS knowledge_entries (
                    entry_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    document_id TEXT,
                    source_query_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS app_settings (
                    user_id TEXT NOT NULL,
                    setting_key TEXT NOT NULL,
                    setting_value TEXT NOT NULL,
                    PRIMARY KEY (user_id, setting_key)
                );
                CREATE INDEX IF NOT EXISTS idx_history_created_at ON history(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_knowledge_user_updated ON knowledge_entries(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_workspaces_user_updated ON workspaces(user_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_workspace_rounds_created ON workspace_rounds(workspace_id, created_at);
            ''')
            columns = {row[1] for row in db.execute('PRAGMA table_info(users)')}
            if 'bio' not in columns:
                db.execute("ALTER TABLE users ADD COLUMN bio TEXT NOT NULL DEFAULT ''")
            if 'avatar' not in columns:
                db.execute("ALTER TABLE users ADD COLUMN avatar TEXT NOT NULL DEFAULT ''")
            round_columns = {row[1] for row in db.execute('PRAGMA table_info(workspace_rounds)')}
            if 'resolved_question' not in round_columns:
                db.execute('ALTER TABLE workspace_rounds ADD COLUMN resolved_question TEXT')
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

    def answer_evidence(self, document_id, query_id, evidence_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT answer FROM history WHERE query_id=? AND document_id=?',
                             (query_id, document_id)).fetchone()
        if row is None:
            return None
        return next((item for item in json.loads(row[0]).get('evidence', [])
                     if item.get('document_id') == document_id
                     and item.get('evidence_id') == evidence_id), None)

    def all_history(self, search='', limit=100):
        search_term = f"%{search.strip()}%"
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                'SELECT query_id,document_id,question,answer,created_at FROM history '
                'WHERE (? = \'%%\' OR question LIKE ? OR answer LIKE ?) '
                'ORDER BY created_at DESC LIMIT ?',
                (search_term if search.strip() else '%%', search_term, search_term, limit),
            ).fetchall()
        return [
            {
                'query_id': row[0],
                'document_id': row[1],
                'question': row[2],
                'answer': json.loads(row[3]),
                'created_at': row[4],
            }
            for row in rows
        ]

    @staticmethod
    def _password_hash(password):
        salt = secrets.token_bytes(16)
        digest = hashlib.scrypt(password.encode('utf-8'), salt=salt, n=2**14, r=8, p=1)
        return f"scrypt$16384$8$1${salt.hex()}${digest.hex()}"

    @staticmethod
    def _verify_password(password, encoded):
        try:
            algorithm, n, r, p, salt_hex, digest_hex = encoded.split('$')
            if algorithm != 'scrypt':
                return False
            digest = hashlib.scrypt(
                password.encode('utf-8'), salt=bytes.fromhex(salt_hex),
                n=int(n), r=int(r), p=int(p),
            )
            return secrets.compare_digest(digest.hex(), digest_hex)
        except (ValueError, TypeError):
            return False

    @staticmethod
    def _public_user(row):
        return {'user_id': row[0], 'email': row[1], 'display_name': row[2], 'created_at': row[3], 'bio': row[4], 'avatar': row[5]}

    def has_account(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute('SELECT 1 FROM users LIMIT 1').fetchone() is not None

    def primary_account_id(self):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT user_id FROM users ORDER BY rowid LIMIT 1').fetchone()
        return row[0] if row else None

    def create_account(self, email, display_name, password):
        now = datetime.now(timezone.utc).isoformat()
        identity = uuid4().hex
        with closing(sqlite3.connect(self.path)) as db:
            try:
                db.execute(
                    'INSERT INTO users (user_id,email,display_name,password_hash,created_at,updated_at) VALUES (?,?,?,?,?,?)',
                    (identity, email.strip().lower(), display_name.strip(), self._password_hash(password), now, now),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError('Email này đã được đăng ký.') from exc
            db.commit()
        return identity

    def create_session(self, email, password):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                'SELECT user_id,email,display_name,password_hash,created_at,bio,avatar FROM users WHERE email=? COLLATE NOCASE',
                (email.strip(),),
            ).fetchone()
            if row is None or not self._verify_password(password, row[3]):
                return None
            token = secrets.token_urlsafe(32)
            now = datetime.now(timezone.utc)
            db.execute(
                'INSERT INTO sessions VALUES (?,?,?,?)',
                (hashlib.sha256(token.encode()).hexdigest(), row[0], now.isoformat(),
                 (now + timedelta(days=30)).isoformat()),
            )
            db.commit()
        return {'token': token, 'user': self._public_user((row[0], row[1], row[2], row[4], row[5], row[6]))}

    @staticmethod
    def _guest_user(user_id, created_at):
        return dict(user_id=user_id, created_at=created_at, display_name='Khách',
                    email='', bio='', avatar='', is_guest=True)

    def create_guest_session(self):
        user_id = uuid4().hex
        token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                'INSERT INTO guest_sessions VALUES (?,?,?,?)',
                (hashlib.sha256(token.encode()).hexdigest(), user_id, now.isoformat(),
                 (now + timedelta(days=30)).isoformat()),
            )
            db.commit()
        return {'token': token, 'user': self._guest_user(user_id, now.isoformat())}

    def user_for_token(self, token):
        if not token:
            return None
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                'SELECT users.user_id,users.email,users.display_name,users.created_at,users.bio,users.avatar '
                'FROM sessions JOIN users ON users.user_id=sessions.user_id '
                'WHERE sessions.token_hash=? AND sessions.expires_at>?',
                (token_hash, now),
            ).fetchone()
            if row:
                return self._public_user(row)
            guest = db.execute(
                'SELECT user_id,created_at FROM guest_sessions WHERE token_hash=? AND expires_at>?',
                (token_hash, now),
            ).fetchone()
        return self._guest_user(*guest) if guest else None

    def delete_session(self, token):
        if not token:
            return
        token_hash = hashlib.sha256(token.encode()).hexdigest()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('DELETE FROM sessions WHERE token_hash=?', (token_hash,))
            db.execute('DELETE FROM guest_sessions WHERE token_hash=?', (token_hash,))
            db.commit()

    def update_profile(self, user_id, email, display_name, bio=None, avatar=None):
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                'UPDATE users SET email=?,display_name=?,bio=COALESCE(?,bio),avatar=COALESCE(?,avatar),updated_at=? WHERE user_id=?',
                (email.strip().lower(), display_name.strip(), bio, avatar, now, user_id),
            )
            db.commit()
            row = db.execute(
                'SELECT user_id,email,display_name,created_at,bio,avatar FROM users WHERE user_id=?',
                (user_id,),
            ).fetchone()
        return self._public_user(row) if row else None

    def update_password(self, user_id, current_password, new_password):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute('SELECT password_hash FROM users WHERE user_id=?', (user_id,)).fetchone()
            if row is None or not self._verify_password(current_password, row[0]):
                return False
            db.execute(
                'UPDATE users SET password_hash=?,updated_at=? WHERE user_id=?',
                (self._password_hash(new_password), datetime.now(timezone.utc).isoformat(), user_id),
            )
            db.execute('DELETE FROM sessions WHERE user_id=?', (user_id,))
            db.commit()
        return True

    def settings(self, user_id):
        defaults = {'language': 'vi', 'theme': 'light', 'default_top_k': 5, 'auto_save_notes': True,
                    'reader_zoom': 100, 'restore_reading_page': True, 'note_sort': 'recent'}
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                'SELECT setting_key,setting_value FROM app_settings WHERE user_id=?', (user_id,),
            ).fetchall()
        for key, value in rows:
            try:
                defaults[key] = json.loads(value)
            except json.JSONDecodeError:
                continue
        return defaults

    def save_settings(self, user_id, values):
        with closing(sqlite3.connect(self.path)) as db:
            for key, value in values.items():
                db.execute(
                    'INSERT OR REPLACE INTO app_settings VALUES (?,?,?)',
                    (user_id, key, json.dumps(value, ensure_ascii=False)),
                )
            db.commit()
        return self.settings(user_id)

    def workspaces(self, user_id):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                'SELECT w.workspace_id,w.name,w.description,w.created_at,w.updated_at,COUNT(wd.document_id) '
                'FROM workspaces w LEFT JOIN workspace_documents wd ON wd.workspace_id=w.workspace_id '
                'WHERE w.user_id=? GROUP BY w.workspace_id ORDER BY w.updated_at DESC',
                (user_id,),
            ).fetchall()
        return [
            {'workspace_id': r[0], 'name': r[1], 'description': r[2], 'created_at': r[3],
             'updated_at': r[4], 'document_count': r[5]}
            for r in rows
        ]

    def workspace(self, user_id, workspace_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                'SELECT workspace_id,name,description,created_at,updated_at FROM workspaces '
                'WHERE workspace_id=? AND user_id=?', (workspace_id, user_id),
            ).fetchone()
            if row is None:
                return None
            documents = [item[0] for item in db.execute(
                'SELECT document_id FROM workspace_documents WHERE workspace_id=? ORDER BY created_at DESC',
                (workspace_id,),
            ).fetchall()]
        return {'workspace_id': row[0], 'name': row[1], 'description': row[2],
                'created_at': row[3], 'updated_at': row[4], 'document_ids': documents}

    def create_workspace(self, user_id, name, description=''):
        identity = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                'INSERT INTO workspaces VALUES (?,?,?,?,?,?)',
                (identity, user_id, name.strip(), description.strip(), now, now),
            )
            db.commit()
        return self.workspace(user_id, identity)

    def update_workspace(self, user_id, workspace_id, name, description):
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            cursor = db.execute(
                'UPDATE workspaces SET name=?,description=?,updated_at=? WHERE workspace_id=? AND user_id=?',
                (name.strip(), description.strip(), now, workspace_id, user_id),
            )
            db.commit()
            if cursor.rowcount == 0:
                return None
        return self.workspace(user_id, workspace_id)

    def delete_workspace(self, user_id, workspace_id):
        with closing(sqlite3.connect(self.path)) as db:
            owned_workspace = 'SELECT workspace_id FROM workspaces WHERE workspace_id=? AND user_id=?'
            db.execute(
                'DELETE FROM workspace_round_results WHERE round_id IN (SELECT round_id FROM workspace_rounds '
                f'WHERE workspace_id IN ({owned_workspace}))', (workspace_id, user_id),
            )
            db.execute(f'DELETE FROM workspace_rounds WHERE workspace_id IN ({owned_workspace})', (workspace_id, user_id))
            db.execute(
                'DELETE FROM workspace_documents WHERE workspace_id=? AND workspace_id IN '
                '(SELECT workspace_id FROM workspaces WHERE user_id=?)', (workspace_id, user_id),
            )
            cursor = db.execute(
                'DELETE FROM workspaces WHERE workspace_id=? AND user_id=?', (workspace_id, user_id),
            )
            db.commit()
        return cursor.rowcount > 0

    def start_workspace_round(self, user_id, workspace_id, question, resolved_question=None):
        identity = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            cursor = db.execute(
                "INSERT INTO workspace_rounds (round_id, workspace_id, question, created_at, status, resolved_question) "
                "SELECT ?,workspace_id,?,?,'running',? FROM workspaces WHERE user_id=? AND workspace_id=?",
                (identity, question, now, resolved_question, user_id, workspace_id),
            )
            db.commit()
            return identity if cursor.rowcount else None

    def save_workspace_round_result(self, round_id, ordinal, result):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "INSERT INTO workspace_round_results SELECT ?,?,? WHERE EXISTS "
                "(SELECT 1 FROM workspace_rounds WHERE round_id=? AND status='running')",
                (round_id, ordinal, json.dumps(result, ensure_ascii=False), round_id),
            )
            db.commit()

    def finish_workspace_round(self, round_id, status, synthesis=None, error=None):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                "UPDATE workspace_rounds SET status=?,synthesis=?,error=? WHERE round_id=? AND status='running'",
                (status, json.dumps(synthesis, ensure_ascii=False) if synthesis is not None else None, error, round_id),
            )
            db.commit()

    def recover_interrupted_workspace_rounds(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("UPDATE workspace_rounds SET status='interrupted' WHERE status='running'")
            db.commit()

    def workspace_rounds(self, user_id, workspace_id):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                'SELECT r.round_id,r.question,r.created_at,r.status,r.synthesis,r.error,r.resolved_question,result.payload '
                'FROM workspace_rounds AS r JOIN workspaces AS w ON w.workspace_id=r.workspace_id '
                'LEFT JOIN workspace_round_results AS result ON result.round_id=r.round_id '
                'WHERE w.workspace_id=? AND w.user_id=? ORDER BY r.created_at,r.rowid,result.ordinal',
                (workspace_id, user_id),
            ).fetchall()
        rounds = {}
        for identity, question, created_at, status, synthesis, error, resolved_question, result in rows:
            if identity not in rounds:
                rounds[identity] = {'round_id': identity, 'question': question, 'created_at': created_at,
                                    'status': status, 'synthesis': json.loads(synthesis) if synthesis else None,
                                    'error': error, 'resolved_question': resolved_question, 'results': []}
            if result:
                rounds[identity]['results'].append(json.loads(result))
        return list(rounds.values())

    def workspace_followup_context(self, user_id, workspace_id):
        """Read the latest completed answer with sources, without hydrating the history."""
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT r.round_id,COALESCE(r.resolved_question,r.question),r.synthesis "
                "FROM workspace_rounds AS r JOIN workspaces AS w ON w.workspace_id=r.workspace_id "
                "WHERE w.workspace_id=? AND w.user_id=? AND r.status='complete' AND r.synthesis IS NOT NULL "
                "ORDER BY r.created_at DESC,r.rowid DESC", (workspace_id, user_id),
            )
            for round_id, question, raw_synthesis in rows:
                synthesis = json.loads(raw_synthesis)
                if not synthesis.get('supported_document_ids'):
                    continue
                results = db.execute('SELECT payload FROM workspace_round_results WHERE round_id=?', (round_id,))
                document_ids = [json.loads(row[0])['document_id'] for row in results]
                return {'question': question, 'comparisons': synthesis.get('comparisons', []),
                        'document_ids': document_ids}
        return None

    def attach_document(self, user_id, workspace_id, document_id):
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            exists = db.execute(
                'SELECT 1 FROM workspaces WHERE workspace_id=? AND user_id=?', (workspace_id, user_id),
            ).fetchone()
            if not exists:
                return False
            db.execute(
                'INSERT OR IGNORE INTO workspace_documents VALUES (?,?,?)',
                (workspace_id, document_id, now),
            )
            db.execute('UPDATE workspaces SET updated_at=? WHERE workspace_id=?', (now, workspace_id))
            db.commit()
        return True

    def detach_document(self, user_id, workspace_id, document_id):
        with closing(sqlite3.connect(self.path)) as db:
            cursor = db.execute(
                'DELETE FROM workspace_documents WHERE workspace_id=? AND document_id=? AND workspace_id IN '
                '(SELECT workspace_id FROM workspaces WHERE user_id=?)',
                (workspace_id, document_id, user_id),
            )
            db.commit()
        return cursor.rowcount > 0

    def knowledge_entries(self, user_id, search=''):
        term = f"%{search.strip()}%"
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                'SELECT entry_id,title,content,document_id,source_query_id,created_at,updated_at '
                'FROM knowledge_entries WHERE user_id=? AND (?=\'%%\' OR title LIKE ? OR content LIKE ?) '
                'ORDER BY updated_at DESC',
                (user_id, term if search.strip() else '%%', term, term),
            ).fetchall()
        return [
            {'entry_id': r[0], 'title': r[1], 'content': r[2], 'document_id': r[3],
             'source_query_id': r[4], 'created_at': r[5], 'updated_at': r[6]}
            for r in rows
        ]

    def create_knowledge_entry(self, user_id, title, content, document_id=None, source_query_id=None):
        identity = uuid4().hex
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            db.execute(
                'INSERT INTO knowledge_entries VALUES (?,?,?,?,?,?,?,?)',
                (identity, user_id, title.strip(), content.strip(), document_id, source_query_id, now, now),
            )
            db.commit()
        return next(item for item in self.knowledge_entries(user_id) if item['entry_id'] == identity)

    def update_knowledge_entry(self, user_id, entry_id, title, content):
        now = datetime.now(timezone.utc).isoformat()
        with closing(sqlite3.connect(self.path)) as db:
            cursor = db.execute(
                'UPDATE knowledge_entries SET title=?,content=?,updated_at=? WHERE entry_id=? AND user_id=?',
                (title.strip(), content.strip(), now, entry_id, user_id),
            )
            db.commit()
            if cursor.rowcount == 0:
                return None
        return next(item for item in self.knowledge_entries(user_id) if item['entry_id'] == entry_id)

    def delete_knowledge_entry(self, user_id, entry_id):
        with closing(sqlite3.connect(self.path)) as db:
            cursor = db.execute(
                'DELETE FROM knowledge_entries WHERE entry_id=? AND user_id=?', (entry_id, user_id),
            )
            db.commit()
        return cursor.rowcount > 0

    def dashboard_counts(self, user_id):
        with closing(sqlite3.connect(self.path)) as db:
            return {
                'query_count': db.execute('SELECT COUNT(*) FROM history').fetchone()[0],
                'workspace_count': db.execute('SELECT COUNT(*) FROM workspaces WHERE user_id=?', (user_id,)).fetchone()[0],
                'knowledge_count': db.execute('SELECT COUNT(*) FROM knowledge_entries WHERE user_id=?', (user_id,)).fetchone()[0],
            }

    def save_job(self, job):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute('INSERT OR REPLACE INTO jobs VALUES (?,?)',
                       (job['job_id'], json.dumps(job, ensure_ascii=False)))
            db.commit()

    def active_reindex_job(self, document_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT payload FROM jobs WHERE json_extract(payload, '$.reindex_document_id')=? "
                "AND json_extract(payload, '$.stage') IN ('queued','parsing','indexing','saving') LIMIT 1",
                (document_id,),
            ).fetchone()
        return json.loads(row[0]) if row else None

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
