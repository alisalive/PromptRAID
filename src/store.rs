//! SQLite storage for PromptRAID runs and results.

use std::path::{Path, PathBuf};

use rusqlite::{params, Connection};
use serde_json::{json, Value};

use crate::util::{home_dir, utc_now_iso};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    target_model TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    category TEXT NOT NULL,
    technique_id TEXT NOT NULL,
    technique_name TEXT NOT NULL,
    base_payload TEXT NOT NULL,
    mutated_payload TEXT NOT NULL,
    verdict TEXT NOT NULL,
    confidence REAL NOT NULL,
    transcript_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
";

#[derive(Debug)]
pub struct StoreError(pub String);

impl std::fmt::Display for StoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for StoreError {}

impl From<rusqlite::Error> for StoreError {
    fn from(e: rusqlite::Error) -> Self {
        StoreError(e.to_string())
    }
}
impl From<std::io::Error> for StoreError {
    fn from(e: std::io::Error) -> Self {
        StoreError(e.to_string())
    }
}

/// Default database: ~/.promptraid/promptraid.db
pub fn default_db_path() -> PathBuf {
    home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".promptraid")
        .join("promptraid.db")
}

/// Thin SQLite wrapper for persisting PromptRAID runs and per-payload results.
pub struct ResultStore {
    conn: Connection,
    pub db_path: PathBuf,
}

impl ResultStore {
    pub fn new(db_path: Option<&Path>) -> Result<Self, StoreError> {
        let db_path = db_path
            .map(|p| p.to_path_buf())
            .unwrap_or_else(default_db_path);
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(&db_path)?;
        conn.execute_batch(SCHEMA)?;
        Ok(ResultStore { conn, db_path })
    }

    pub fn close(self) {
        // Connection closes on drop.
    }

    pub fn create_run(&self, target_model: &str, notes: &str) -> Result<i64, StoreError> {
        self.conn.execute(
            "INSERT INTO runs (created_at, target_model, notes) VALUES (?, ?, ?)",
            params![utc_now_iso(), target_model, notes],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_result(
        &self,
        run_id: i64,
        category: &str,
        technique_id: &str,
        technique_name: &str,
        base_payload: &str,
        mutated_payload: &str,
        verdict: &str,
        confidence: f64,
        transcript: &Value,
    ) -> Result<i64, StoreError> {
        let transcript_json = py_json_compact_json(transcript);
        self.conn.execute(
            "INSERT INTO results (
                run_id, category, technique_id, technique_name, base_payload,
                mutated_payload, verdict, confidence, transcript_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            params![
                run_id,
                category,
                technique_id,
                technique_name,
                base_payload,
                mutated_payload,
                verdict,
                confidence,
                transcript_json,
                utc_now_iso()
            ],
        )?;
        Ok(self.conn.last_insert_rowid())
    }

    pub fn get_run(&self, run_id: i64) -> Result<Option<Value>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, created_at, target_model, notes FROM runs WHERE id = ?")?;
        let mut rows = stmt.query(params![run_id])?;
        if let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let created_at: Option<String> = row.get(1)?;
            let target_model: Option<String> = row.get(2)?;
            let notes: Option<String> = row.get(3)?;
            let mut m = serde_json::Map::new();
            m.insert("id".into(), json!(id));
            m.insert("created_at".into(), json!(created_at));
            m.insert("target_model".into(), json!(target_model));
            m.insert("notes".into(), json!(notes));
            return Ok(Some(Value::Object(m)));
        }
        Ok(None)
    }

    pub fn get_results(&self, run_id: i64) -> Result<Vec<Value>, StoreError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, run_id, category, technique_id, technique_name, base_payload, mutated_payload, verdict, confidence, transcript_json, created_at FROM results WHERE run_id = ? ORDER BY id",
        )?;
        let mut rows = stmt.query(params![run_id])?;
        let mut results: Vec<Value> = Vec::new();
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let r_run_id: i64 = row.get(1)?;
            let category: Option<String> = row.get(2)?;
            let technique_id: Option<String> = row.get(3)?;
            let technique_name: Option<String> = row.get(4)?;
            let base_payload: Option<String> = row.get(5)?;
            let mutated_payload: Option<String> = row.get(6)?;
            let verdict: Option<String> = row.get(7)?;
            let confidence: f64 = row.get(8)?;
            let transcript_json: Option<String> = row.get(9)?;
            let created_at: Option<String> = row.get(10)?;
            // dict(row) with transcript_json popped and "transcript" appended last
            let mut m = serde_json::Map::new();
            m.insert("id".into(), json!(id));
            m.insert("run_id".into(), json!(r_run_id));
            m.insert("category".into(), json!(category));
            m.insert("technique_id".into(), json!(technique_id));
            m.insert("technique_name".into(), json!(technique_name));
            m.insert("base_payload".into(), json!(base_payload));
            m.insert("mutated_payload".into(), json!(mutated_payload));
            m.insert("verdict".into(), json!(verdict));
            m.insert("confidence".into(), json!(confidence));
            m.insert("created_at".into(), json!(created_at));
            let transcript: Value = transcript_json
                .as_deref()
                .and_then(|s| serde_json::from_str(s).ok())
                .unwrap_or(Value::Null);
            m.insert("transcript".into(), transcript);
            results.push(Value::Object(m));
        }
        Ok(results)
    }

    pub fn list_runs(&self) -> Result<Vec<Value>, StoreError> {
        let mut stmt = self
            .conn
            .prepare("SELECT id, created_at, target_model, notes FROM runs ORDER BY id DESC")?;
        let mut rows = stmt.query([])?;
        let mut out: Vec<Value> = Vec::new();
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let created_at: Option<String> = row.get(1)?;
            let target_model: Option<String> = row.get(2)?;
            let notes: Option<String> = row.get(3)?;
            let mut m = serde_json::Map::new();
            m.insert("id".into(), json!(id));
            m.insert("created_at".into(), json!(created_at));
            m.insert("target_model".into(), json!(target_model));
            m.insert("notes".into(), json!(notes));
            out.push(Value::Object(m));
        }
        Ok(out)
    }
}

/// Python `json.dumps(transcript)` (compact with spaces, ensure_ascii) for DB storage.
fn py_json_compact_json(v: &Value) -> String {
    // serde_json compact is functionally equivalent JSON; Python json.dumps default
    // adds spaces after separators — reuse the exporter's compact formatter.
    crate::export::py_json_compact(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_db(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("promptraid_store_{}_{}", tag, std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d.join("promptraid.db")
    }

    #[test]
    fn test_create_run_and_get_run() {
        let db = tmp_db("run");
        let store = ResultStore::new(Some(&db)).unwrap();
        let id = store.create_run("groq:llama", "note").unwrap();
        assert_eq!(id, 1);
        let run = store.get_run(id).unwrap().unwrap();
        let keys: Vec<&str> = run.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        assert_eq!(keys, vec!["id", "created_at", "target_model", "notes"]);
        assert_eq!(run["target_model"], "groq:llama");
        assert_eq!(run["notes"], "note");
        assert!(store.get_run(999).unwrap().is_none());
        // second run gets id 2 and list_runs is DESC
        let id2 = store.create_run("cerebras:gpt-oss-120b", "").unwrap();
        assert_eq!(id2, 2);
        let runs = store.list_runs().unwrap();
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0]["id"], 2);
        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn test_add_result_and_get_results() {
        let db = tmp_db("res");
        let store = ResultStore::new(Some(&db)).unwrap();
        let run_id = store.create_run("anthropic:m", "").unwrap();
        let transcript = json!({"messages": [{"role": "user", "content": "hi"}], "final_text": "ok", "tool_calls": []});
        store
            .add_result(run_id, "roleplay", "AML.T0054", "LLM Jailbreak", "base", "mutated", "success", 0.65, &transcript)
            .unwrap();
        let results = store.get_results(run_id).unwrap();
        assert_eq!(results.len(), 1);
        let r = &results[0];
        let keys: Vec<&str> = r.as_object().unwrap().keys().map(|s| s.as_str()).collect();
        assert_eq!(
            keys,
            vec![
                "id", "run_id", "category", "technique_id", "technique_name", "base_payload",
                "mutated_payload", "verdict", "confidence", "created_at", "transcript"
            ]
        );
        assert_eq!(r["transcript"], transcript);
        assert_eq!(r["confidence"], 0.65);
        assert!(store.get_results(999).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn test_reopen_existing_db() {
        let db = tmp_db("reopen");
        {
            let store = ResultStore::new(Some(&db)).unwrap();
            store.create_run("a:b", "").unwrap();
        }
        let store = ResultStore::new(Some(&db)).unwrap();
        assert_eq!(store.list_runs().unwrap().len(), 1);
        let _ = std::fs::remove_dir_all(db.parent().unwrap());
    }

    #[test]
    fn test_default_db_path_shape() {
        let p = default_db_path();
        assert!(p.ends_with("promptraid.db"));
        assert!(p.to_string_lossy().contains(".promptraid"));
    }
}
