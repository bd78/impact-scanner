//! SQLite persistence, same schema and migrations as `target_analyzer/db.py` (v3), so
//! the Python and the Rust app share one `targets.db` (docs/TECHNICAL.md §3.3).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, Row, params, params_from_iter};

use crate::images::{delete_stored_image, source_name_of};
use crate::stats::{GroupStats, Summary, summarize_groups};

pub const SCHEMA_VERSION: i64 = 3;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS sessions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    shot_date       TEXT,
    image_path      TEXT,
    source_name     TEXT,
    weapon          TEXT,
    distance        TEXT,
    ammo            TEXT,
    notes           TEXT,
    unit            TEXT NOT NULL,
    px_per_mm       REAL NOT NULL,
    n_groups        INTEGER NOT NULL DEFAULT 1,
    n_shots         INTEGER NOT NULL,
    width_mm        REAL NOT NULL,
    height_mm       REAL NOT NULL,
    diameter_mm     REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS groups (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    position    INTEGER NOT NULL,
    label       TEXT NOT NULL,
    cx_px       REAL,
    cy_px       REAL,
    r_px        REAL,
    n_shots     INTEGER NOT NULL,
    width_mm    REAL NOT NULL,
    height_mm   REAL NOT NULL,
    diameter_mm REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS impacts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    group_id    INTEGER REFERENCES groups(id) ON DELETE CASCADE,
    x_px        REAL NOT NULL,
    y_px        REAL NOT NULL,
    manual      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS settings (
    key         TEXT PRIMARY KEY,
    value       TEXT
);
";

/// One group to save: label, optional target circle (px of the stored copy), statistics
/// and impacts as (x_px, y_px, manual).
#[derive(Debug, Clone, Default)]
pub struct GroupRecord {
    pub label: String,
    pub stats: GroupStats,
    pub points_px: Vec<(f64, f64, bool)>,
    pub circle: Option<(f64, f64, f64)>,
}

/// Free-text fields of a record.
#[derive(Debug, Clone, Default)]
pub struct SessionMeta {
    pub image_path: String,
    pub source_name: String,
    pub shot_date: String,
    pub weapon: String,
    pub distance: String,
    pub ammo: String,
    pub notes: String,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SessionRow {
    pub id: i64,
    pub created_at: String,
    pub shot_date: String,
    pub image_path: String,
    pub source_name: String,
    pub weapon: String,
    pub distance: String,
    pub ammo: String,
    pub notes: String,
    pub unit: String,
    pub px_per_mm: f64,
    pub n_groups: i64,
    pub n_shots: i64,
    pub width_mm: f64,
    pub height_mm: f64,
    pub diameter_mm: f64,
}

impl SessionRow {
    /// Text of a column as Python's `str(row[col])` (None -> ""), for the record filters.
    pub fn column(&self, col: &str) -> String {
        match col {
            "id" => self.id.to_string(),
            "created_at" => self.created_at.clone(),
            "shot_date" => self.shot_date.clone(),
            "image_path" => self.image_path.clone(),
            "source_name" => self.source_name.clone(),
            "weapon" => self.weapon.clone(),
            "distance" => self.distance.clone(),
            "ammo" => self.ammo.clone(),
            "notes" => self.notes.clone(),
            "unit" => self.unit.clone(),
            "n_groups" => self.n_groups.to_string(),
            "n_shots" => self.n_shots.to_string(),
            _ => String::new(),
        }
    }

    fn from_row(r: &Row) -> rusqlite::Result<Self> {
        let text = |k: &str| -> rusqlite::Result<String> {
            Ok(r.get::<_, Option<String>>(k)?.unwrap_or_default())
        };
        Ok(Self {
            id: r.get("id")?,
            created_at: text("created_at")?,
            shot_date: text("shot_date")?,
            image_path: text("image_path")?,
            source_name: text("source_name")?,
            weapon: text("weapon")?,
            distance: text("distance")?,
            ammo: text("ammo")?,
            notes: text("notes")?,
            unit: text("unit")?,
            px_per_mm: r.get("px_per_mm")?,
            n_groups: r.get("n_groups")?,
            n_shots: r.get("n_shots")?,
            width_mm: r.get("width_mm")?,
            height_mm: r.get("height_mm")?,
            diameter_mm: r.get("diameter_mm")?,
        })
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroupRow {
    pub id: i64,
    pub position: i64,
    pub label: String,
    pub circle: Option<(f64, f64, f64)>,
    pub n_shots: i64,
    pub width_mm: f64,
    pub height_mm: f64,
    pub diameter_mm: f64,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImpactRow {
    pub id: i64,
    pub group_id: Option<i64>,
    pub x_px: f64,
    pub y_px: f64,
    pub manual: bool,
}

pub struct Database {
    pub path: PathBuf,
    conn: Connection,
}

fn columns(conn: &Connection, table: &str) -> rusqlite::Result<HashSet<String>> {
    let mut st = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    st.query_map([], |r| r.get::<_, String>(1))?.collect()
}

impl Database {
    pub fn open(path: &Path) -> anyhow::Result<Self> {
        let conn = Connection::open(path)?;
        conn.execute_batch("PRAGMA foreign_keys = ON;")?;
        conn.execute_batch(SCHEMA)?;
        let mut db = Self {
            path: path.to_path_buf(),
            conn,
        };
        db.migrate()?;
        Ok(db)
    }

    /// Bring databases created by older versions up to date (each step idempotent).
    fn migrate(&mut self) -> anyhow::Result<()> {
        if columns(&self.conn, "sessions")?.contains("mean_radius_mm") {
            // dropped: only the diameter matters; an old SQLite keeps the harmless column
            let _ = self
                .conn
                .execute_batch("ALTER TABLE sessions DROP COLUMN mean_radius_mm");
        }
        let version: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))?;
        if version < 2 {
            self.migrate_v2()?;
        }
        if version < 3 {
            self.migrate_v3()?;
        }
        self.conn
            .execute_batch(&format!("PRAGMA user_version = {SCHEMA_VERSION}"))?;
        Ok(())
    }

    /// v1 had no groups: one group G1 per session, carrying the session statistics.
    fn migrate_v2(&mut self) -> anyhow::Result<()> {
        let tx = self.conn.transaction()?;
        if !columns(&tx, "sessions")?.contains("n_groups") {
            tx.execute_batch(
                "ALTER TABLE sessions ADD COLUMN n_groups INTEGER NOT NULL DEFAULT 1",
            )?;
        }
        if !columns(&tx, "impacts")?.contains("group_id") {
            tx.execute_batch("ALTER TABLE impacts ADD COLUMN group_id INTEGER REFERENCES groups(id) ON DELETE CASCADE")?;
        }
        let orphans: Vec<(i64, i64, f64, f64, f64)> = tx
            .prepare(
                "SELECT id, n_shots, width_mm, height_mm, diameter_mm FROM sessions \
                 WHERE id NOT IN (SELECT DISTINCT session_id FROM groups)",
            )?
            .query_map([], |r| {
                Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            })?
            .collect::<rusqlite::Result<_>>()?;
        for (sid, n, w, h, d) in orphans {
            tx.execute(
                "INSERT INTO groups (session_id, position, label, n_shots, width_mm, height_mm, diameter_mm) \
                 VALUES (?, 0, 'G1', ?, ?, ?, ?)",
                params![sid, n, w, h, d],
            )?;
            let gid = tx.last_insert_rowid();
            tx.execute(
                "UPDATE impacts SET group_id = ? WHERE session_id = ? AND group_id IS NULL",
                params![gid, sid],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    /// v3 keeps the original photo file name and makes the stored copy path unique.
    fn migrate_v3(&mut self) -> anyhow::Result<()> {
        let tx = self.conn.transaction()?;
        if !columns(&tx, "sessions")?.contains("source_name") {
            tx.execute_batch("ALTER TABLE sessions ADD COLUMN source_name TEXT")?;
        }
        let rows: Vec<(i64, Option<String>, bool)> = tx
            .prepare("SELECT id, image_path, source_name IS NULL FROM sessions")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
            .collect::<rusqlite::Result<_>>()?;
        let paths: HashSet<String> = rows
            .iter()
            .filter_map(|r| r.1.clone())
            .filter(|p| !p.is_empty())
            .collect();
        for (id, path, missing) in &rows {
            if *missing {
                let name = source_name_of(path.as_deref().unwrap_or_default(), &paths);
                tx.execute(
                    "UPDATE sessions SET source_name = ? WHERE id = ?",
                    params![name, id],
                )?;
            }
        }
        tx.commit()?;
        // only copies in images/; an old database that already shares a copy keeps working
        let _ = self.conn.execute_batch(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_image_path \
             ON sessions(image_path) WHERE image_path LIKE 'images/%'",
        );
        Ok(())
    }

    /// Store one photo with its groups and impacts in one transaction; returns the id.
    /// `store(id)`, if given, writes the photo copy and returns its relative path; on any
    /// failure the transaction is rolled back and that copy deleted.
    pub fn save_session(
        &mut self,
        groups: &[GroupRecord],
        px_per_mm: f64,
        unit: &str,
        meta: &SessionMeta,
        store: Option<&mut dyn FnMut(i64) -> anyhow::Result<String>>,
    ) -> anyhow::Result<i64> {
        anyhow::ensure!(!groups.is_empty(), "a session needs at least one group");
        let summary = summarize_groups(&groups.iter().map(|g| g.stats).collect::<Vec<_>>());
        let mut written = String::new();
        let result = (|| -> anyhow::Result<i64> {
            let tx = self.conn.transaction()?;
            tx.execute(
                "INSERT INTO sessions (created_at, shot_date, image_path, source_name, weapon, distance, ammo, \
                 notes, unit, px_per_mm, n_groups, n_shots, width_mm, height_mm, diameter_mm) \
                 VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                params![
                    chrono::Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
                    meta.shot_date,
                    meta.image_path,
                    meta.source_name,
                    meta.weapon,
                    meta.distance,
                    meta.ammo,
                    meta.notes,
                    unit,
                    px_per_mm,
                    groups.len() as i64,
                    summary.total_shots as i64,
                    summary.width_mm.0,
                    summary.height_mm.0,
                    summary.diameter_mm.0
                ],
            )?;
            let sid = tx.last_insert_rowid();
            if let Some(store) = store {
                written = store(sid)?;
                tx.execute(
                    "UPDATE sessions SET image_path = ? WHERE id = ?",
                    params![written, sid],
                )?;
            }
            for (pos, g) in groups.iter().enumerate() {
                let st = g.stats;
                let (cx, cy, r) = match g.circle {
                    Some((x, y, r)) => (Some(x), Some(y), Some(r)),
                    None => (None, None, None),
                };
                tx.execute(
                    "INSERT INTO groups (session_id, position, label, cx_px, cy_px, r_px, n_shots, width_mm, \
                     height_mm, diameter_mm) VALUES (?,?,?,?,?,?,?,?,?,?)",
                    params![sid, pos as i64, g.label, cx, cy, r, st.n as i64, st.width_mm, st.height_mm, st.diameter_mm],
                )?;
                let gid = tx.last_insert_rowid();
                let mut ins = tx.prepare("INSERT INTO impacts (session_id, group_id, x_px, y_px, manual) VALUES (?,?,?,?,?)")?;
                for &(x, y, m) in &g.points_px {
                    ins.execute(params![sid, gid, x, y, i64::from(m)])?;
                }
            }
            tx.commit()?;
            Ok(sid)
        })();
        if result.is_err() && !written.is_empty() {
            delete_stored_image(&written, &self.path);
        }
        result
    }

    /// Ids of the sessions saved from a photo with this file name.
    pub fn sessions_with_source(&self, source_name: &str) -> anyhow::Result<Vec<i64>> {
        if source_name.is_empty() {
            return Ok(vec![]);
        }
        let mut st = self
            .conn
            .prepare("SELECT id FROM sessions WHERE source_name = ? ORDER BY id")?;
        Ok(st
            .query_map([source_name], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn list_sessions(&self) -> anyhow::Result<Vec<SessionRow>> {
        let mut st = self
            .conn
            .prepare("SELECT * FROM sessions ORDER BY created_at DESC")?;
        Ok(st
            .query_map([], SessionRow::from_row)?
            .collect::<rusqlite::Result<_>>()?)
    }

    pub fn get_session(&self, sid: i64) -> anyhow::Result<Option<SessionRow>> {
        Ok(self
            .conn
            .query_row(
                "SELECT * FROM sessions WHERE id = ?",
                [sid],
                SessionRow::from_row,
            )
            .optional()?)
    }

    pub fn get_groups(&self, sid: i64) -> anyhow::Result<Vec<GroupRow>> {
        let mut st = self
            .conn
            .prepare("SELECT * FROM groups WHERE session_id = ? ORDER BY position, id")?;
        let rows = st.query_map([sid], |r| {
            let c: (Option<f64>, Option<f64>, Option<f64>) =
                (r.get("cx_px")?, r.get("cy_px")?, r.get("r_px")?);
            Ok(GroupRow {
                id: r.get("id")?,
                position: r.get("position")?,
                label: r.get("label")?,
                circle: match c {
                    (Some(x), Some(y), Some(r)) => Some((x, y, r)),
                    _ => None,
                },
                n_shots: r.get("n_shots")?,
                width_mm: r.get("width_mm")?,
                height_mm: r.get("height_mm")?,
                diameter_mm: r.get("diameter_mm")?,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn get_impacts(&self, sid: i64) -> anyhow::Result<Vec<ImpactRow>> {
        let mut st = self
            .conn
            .prepare("SELECT * FROM impacts WHERE session_id = ? ORDER BY id")?;
        let rows = st.query_map([sid], |r| {
            Ok(ImpactRow {
                id: r.get("id")?,
                group_id: r.get("group_id")?,
                x_px: r.get("x_px")?,
                y_px: r.get("y_px")?,
                manual: r.get::<_, i64>("manual")? != 0,
            })
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    /// Delete a session with its groups and impacts, and its stored photo copy when no
    /// other session references it. Returns true if the file was removed.
    pub fn delete_session(&self, sid: i64) -> anyhow::Result<bool> {
        let Some(path) = self
            .conn
            .query_row("SELECT image_path FROM sessions WHERE id = ?", [sid], |r| {
                r.get::<_, Option<String>>(0)
            })
            .optional()?
        else {
            return Ok(false);
        };
        let path = path.unwrap_or_default();
        self.conn
            .execute("DELETE FROM sessions WHERE id = ?", [sid])?;
        if path.is_empty() {
            return Ok(false);
        }
        let still_used = self
            .conn
            .query_row(
                "SELECT 1 FROM sessions WHERE image_path = ? LIMIT 1",
                [&path],
                |_| Ok(()),
            )
            .optional()?;
        Ok(still_used.is_none() && delete_stored_image(&path, &self.path))
    }

    pub fn get_setting(&self, key: &str) -> anyhow::Result<Option<String>> {
        let v = self
            .conn
            .query_row("SELECT value FROM settings WHERE key = ?", [key], |r| {
                r.get(0)
            })
            .optional()?;
        Ok(v.flatten())
    }

    pub fn set_setting(&self, key: &str, value: &str) -> anyhow::Result<()> {
        self.conn.execute(
            "INSERT INTO settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [key, value],
        )?;
        Ok(())
    }

    /// Pool the groups of the given sessions: (summary, number of sessions), None when empty.
    pub fn aggregate(&self, ids: &[i64]) -> anyhow::Result<Option<(Summary, usize)>> {
        if ids.is_empty() {
            return Ok(None);
        }
        let marks = vec!["?"; ids.len()].join(",");
        let mut st = self.conn.prepare(&format!(
            "SELECT n_shots, width_mm, height_mm, diameter_mm FROM groups WHERE session_id IN ({marks})"
        ))?;
        let groups: Vec<GroupStats> = st
            .query_map(params_from_iter(ids), |r| {
                Ok(GroupStats {
                    n: r.get::<_, i64>(0)?.max(0) as usize,
                    width_mm: r.get(1)?,
                    height_mm: r.get(2)?,
                    diameter_mm: r.get(3)?,
                    ..Default::default()
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        Ok(Some((summarize_groups(&groups), ids.len())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_db(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("impact-db-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::create_dir_all(&dir);
        dir.join("t.db")
    }

    fn group(label: &str, pts: &[(f64, f64)]) -> GroupRecord {
        let stats = crate::stats::group_stats(pts, 2.0).unwrap_or_default();
        GroupRecord {
            label: label.into(),
            stats,
            points_px: pts.iter().map(|&(x, y)| (x, y, false)).collect(),
            circle: None,
        }
    }

    #[test]
    fn save_read_aggregate_delete() -> anyhow::Result<()> {
        let path = temp_db("rw");
        let mut db = Database::open(&path)?;
        let meta = SessionMeta {
            source_name: "IMG_1.jpg".into(),
            weapon: "9mm".into(),
            ..Default::default()
        };
        let mut g2 = group("G2", &[(0.0, 0.0), (0.0, 40.0)]);
        g2.circle = Some((1.0, 2.0, 3.0));
        let dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        let mut store = |sid: i64| -> anyhow::Result<String> {
            std::fs::create_dir_all(dir.join("images"))?;
            let rel = format!("images/r{sid}.jpg");
            std::fs::write(dir.join(&rel), b"x")?;
            Ok(rel)
        };
        let sid = db.save_session(
            &[group("G1", &[(0.0, 0.0), (20.0, 0.0)]), g2],
            2.0,
            "cm",
            &meta,
            Some(&mut store),
        )?;
        let s = db.get_session(sid)?.unwrap_or_default();
        assert_eq!(
            (s.n_groups, s.n_shots, s.width_mm, s.image_path.as_str()),
            (2, 4, 5.0, "images/r1.jpg")
        );
        let groups = db.get_groups(sid)?;
        assert_eq!(groups[1].circle, Some((1.0, 2.0, 3.0)));
        let imps = db.get_impacts(sid)?;
        assert_eq!(imps.len(), 4);
        assert_eq!(imps[2].group_id, Some(groups[1].id));
        assert_eq!(db.sessions_with_source("IMG_1.jpg")?, vec![sid]);
        let (sum, n) = db.aggregate(&[sid])?.unwrap_or_default();
        assert_eq!(
            (sum.count, sum.total_shots, n, sum.diameter_mm.0),
            (2, 4, 1, 15.0)
        );
        db.set_setting("k", "v1")?;
        db.set_setting("k", "v2")?;
        assert_eq!(db.get_setting("k")?.as_deref(), Some("v2"));
        assert!(db.delete_session(sid)?);
        assert!(db.get_impacts(sid)?.is_empty() && db.get_groups(sid)?.is_empty());
        Ok(())
    }

    #[test]
    fn failed_store_rolls_back() -> anyhow::Result<()> {
        let mut db = Database::open(&temp_db("rb"))?;
        let mut store = |_: i64| -> anyhow::Result<String> { anyhow::bail!("disk full") };
        let r = db.save_session(
            &[group("G1", &[(0.0, 0.0)])],
            1.0,
            "cm",
            &SessionMeta::default(),
            Some(&mut store),
        );
        assert!(r.is_err());
        assert!(db.list_sessions()?.is_empty());
        Ok(())
    }

    #[test]
    fn migrates_a_v1_database() -> anyhow::Result<()> {
        let path = temp_db("v1");
        {
            let c = Connection::open(&path)?;
            c.execute_batch(
                "CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, shot_date TEXT,
                   image_path TEXT, weapon TEXT, distance TEXT, ammo TEXT, notes TEXT, unit TEXT NOT NULL,
                   px_per_mm REAL NOT NULL, n_shots INTEGER NOT NULL, width_mm REAL NOT NULL, height_mm REAL NOT NULL,
                   diameter_mm REAL NOT NULL, mean_radius_mm REAL);
                 CREATE TABLE impacts (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL,
                   x_px REAL NOT NULL, y_px REAL NOT NULL, manual INTEGER NOT NULL DEFAULT 0);
                 INSERT INTO sessions VALUES (1, '2026-01-01T10:00:00', NULL, 'images/20260101_100000_IMG_5862.jpg',
                   'x', '', '', '', 'cm', 3.0, 2, 1.0, 2.0, 3.0, 0.5);
                 INSERT INTO impacts (session_id, x_px, y_px) VALUES (1, 1, 1), (1, 2, 2);",
            )?;
        }
        let db = Database::open(&path)?;
        let s = db.get_session(1)?.unwrap_or_default();
        assert_eq!(s.source_name, "IMG_5862");
        let g = db.get_groups(1)?;
        assert_eq!(
            (g.len(), g[0].label.as_str(), g[0].diameter_mm),
            (1, "G1", 3.0)
        );
        assert!(
            db.get_impacts(1)?
                .iter()
                .all(|i| i.group_id == Some(g[0].id))
        );
        drop(db);
        Database::open(&path)?; // idempotent second start
        Ok(())
    }
}
