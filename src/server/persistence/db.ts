/**
 * @packageDocumentation
 * Initialises the SQLite database used for persisting all application state.
 * Uses bun:sqlite for zero-dependency, high-performance SQLite access.
 */
import { Database } from "bun:sqlite";
import fs from "node:fs";
import os from "node:os";
import { join, resolve } from "node:path";
import { createDefaultInferenceSampling, createDefaultLoadConfig } from "../../shared/defaults";
import { logError, logInfo, logWarn } from "../logger";

let _db: Database | null = null;
let _dbPath: string | null = null;
let _vacuumInterval: ReturnType<typeof setInterval> | null = null;
let _dbGeneration = 0;
let _cachedAppDataOverride: string | null = null;
let _cachedAppDataDir: string | null = null;
const APP_DATA_DIR_ENV = "LLAMAFORGE_APP_DATA_DIR";

/**
 * Checks whether a SQLite table currently exposes a given column.
 *
 * @param db - Database instance to inspect.
 * @param tableName - Table whose schema should be queried.
 * @param columnName - Column name expected in the target table.
 * @returns `true` when the table contains the requested column.
 */
function hasColumn(db: Database, tableName: string, columnName: string): boolean {
  const columns = db.query<{ name: string }, []>(`PRAGMA table_info(${tableName})`).all();
  return columns.some((column) => column.name === columnName);
}

/**
 * Checks whether a SQLite table exists in the current database.
 *
 * @param db - Database instance to inspect.
 * @param tableName - Table name to look up.
 * @returns `true` when the table exists.
 */
function hasTable(db: Database, tableName: string): boolean {
  const table = db
    .query<{ name: string }, [string]>(
      "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ? LIMIT 1",
    )
    .get(tableName);
  return Boolean(table?.name);
}

/**
 * Rebuilds the chats table so `parent_id` uses `ON DELETE SET NULL`.
 *
 * SQLite cannot ALTER an existing foreign key. This rebuild must run outside
 * an enclosing transaction so `PRAGMA foreign_keys` can actually be toggled.
 *
 * @param db - Database instance to migrate.
 * @returns No return value.
 */
function migrateChatsParentDeleteSetNull(db: Database): void {
  if (!hasTable(db, "chats")) return;

  const tableSql = db
    .query<{ sql: string | null }, []>(
      "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'chats' LIMIT 1",
    )
    .get()?.sql;
  if (tableSql?.includes("ON DELETE SET NULL")) return;

  db.exec("PRAGMA foreign_keys = OFF;");
  try {
    db.exec("BEGIN IMMEDIATE;");
    try {
      db.exec("DROP TABLE IF EXISTS chats_new;");
      db.exec(`
        CREATE TABLE chats_new (
          id          TEXT PRIMARY KEY,
          name        TEXT NOT NULL DEFAULT 'New Chat',
          created_at  INTEGER NOT NULL,
          updated_at  INTEGER NOT NULL,
          parent_id   TEXT REFERENCES chats_new(id) ON DELETE SET NULL,
          is_branch   INTEGER NOT NULL DEFAULT 0,
          model_path  TEXT,
          system_preset_id TEXT,
          inference_preset_id TEXT
        );
      `);
      db.exec(`
        INSERT INTO chats_new (
          id, name, created_at, updated_at, parent_id, is_branch,
          model_path, system_preset_id, inference_preset_id
        )
        SELECT
          id,
          name,
          created_at,
          updated_at,
          CASE
            WHEN parent_id IS NOT NULL AND parent_id IN (SELECT id FROM chats) THEN parent_id
            ELSE NULL
          END,
          is_branch,
          model_path,
          system_preset_id,
          inference_preset_id
        FROM chats;
      `);
      db.exec("DROP TABLE chats;");
      db.exec("ALTER TABLE chats_new RENAME TO chats;");
      db.exec(
        "CREATE INDEX IF NOT EXISTS idx_chats_created_at_id ON chats(created_at DESC, id DESC);",
      );
      db.exec("CREATE INDEX IF NOT EXISTS idx_chats_parent_id ON chats(parent_id);");

      const violations = db
        .query<{ table: string; rowid: number; parent: string; fkid: number }, []>(
          "PRAGMA foreign_key_check",
        )
        .all();
      if (violations.length > 0) {
        logError("Foreign key check failed after rebuilding chats.parent_id", violations);
        throw new Error(
          `Foreign key check failed after rebuilding chats.parent_id (${violations.length} violation(s)).`,
        );
      }
      db.exec("COMMIT;");
    } catch (err) {
      try {
        db.exec("ROLLBACK;");
      } catch {
        // Ignore rollback failure when transaction is no longer active.
      }
      throw err;
    }
  } finally {
    db.exec("PRAGMA foreign_keys = ON;");
  }
}

/**
 * Turns incremental auto-vacuum on for a database created before that was the default.
 *
 * The setting is stored only for an empty database, or after `VACUUM`. `VACUUM` rewrites
 * the whole file once, at startup, before the server listens. Later startups keep the
 * 10-minute incremental timer and do not rewrite the file again.
 *
 * @param db - Database whose auto-vacuum mode should become incremental.
 * @returns No return value.
 */
function enableIncrementalAutoVacuum(db: Database): void {
  const mode = db.query<{ auto_vacuum: number }, []>("PRAGMA auto_vacuum").get()?.auto_vacuum ?? 0;
  if (mode !== 0) return;
  db.exec("PRAGMA auto_vacuum = INCREMENTAL;");
  db.exec("VACUUM;");
}

/**
 * Resolves the per-user application data directory used by LlamaForge.
 *
 * @returns Absolute path to the `.llamaforge` data directory, creating it when needed.
 */
export function getAppDataDir(): string {
  const override = process.env[APP_DATA_DIR_ENV]?.trim() ?? "";
  if (_cachedAppDataDir !== null && _cachedAppDataOverride === override) {
    return _cachedAppDataDir;
  }
  const appData = override ? resolve(override) : join(os.homedir(), ".llamaforge");
  if (!fs.existsSync(appData)) {
    fs.mkdirSync(appData, { recursive: true });
  }
  _cachedAppDataOverride = override;
  _cachedAppDataDir = appData;
  return appData;
}

/**
 * Resolves a path rooted inside the effective application data directory.
 *
 * @param segments - Path segments beneath the app data root.
 * @returns Absolute path inside the active data directory.
 */
export function resolveAppDataPath(...segments: string[]): string {
  return join(getAppDataDir(), ...segments);
}

/**
 * Resolves the effective SQLite database path for the current process.
 *
 * @param path - Optional explicit database path override.
 * @returns Absolute on-disk path, or `":memory:"` for ephemeral databases.
 */
function resolveDbPath(path?: string): string {
  if (path === ":memory:") {
    return path;
  }

  if (path) return path;

  return join(getAppDataDir(), "llamaforge.db");
}

/**
 * Closes and clears the current singleton database instance.
 *
 * @returns No return value.
 */
export function resetDb(): void {
  _dbGeneration += 1;
  _cachedAppDataDir = null;
  _cachedAppDataOverride = null;
  // S3 fix: clear the incremental vacuum interval to prevent leaks
  if (_vacuumInterval !== null) {
    clearInterval(_vacuumInterval);
    _vacuumInterval = null;
  }
  if (_db) {
    try {
      const queryOnly = _db
        .query<{ query_only: number }, []>("PRAGMA query_only")
        .get()?.query_only;
      if (queryOnly !== 1) {
        _db.exec("PRAGMA optimize;");
      }
    } catch {
      // Ignore optimize errors on closing or read-only databases.
    }
    _db.close();
    _db = null;
    _dbPath = null;
  }
}

/**
 * Returns a monotonically increasing token for the active database lifecycle.
 * Consumers can use this to invalidate process-local caches when the DB resets.
 *
 * @returns Current database lifecycle generation.
 */
export function getDbGeneration(): number {
  return _dbGeneration;
}

const LATEST_DB_VERSION = 7;

/**
 * Ensures `messages` swipe columns and the external-content `messages_fts`
 * full-text search virtual table and rowid-keyed sync triggers exist.
 *
 * External-content FTS5 (`content='messages', content_rowid='rowid'`) avoids
 * duplicating all message text on disk and replaces O(N) full-table scans on
 * `UNINDEXED` columns with O(log N) rowid maintenance during updates and deletes.
 *
 * @param db - Writable SQLite database handle.
 * @param rebuildFts - Whether to rebuild the FTS5 index from existing `messages` rows.
 * @returns No return value.
 */
function ensureSwipesAndFtsSchema(db: Database, rebuildFts: boolean): void {
  if (hasTable(db, "messages")) {
    if (!hasColumn(db, "messages", "swipes_json")) {
      db.run("ALTER TABLE messages ADD COLUMN swipes_json TEXT");
    }
    if (!hasColumn(db, "messages", "active_swipe_index")) {
      db.run("ALTER TABLE messages ADD COLUMN active_swipe_index INTEGER NOT NULL DEFAULT 0");
    }
  }

  const existingFtsSql = db
    .query<{ sql: string | null }, []>(
      "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts' LIMIT 1",
    )
    .get()?.sql;
  const needsExternalContentMigration =
    Boolean(existingFtsSql) && !existingFtsSql?.includes("content='messages'");

  if (needsExternalContentMigration) {
    db.run("DROP TRIGGER IF EXISTS messages_fts_ai;");
    db.run("DROP TRIGGER IF EXISTS messages_fts_ad;");
    db.run("DROP TRIGGER IF EXISTS messages_fts_au;");
    db.run("DROP TRIGGER IF EXISTS chats_fts_ad;");
    db.run("DROP TRIGGER IF EXISTS chats_fts_bd;");
    db.run("DROP TABLE IF EXISTS messages_fts;");
  }

  // Drop legacy chat-level FTS triggers: SQLite ON DELETE CASCADE fires
  // messages_fts_ad per deleted row, so a chat-level FTS delete trigger would
  // delete each row twice and corrupt an external-content FTS5 index.
  db.run("DROP TRIGGER IF EXISTS chats_fts_ad;");
  db.run("DROP TRIGGER IF EXISTS chats_fts_bd;");

  db.run(`
    CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
      content,
      chat_id UNINDEXED,
      content='messages',
      content_rowid='rowid'
    );
  `);

  if (hasTable(db, "messages")) {
    db.run(`
      CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
        INSERT INTO messages_fts (rowid, content, chat_id)
        VALUES (NEW.rowid, NEW.content, NEW.chat_id);
      END;
    `);
    db.run(`
      CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
        INSERT INTO messages_fts (messages_fts, rowid, content, chat_id)
        VALUES ('delete', OLD.rowid, OLD.content, OLD.chat_id);
      END;
    `);
    db.run(`
      CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE OF content ON messages
      WHEN OLD.content IS NOT NEW.content BEGIN
        INSERT INTO messages_fts (messages_fts, rowid, content, chat_id)
        VALUES ('delete', OLD.rowid, OLD.content, OLD.chat_id);
        INSERT INTO messages_fts (rowid, content, chat_id)
        VALUES (NEW.rowid, NEW.content, NEW.chat_id);
      END;
    `);
  }

  if ((rebuildFts || needsExternalContentMigration) && hasTable(db, "messages")) {
    db.run("INSERT INTO messages_fts(messages_fts) VALUES('rebuild');");
  }
}

/**
 * Applies the v7 index cleanup: adds `chats(parent_id)` and composite
 * `chats(created_at DESC, id DESC)` indexes while dropping redundant/unused
 * indexes that added write overhead.
 *
 * @param db - Writable SQLite database handle.
 * @returns No return value.
 */
function ensureOptimizedIndexes(db: Database): void {
  if (hasTable(db, "messages")) {
    db.run("CREATE INDEX IF NOT EXISTS idx_messages_chat_position ON messages(chat_id, position);");
    db.run("DROP INDEX IF EXISTS idx_messages_chat_id;");
    db.run("DROP INDEX IF EXISTS idx_messages_position;");
  }
  if (hasTable(db, "attachments")) {
    db.run("CREATE INDEX IF NOT EXISTS idx_attachments_message_id ON attachments(message_id);");
    db.run("CREATE INDEX IF NOT EXISTS idx_attachments_file_path ON attachments(file_path);");
  }
  if (hasTable(db, "chats")) {
    db.run(
      "CREATE INDEX IF NOT EXISTS idx_chats_created_at_id ON chats(created_at DESC, id DESC);",
    );
    db.run("CREATE INDEX IF NOT EXISTS idx_chats_parent_id ON chats(parent_id);");
    db.run("DROP INDEX IF EXISTS idx_chats_created_at;");
    db.run("DROP INDEX IF EXISTS idx_chats_updated_at;");
  }
}

/**
 * Returns whether an error thrown by SQLite indicates on-disk database corruption
 * (`SQLITE_CORRUPT` or `SQLITE_NOTADB`) rather than a transient operational error
 * such as `SQLITE_BUSY`, `EACCES`, or `EMFILE`.
 *
 * @param err - Error thrown while opening or probing the SQLite database.
 * @returns `true` only when SQLite reported file corruption or a non-database file.
 */
export function isSqliteCorruptionError(err: unknown): boolean {
  if (!err || typeof err !== "object") {
    const text = String(err).toLowerCase();
    return (
      text.includes("sqlite_corrupt") ||
      text.includes("sqlite_notadb") ||
      text.includes("database disk image is malformed") ||
      text.includes("file is not a database")
    );
  }
  const record = err as { code?: unknown; errno?: unknown; message?: unknown };
  const code = typeof record.code === "string" ? record.code.toUpperCase() : "";
  if (code.startsWith("SQLITE_CORRUPT") || code.startsWith("SQLITE_NOTADB")) {
    return true;
  }
  if (record.errno === 11 || record.errno === 26) {
    return true;
  }
  const message = typeof record.message === "string" ? record.message.toLowerCase() : "";
  return (
    message.includes("sqlite_corrupt") ||
    message.includes("sqlite_notadb") ||
    message.includes("database disk image is malformed") ||
    message.includes("file is not a database")
  );
}

/**
 * Opens a SQLite database, sets `busy_timeout` before any locking pragmas, and
 * probes the header/schema so lazy `SQLITE_CORRUPT`/`SQLITE_NOTADB` errors surface
 * immediately.
 *
 * @param resolvedPath - Database file path or `":memory:"`.
 * @returns The opened database handle and its current `user_version`.
 */
function openAndProbeDb(resolvedPath: string): { db: Database; currentVersion: number } {
  const db = new Database(resolvedPath);
  try {
    db.exec("PRAGMA busy_timeout = 5000;");
    db.exec("PRAGMA foreign_keys = ON;");
    db.exec("PRAGMA temp_store = MEMORY;");
    db.exec("PRAGMA cache_size = -16384;");
    const currentVersion =
      db.query<{ user_version: number }, []>("PRAGMA user_version").get()?.user_version ?? 0;
    if (currentVersion <= LATEST_DB_VERSION) {
      db.exec("PRAGMA journal_mode = WAL;");
      db.exec("PRAGMA synchronous = NORMAL;");
    }
    db.query("SELECT count(*) FROM sqlite_master").get();
    return { db, currentVersion };
  } catch (err) {
    try {
      db.close();
    } catch {
      // Ignore close error on failed open
    }
    throw err;
  }
}

/**
 * Returns the singleton Database instance, creating it if necessary.
 *
 * @param path - Optional explicit database file path. Defaults to `{USER_HOME}/.llamaforge/llamaforge.db`.
 * @returns The active {@link Database} instance.
 */
export function getDb(path?: string): Database {
  if (_db && path === undefined) {
    return _db;
  }

  const resolvedPath = resolveDbPath(path);

  if (_db) {
    if (_dbPath === resolvedPath) {
      return _db;
    }
    resetDb();
  }

  let currentVersion = 0;
  try {
    const opened = openAndProbeDb(resolvedPath);
    _db = opened.db;
    currentVersion = opened.currentVersion;
  } catch (err) {
    if (resolvedPath === ":memory:" || !isSqliteCorruptionError(err)) {
      throw err;
    }
    logError(
      `[db] Database at ${resolvedPath} is corrupted. Attempting recovery by creating a fresh database.`,
      err,
    );
    // Rename the corrupt file and any WAL/SHM sidecars so the fresh DB starts cleanly
    const corruptStamp = Date.now();
    const corruptPath = `${resolvedPath}.corrupt.${corruptStamp}`;
    try {
      fs.renameSync(resolvedPath, corruptPath);
      for (const suffix of ["-wal", "-shm"]) {
        const sidecar = `${resolvedPath}${suffix}`;
        if (fs.existsSync(sidecar)) {
          try {
            fs.renameSync(sidecar, `${corruptPath}${suffix}`);
          } catch {
            fs.rmSync(sidecar, { force: true });
          }
        }
      }
      logWarn(`[db] Corrupt database renamed to: ${corruptPath}`);
    } catch (renameErr) {
      logError(`[db] Could not rename corrupt database file:`, renameErr);
      throw new Error(
        `Database file is corrupted and cannot be recovered automatically. ` +
          `Original error: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const fresh = openAndProbeDb(resolvedPath);
    _db = fresh.db;
    currentVersion = fresh.currentVersion;
  }
  _dbPath = resolvedPath;

  if (currentVersion > LATEST_DB_VERSION) {
    logWarn(
      `Database schema version ${currentVersion} is newer than supported version ${LATEST_DB_VERSION}. ` +
        "Proceeding in read-only compatibility mode.",
    );
    _db.exec("PRAGMA query_only = ON;");
    return _db;
  }

  _db.exec("PRAGMA auto_vacuum = INCREMENTAL;");
  _db.exec("PRAGMA incremental_vacuum(200);");

  if (currentVersion < LATEST_DB_VERSION) {
    // Skip migration noise for brand-new databases that have no tables yet.
    const row = _db
      .query<{ count: number }, []>(
        "SELECT count(*) as count FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
      )
      .get();
    const hasAnyTables = row !== null && row.count > 0;

    if (hasAnyTables) {
      logInfo(`Migrating database from version ${currentVersion} to ${LATEST_DB_VERSION}...`);
    }
    try {
      if (currentVersion < 1) {
        _db.exec("PRAGMA user_version = 1;");
      }
      if (currentVersion < 2) {
        _db.exec("BEGIN TRANSACTION;");
        if (hasTable(_db, "messages") && !hasColumn(_db, "messages", "metrics_json")) {
          _db.run("ALTER TABLE messages ADD COLUMN metrics_json TEXT");
        }
        _db.exec("PRAGMA user_version = 2;");
        _db.exec("COMMIT;");
      }
      if (currentVersion < 3) {
        _db.exec("BEGIN TRANSACTION;");
        if (hasTable(_db, "model_cache") && !hasColumn(_db, "model_cache", "mmproj_path")) {
          _db.run("ALTER TABLE model_cache ADD COLUMN mmproj_path TEXT NOT NULL DEFAULT ''");
        }
        if (hasTable(_db, "model_cache") && !hasColumn(_db, "model_cache", "mmproj_mtime")) {
          _db.run("ALTER TABLE model_cache ADD COLUMN mmproj_mtime INTEGER NOT NULL DEFAULT 0");
        }
        _db.exec("PRAGMA user_version = 3;");
        _db.exec("COMMIT;");
      }
      if (currentVersion < 4) {
        migrateChatsParentDeleteSetNull(_db);
        _db.exec("PRAGMA user_version = 4;");
      }
      if (currentVersion < 5) {
        enableIncrementalAutoVacuum(_db);
        _db.exec("PRAGMA user_version = 5;");
      }
      if (currentVersion < 6) {
        _db.exec("BEGIN TRANSACTION;");
        ensureSwipesAndFtsSchema(_db, false);
        _db.exec("PRAGMA user_version = 6;");
        _db.exec("COMMIT;");
      }
      if (currentVersion < 7) {
        _db.exec("BEGIN TRANSACTION;");
        ensureSwipesAndFtsSchema(_db, true);
        ensureOptimizedIndexes(_db);
        _db.exec("PRAGMA user_version = 7;");
        _db.exec("COMMIT;");
      }
      if (hasAnyTables) {
        logInfo(`Migration to version ${LATEST_DB_VERSION} complete.`);
      }
    } catch (e) {
      try {
        _db.exec("ROLLBACK;");
      } catch {
        // No active transaction (failure happened outside a transaction).
      }
      logError("Database migration failed:", e);
      resetDb();
      throw e;
    }
  }

  const queryOnly = _db.query<{ query_only: number }, []>("PRAGMA query_only").get()?.query_only;
  if (queryOnly !== 1) {
    // Every 10 minutes, vacuum 200 unused pages to reclaim space when DB is writable.
    _vacuumInterval = setInterval(
      () => {
        if (_db) {
          try {
            _db.exec("PRAGMA incremental_vacuum(200)");
          } catch (err) {
            logError("Incremental vacuum failed:", err);
          }
        }
      },
      10 * 60 * 1000,
    );
    _vacuumInterval.unref?.();
  }

  return _db;
}

/**
 * Validates and initialises the database schema without caching the singleton instance.
 *
 * @param db - The {@link Database} instance to initialise.
 * @returns No return value.
 */
export function initDbSchema(db: Database): void {
  // Chat sessions
  db.run(`
    CREATE TABLE IF NOT EXISTS chats (
      id          TEXT PRIMARY KEY,
      name        TEXT NOT NULL DEFAULT 'New Chat',
      created_at  INTEGER NOT NULL,
      updated_at  INTEGER NOT NULL,
      parent_id   TEXT REFERENCES chats(id) ON DELETE SET NULL,
      is_branch   INTEGER NOT NULL DEFAULT 0,
      model_path  TEXT,
      system_preset_id TEXT,
      inference_preset_id TEXT
    );
  `);

  // Messages within a chat
  db.run(`
    CREATE TABLE IF NOT EXISTS messages (
      id              TEXT PRIMARY KEY,
      chat_id         TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
      role            TEXT NOT NULL CHECK(role IN ('system','user','assistant','tool')),
      content         TEXT NOT NULL,
      raw_content     TEXT NOT NULL,
      thinking_content TEXT,
      position        INTEGER NOT NULL,
      created_at      INTEGER NOT NULL,
      tool_call_id    TEXT,
      tool_calls_json TEXT,
      metrics_json    TEXT,
      swipes_json     TEXT,
      active_swipe_index INTEGER NOT NULL DEFAULT 0
    );
  `);

  // Attachments
  db.run(`
    CREATE TABLE IF NOT EXISTS attachments (
      id          TEXT PRIMARY KEY,
      message_id  TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
      mime_type   TEXT NOT NULL,
      file_path   TEXT NOT NULL,
      file_name   TEXT NOT NULL,
      vir_budget  INTEGER,
      vir_key     TEXT,
      created_at  INTEGER NOT NULL,
      text_truncated INTEGER NOT NULL DEFAULT 0
    );
  `);

  // Load presets
  db.run(`
    CREATE TABLE IF NOT EXISTS load_presets (
      id            TEXT PRIMARY KEY,
      name          TEXT NOT NULL,
      model_path    TEXT NOT NULL,
      is_default    INTEGER NOT NULL DEFAULT 0,
      is_readonly   INTEGER NOT NULL DEFAULT 0,
      config_json   TEXT NOT NULL,
      created_at    INTEGER NOT NULL,
      updated_at    INTEGER NOT NULL
    );
  `);

  // Inference presets
  db.run(`
    CREATE TABLE IF NOT EXISTS inference_presets (
      id            TEXT PRIMARY KEY,
      name          TEXT NOT NULL,
      source_model_path TEXT,
      is_default    INTEGER NOT NULL DEFAULT 0,
      config_json   TEXT NOT NULL,
      created_at    INTEGER NOT NULL,
      updated_at    INTEGER NOT NULL
    );
  `);

  // System prompt presets
  db.run(`
    CREATE TABLE IF NOT EXISTS system_presets (
      id          TEXT PRIMARY KEY,
      name        TEXT NOT NULL,
      content     TEXT NOT NULL,
      created_at  INTEGER NOT NULL,
      updated_at  INTEGER NOT NULL
    );
  `);

  // GGUF metadata cache
  db.run(`
    CREATE TABLE IF NOT EXISTS model_cache (
      file_path     TEXT NOT NULL,
      mtime         INTEGER NOT NULL,
      mmproj_path   TEXT NOT NULL DEFAULT '',
      mmproj_mtime  INTEGER NOT NULL DEFAULT 0,
      metadata_json TEXT NOT NULL,
      PRIMARY KEY (file_path, mtime)
    );
  `);

  // Application settings (single row)
  db.run(`
    CREATE TABLE IF NOT EXISTS settings (
      id            INTEGER PRIMARY KEY CHECK(id = 1),
      settings_json TEXT NOT NULL
    );
  `);

  // Indexes for performance
  ensureOptimizedIndexes(db);
  try {
    db.run("ALTER TABLE attachments ADD COLUMN text_truncated INTEGER NOT NULL DEFAULT 0");
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    if (!message.toLowerCase().includes("duplicate column")) throw err;
  }
  try {
    db.run("ALTER TABLE attachments ADD COLUMN vir_key TEXT");
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : String(err);
    if (!message.toLowerCase().includes("duplicate column")) throw err;
  }
  ensureSwipesAndFtsSchema(db, false);
}

/**
 * Initialises all database tables with `IF NOT EXISTS` guards and seeds default presets.
 *
 * @param path - Optional explicit database path (e.g., `":memory:"` for automated tests).
 * @returns A promise that resolves once schema creation and default seeding are complete.
 */
export async function initDb(path?: string): Promise<void> {
  if (path === ":memory:") {
    resetDb();
  }

  const db = getDb(path);
  const queryOnly = db.query<{ query_only: number }, []>("PRAGMA query_only").get()?.query_only;
  if (queryOnly === 1) {
    return;
  }
  initDbSchema(db);

  // Seed default presets if empty
  const hasInference = db.query("SELECT 1 FROM inference_presets LIMIT 1").get();
  if (!hasInference) {
    const defaultInference = {
      id: Bun.randomUUIDv7(),
      name: "Standard",
      is_default: 1,
      config_json: JSON.stringify(createDefaultInferenceSampling()),
      created_at: Date.now(),
      updated_at: Date.now(),
    };
    db.query(
      "INSERT INTO inference_presets (id, name, is_default, config_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
    ).run(
      defaultInference.id,
      defaultInference.name,
      defaultInference.is_default,
      defaultInference.config_json,
      defaultInference.created_at,
      defaultInference.updated_at,
    );
  }

  const hasSystem = db.query("SELECT 1 FROM system_presets LIMIT 1").get();
  if (!hasSystem) {
    const defaultSystem = {
      id: Bun.randomUUIDv7(),
      name: "Vanilla",
      content: "You are a helpful assistant.",
      created_at: Date.now(),
      updated_at: Date.now(),
    };
    db.query(
      "INSERT INTO system_presets (id, name, content, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
    ).run(
      defaultSystem.id,
      defaultSystem.name,
      defaultSystem.content,
      defaultSystem.created_at,
      defaultSystem.updated_at,
    );
  }

  const hasLoad = db.query("SELECT 1 FROM load_presets LIMIT 1").get();
  if (!hasLoad) {
    const defaultLoad = {
      id: Bun.randomUUIDv7(),
      name: "Balanced Default",
      model_path: "",
      is_default: 1,
      is_readonly: 1,
      config_json: JSON.stringify({
        config: createDefaultLoadConfig(""),
      }),
      created_at: Date.now(),
      updated_at: Date.now(),
    };
    db.query(
      "INSERT INTO load_presets (id, name, model_path, is_default, is_readonly, config_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
    ).run(
      defaultLoad.id,
      defaultLoad.name,
      defaultLoad.model_path,
      defaultLoad.is_default,
      defaultLoad.is_readonly,
      defaultLoad.config_json,
      defaultLoad.created_at,
      defaultLoad.updated_at,
    );
  }
}
