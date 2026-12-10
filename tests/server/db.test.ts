/**
 * @packageDocumentation
 * Tests for database initialization and schema layout.
 */

import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { Database } from "bun:sqlite";
import { beforeEach, describe, expect, it } from "bun:test";
import { getAppDataDir, getDb, initDb, resetDb } from "../../src/server/persistence/db";

describe("db configuration", () => {
  beforeEach(async () => {
    await initDb(":memory:");
  });

  it("creates all tables", () => {
    const db = getDb(":memory:");
    const tables = db
      .query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table'")
      .all();
    const tableNames = tables.map((t) => t.name);

    expect(tableNames).toContain("chats");
    expect(tableNames).toContain("messages");
    expect(tableNames).toContain("attachments");
    expect(tableNames).toContain("load_presets");
    expect(tableNames).toContain("inference_presets");
    expect(tableNames).toContain("system_presets");
    expect(tableNames).toContain("model_cache");
    expect(tableNames).toContain("settings");

    const indexes = db
      .query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='index'")
      .all()
      .map((row) => row.name);
    expect(indexes).toContain("idx_attachments_file_path");

    expect(db.query<{ synchronous: number }, []>("PRAGMA synchronous").get()?.synchronous).toBe(1);
    expect(db.query<{ temp_store: number }, []>("PRAGMA temp_store").get()?.temp_store).toBe(2);

    const messageColumns = db
      .query<{ name: string }, []>("PRAGMA table_info(messages)")
      .all()
      .map((column) => column.name);
    expect(messageColumns).toContain("metrics_json");
  });

  it("seeds the default load preset with canonical flashAttn config", () => {
    const db = getDb(":memory:");
    const row = db
      .query<{ config_json: string }, []>("SELECT config_json FROM load_presets LIMIT 1")
      .get();

    expect(row).toBeDefined();
    const parsed = JSON.parse(row?.config_json ?? "{}");
    expect(parsed.config?.flashAttn).toBe("auto");
    expect(parsed.config?.flashAttention).toBeUndefined();
    expect(parsed.config?.gpuLayers).toBe("auto");
    expect(parsed.config?.fit).toBe("on");
    expect(parsed.config?.threads).toBe(3);
    expect(parsed.config?.threadsBatch).toBe(-1);
    expect(parsed.config?.mlock).toBe(true);
    expect(parsed.config?.slotCacheEnabled).toBe(false);
    expect(parsed.config?.kvUnified).toBe(true);
  });

  it("seeds the default inference preset with the same sampling the UI shows", () => {
    const db = getDb(":memory:");
    const row = db
      .query<{ config_json: string }, []>("SELECT config_json FROM inference_presets LIMIT 1")
      .get();
    const parsed = JSON.parse(row?.config_json ?? "{}");
    expect(parsed.temperature).toBe(0.8);
    expect(parsed.topK).toBe(40);
    expect(parsed.topP).toBe(0.95);
    expect(parsed.minP).toBe(0.05);
    expect(parsed.repeatPenalty).toBe(1.1);
    expect(parsed.contextOverflowPolicy).toBe("TruncateMiddle");
    expect(parsed.thinkingEnabled).toBe(true);
  });

  it("resolves the effective app data dir inside tests/data", () => {
    expect(getAppDataDir()).toBe(path.resolve(import.meta.dir, "../data/.llamaforge"));
  });

  it("turns foreign keys back on when the chats parent migration fails", async () => {
    const file = path.join(os.tmpdir(), `llamaforge-fk-${Date.now()}.db`);
    const setup = new Database(file);
    setup.exec(`
      CREATE TABLE chats (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL DEFAULT 'New Chat',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        parent_id TEXT REFERENCES chats(id),
        is_branch INTEGER NOT NULL DEFAULT 0,
        model_path TEXT,
        system_preset_id TEXT,
        inference_preset_id TEXT
      );
    `);
    setup.exec("PRAGMA user_version = 3;");
    setup.close();

    const originalExec = Database.prototype.exec;
    Database.prototype.exec = function (sql: string) {
      if (sql.includes("INSERT INTO chats_new")) {
        throw new Error("forced migration failure");
      }
      return originalExec.call(this, sql);
    };

    try {
      resetDb();
      expect(() => getDb(file)).toThrow("forced migration failure");
      const foreignKeys = getDb().query<{ foreign_keys: number }, []>("PRAGMA foreign_keys").get();
      expect(foreignKeys?.foreign_keys).toBe(1);
    } finally {
      Database.prototype.exec = originalExec;
      resetDb();
      await fs.rm(file, { force: true });
      await fs.rm(`${file}-wal`, { force: true });
      await fs.rm(`${file}-shm`, { force: true });
      await initDb(":memory:");
    }
  });

  it("enables incremental auto_vacuum once for an existing database", async () => {
    const file = path.join(os.tmpdir(), `llamaforge-vacuum-${Date.now()}.db`);
    const setup = new Database(file);
    setup.exec("CREATE TABLE legacy (id INTEGER PRIMARY KEY);");
    setup.exec("PRAGMA user_version = 4;");
    const before = setup.query<{ auto_vacuum: number }, []>("PRAGMA auto_vacuum").get();
    expect(before?.auto_vacuum).toBe(0);
    setup.close();

    try {
      resetDb();
      const migrated = getDb(file);
      expect(
        migrated.query<{ auto_vacuum: number }, []>("PRAGMA auto_vacuum").get()?.auto_vacuum,
      ).toBe(2);
      expect(
        migrated.query<{ user_version: number }, []>("PRAGMA user_version").get()?.user_version,
      ).toBe(7);
      resetDb();
      const reopened = getDb(file);
      expect(
        reopened.query<{ auto_vacuum: number }, []>("PRAGMA auto_vacuum").get()?.auto_vacuum,
      ).toBe(2);
      expect(
        reopened.query<{ user_version: number }, []>("PRAGMA user_version").get()?.user_version,
      ).toBe(7);
    } finally {
      resetDb();
      await fs.rm(file, { force: true });
      await fs.rm(`${file}-wal`, { force: true });
      await fs.rm(`${file}-shm`, { force: true });
      await initDb(":memory:");
    }
  });

  it("sets PRAGMA query_only and skips schema mutation when user_version exceeds supported version", async () => {
    const file = path.join(os.tmpdir(), `llamaforge-future-${Date.now()}.db`);
    const setup = new Database(file);
    setup.exec("CREATE TABLE future_only (id INTEGER PRIMARY KEY);");
    setup.exec("PRAGMA user_version = 99;");
    setup.close();

    try {
      resetDb();
      await initDb(file);
      const db = getDb(file);
      expect(db.query<{ query_only: number }, []>("PRAGMA query_only").get()?.query_only).toBe(1);
      expect(() => db.exec("INSERT INTO future_only (id) VALUES (1);")).toThrow();
    } finally {
      resetDb();
      await fs.rm(file, { force: true });
      await fs.rm(`${file}-wal`, { force: true });
      await fs.rm(`${file}-shm`, { force: true });
      await initDb(":memory:");
    }
  });

  it("recovers from a corrupted SQLite file by renaming it to .corrupt.* and creating a fresh database", async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), "llamaforge-corrupt-"));
    const file = path.join(dir, "llamaforge.db");
    await Bun.write(file, "not a sqlite database file at all - corrupt header bytes");

    try {
      resetDb();
      await initDb(file);
      const db = getDb(file);
      const tables = db
        .query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table'")
        .all()
        .map((row) => row.name);
      expect(tables).toContain("chats");
      const files = await fs.readdir(dir);
      expect(files.some((entry) => entry.startsWith("llamaforge.db.corrupt."))).toBe(true);
    } finally {
      resetDb();
      await fs.rm(dir, { recursive: true, force: true });
      await initDb(":memory:");
    }
  });

  it("nulls pre-existing orphaned chats.parent_id references before checking foreign keys during migration", async () => {
    const file = path.join(os.tmpdir(), `llamaforge-orphan-parent-${Date.now()}.db`);
    const setup = new Database(file);
    setup.exec("PRAGMA foreign_keys = OFF;");
    setup.exec(`
      CREATE TABLE chats (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL DEFAULT 'New Chat',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        parent_id TEXT REFERENCES chats(id),
        is_branch INTEGER NOT NULL DEFAULT 0,
        model_path TEXT,
        system_preset_id TEXT,
        inference_preset_id TEXT
      );
      INSERT INTO chats (id, name, created_at, updated_at, parent_id, is_branch)
      VALUES ('child-1', 'Orphan Branch', 1, 1, 'deleted-parent', 1);
    `);
    setup.exec("PRAGMA user_version = 3;");
    setup.close();

    try {
      resetDb();
      const migrated = getDb(file);
      const row = migrated
        .query<{ parent_id: string | null }, [string]>("SELECT parent_id FROM chats WHERE id = ?")
        .get("child-1");
      expect(row?.parent_id).toBeNull();
    } finally {
      resetDb();
      await fs.rm(file, { force: true });
      await fs.rm(`${file}-wal`, { force: true });
      await fs.rm(`${file}-shm`, { force: true });
      await initDb(":memory:");
    }
  });

  it("migrates v5 databases to v7 with swipe columns, external-content FTS5 backfill, and optimized indexes", async () => {
    const file = path.join(os.tmpdir(), `llamaforge-v6-${Date.now()}.db`);
    const setup = new Database(file);
    setup.exec(`
      CREATE TABLE chats (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL DEFAULT 'New Chat',
        created_at INTEGER NOT NULL,
        updated_at INTEGER NOT NULL,
        parent_id TEXT REFERENCES chats(id) ON DELETE SET NULL,
        is_branch INTEGER NOT NULL DEFAULT 0,
        model_path TEXT,
        system_preset_id TEXT,
        inference_preset_id TEXT
      );
      CREATE TABLE messages (
        id TEXT PRIMARY KEY,
        chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
        role TEXT NOT NULL CHECK(role IN ('system','user','assistant','tool')),
        content TEXT NOT NULL,
        raw_content TEXT NOT NULL,
        thinking_content TEXT,
        position INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        tool_call_id TEXT,
        tool_calls_json TEXT,
        metrics_json TEXT
      );
      CREATE INDEX idx_messages_chat_id ON messages(chat_id);
      CREATE INDEX idx_messages_position ON messages(position);
      CREATE INDEX idx_chats_updated_at ON chats(updated_at);
      INSERT INTO chats (id, name, created_at, updated_at) VALUES ('c1', 'Old Chat', 1, 1);
      INSERT INTO messages (id, chat_id, role, content, raw_content, position, created_at)
      VALUES ('m1', 'c1', 'user', 'quantum entanglement notes', 'quantum entanglement notes', 0, 1);
      PRAGMA user_version = 5;
    `);
    setup.close();

    try {
      resetDb();
      const db = getDb(file);
      expect(
        db.query<{ user_version: number }, []>("PRAGMA user_version").get()?.user_version,
      ).toBe(7);
      const cols = db
        .query<{ name: string }, []>("PRAGMA table_info(messages)")
        .all()
        .map((c) => c.name);
      expect(cols).toContain("swipes_json");
      expect(cols).toContain("active_swipe_index");

      const ftsSql = db
        .query<{ sql: string | null }, []>(
          "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'",
        )
        .get()?.sql;
      expect(ftsSql).toContain("content='messages'");

      const indexes = db
        .query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type = 'index'")
        .all()
        .map((row) => row.name);
      expect(indexes).toContain("idx_chats_parent_id");
      expect(indexes).toContain("idx_chats_created_at_id");
      expect(indexes).not.toContain("idx_messages_chat_id");
      expect(indexes).not.toContain("idx_messages_position");
      expect(indexes).not.toContain("idx_chats_updated_at");

      const ftsHits = db
        .query<{ chat_id: string }, [string]>(
          "SELECT chat_id FROM messages_fts WHERE messages_fts MATCH ?",
        )
        .all('"entanglement"*');
      expect(ftsHits.map((r) => r.chat_id)).toEqual(["c1"]);
      // Verify FTS5 integrity after migration, update, and chat cascade delete
      db.run("UPDATE messages SET content = 'photonic lattice notes' WHERE id = 'm1';");
      expect(
        db
          .query<{ chat_id: string }, [string]>(
            "SELECT chat_id FROM messages_fts WHERE messages_fts MATCH ?",
          )
          .all('"photonic"*')
          .map((r) => r.chat_id),
      ).toEqual(["c1"]);
      db.run("DELETE FROM chats WHERE id = 'c1';");
      expect(
        db
          .query<{ chat_id: string }, [string]>(
            "SELECT chat_id FROM messages_fts WHERE messages_fts MATCH ?",
          )
          .all('"photonic"*'),
      ).toEqual([]);
      db.run("INSERT INTO messages_fts(messages_fts) VALUES('integrity-check');");
    } finally {
      resetDb();
      await fs.rm(file, { force: true });
      await fs.rm(`${file}-wal`, { force: true });
      await fs.rm(`${file}-shm`, { force: true });
      await initDb(":memory:");
    }
  });
});
