-- Myanmar Recap Studio Initial Schema (SQLite)
-- Standalone schema with zero external studio dependencies

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS media_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    category TEXT NOT NULL,            -- anime, 3d_animation, cartoon, donghua, international_movie
    media_format TEXT NOT NULL,        -- animation | live_action
    origin_country TEXT NOT NULL,
    language TEXT NOT NULL,
    source_url TEXT DEFAULT '',
    sha256_hash TEXT NOT NULL UNIQUE,
    synopsis TEXT NOT NULL,
    duration_sec INTEGER DEFAULT 0,
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recap_jobs (
    id TEXT PRIMARY KEY,
    media_id INTEGER,
    title TEXT NOT NULL,
    status TEXT NOT NULL,              -- queued, ai_scripting, tts_generating, rendering, completed, failed
    current_stage TEXT NOT NULL,
    total_chunks INTEGER DEFAULT 0,
    completed_chunks INTEGER DEFAULT 0,
    checkpoint_json TEXT DEFAULT '{}',
    ai_provider_used TEXT DEFAULT '',
    hallucination_score REAL DEFAULT 0.0,
    script_burmese TEXT DEFAULT '',
    audio_path TEXT DEFAULT '',
    srt_path TEXT DEFAULT '',
    video_path TEXT DEFAULT '',
    lufs_integrated REAL,
    peak_ram_mb REAL DEFAULT 0.0,
    retry_count INTEGER DEFAULT 0,
    error_message TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (media_id) REFERENCES media_items(id)
);

CREATE TABLE IF NOT EXISTS job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES recap_jobs(id)
);

CREATE INDEX IF NOT EXISTS idx_media_sha256 ON media_items(sha256_hash);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON recap_jobs(status);
CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON job_events(job_id);
