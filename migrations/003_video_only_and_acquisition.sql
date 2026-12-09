-- Migration 003: Video-only enforcement, 16:9 / 9:16 aspect ratio, clip provenance, and resumable video acquisition

ALTER TABLE media_items ADD COLUMN video_codec TEXT DEFAULT '';
ALTER TABLE media_items ADD COLUMN width INTEGER DEFAULT 0;
ALTER TABLE media_items ADD COLUMN height INTEGER DEFAULT 0;

ALTER TABLE recap_jobs ADD COLUMN aspect_ratio TEXT DEFAULT '16:9';
ALTER TABLE recap_jobs ADD COLUMN clip_provenance_json TEXT DEFAULT '[]';
ALTER TABLE recap_jobs ADD COLUMN source_search_status TEXT DEFAULT '';
ALTER TABLE recap_jobs ADD COLUMN next_retry_at TEXT DEFAULT '';
ALTER TABLE recap_jobs ADD COLUMN cancelled INTEGER DEFAULT 0;
