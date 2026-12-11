-- Migration 002: Source video storage, speech validation, and background worker fields

ALTER TABLE media_items ADD COLUMN source_video_path TEXT DEFAULT '';

ALTER TABLE recap_jobs ADD COLUMN source_video_path TEXT DEFAULT '';
ALTER TABLE recap_jobs ADD COLUMN tts_engine_used TEXT DEFAULT '';
ALTER TABLE recap_jobs ADD COLUMN is_real_burmese_speech INTEGER DEFAULT 0;
ALTER TABLE recap_jobs ADD COLUMN is_synthetic_preview INTEGER DEFAULT 0;
ALTER TABLE recap_jobs ADD COLUMN worker_id TEXT DEFAULT '';
