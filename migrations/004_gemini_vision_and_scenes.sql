-- Migration 004: Gemini Vision analyzed scenes and semantic clip matching confidence

ALTER TABLE recap_jobs ADD COLUMN vision_provider_used TEXT DEFAULT '';
ALTER TABLE recap_jobs ADD COLUMN analyzed_scenes_json TEXT DEFAULT '[]';
ALTER TABLE recap_jobs ADD COLUMN matching_confidence REAL DEFAULT 0.0;
