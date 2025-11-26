-- =============================================================================
-- Store Audit & Migration Tables for WowStore CMS
-- =============================================================================

-- Store Audits Table (Liquid store optimization)
CREATE TABLE IF NOT EXISTS store_audits (
    id SERIAL PRIMARY KEY,
    store_url VARCHAR(500) NOT NULL,
    store_type VARCHAR(50) DEFAULT 'liquid',
    overall_score INTEGER CHECK (overall_score >= 0 AND overall_score <= 100),
    seo_score INTEGER CHECK (seo_score >= 0 AND seo_score <= 100),
    performance_score INTEGER CHECK (performance_score >= 0 AND performance_score <= 100),
    content_score INTEGER CHECK (content_score >= 0 AND content_score <= 100),
    issues JSONB DEFAULT '[]',
    ai_opportunities JSONB DEFAULT '[]',
    migration_advice VARCHAR(50),
    audited_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Migration Assessments Table
CREATE TABLE IF NOT EXISTS migration_assessments (
    id SERIAL PRIMARY KEY,
    store_url VARCHAR(500) NOT NULL,
    store_type VARCHAR(50) DEFAULT 'liquid',
    overall_score INTEGER CHECK (overall_score >= 0 AND overall_score <= 100),
    recommendation VARCHAR(50),
    priority VARCHAR(20),
    estimated_timeline VARCHAR(50),
    metrics JSONB DEFAULT '{}',
    benefits JSONB DEFAULT '[]',
    next_steps JSONB DEFAULT '[]',
    assessed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    migration_started_at TIMESTAMP WITH TIME ZONE,
    migration_completed_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Migration Progress Tracking
CREATE TABLE IF NOT EXISTS migration_progress (
    id SERIAL PRIMARY KEY,
    assessment_id INTEGER REFERENCES migration_assessments(id),
    step_name VARCHAR(100) NOT NULL,
    step_status VARCHAR(20) DEFAULT 'pending', -- pending, in_progress, completed, failed
    step_data JSONB DEFAULT '{}',
    started_at TIMESTAMP WITH TIME ZONE,
    completed_at TIMESTAMP WITH TIME ZONE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- AI Content Generation Log
CREATE TABLE IF NOT EXISTS ai_content_log (
    id SERIAL PRIMARY KEY,
    store_url VARCHAR(500),
    content_type VARCHAR(50), -- product_description, seo_meta, collection_description, blog_post
    entity_id VARCHAR(100), -- product_id, collection_id, etc.
    prompt TEXT,
    generated_content TEXT,
    model_used VARCHAR(100),
    tokens_used INTEGER,
    generation_time_ms INTEGER,
    approved BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_store_audits_url ON store_audits(store_url);
CREATE INDEX IF NOT EXISTS idx_store_audits_score ON store_audits(overall_score);
CREATE INDEX IF NOT EXISTS idx_store_audits_advice ON store_audits(migration_advice);
CREATE INDEX IF NOT EXISTS idx_migration_assessments_url ON migration_assessments(store_url);
CREATE INDEX IF NOT EXISTS idx_migration_assessments_score ON migration_assessments(overall_score);
CREATE INDEX IF NOT EXISTS idx_migration_assessments_recommendation ON migration_assessments(recommendation);
CREATE INDEX IF NOT EXISTS idx_ai_content_store ON ai_content_log(store_url);
CREATE INDEX IF NOT EXISTS idx_ai_content_type ON ai_content_log(content_type);

-- Grant permissions
GRANT ALL ON TABLE store_audits TO authenticator;
GRANT ALL ON TABLE migration_assessments TO authenticator;
GRANT ALL ON TABLE migration_progress TO authenticator;
GRANT ALL ON TABLE ai_content_log TO authenticator;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO authenticator;

-- =============================================================================
-- Sample Views for CMS Dashboard
-- =============================================================================

-- Stores needing migration
CREATE OR REPLACE VIEW v_stores_needing_migration AS
SELECT
    sa.store_url,
    sa.overall_score,
    sa.seo_score,
    sa.performance_score,
    sa.migration_advice,
    sa.ai_opportunities,
    ma.recommendation AS assessment_recommendation,
    ma.priority AS assessment_priority,
    ma.estimated_timeline,
    sa.audited_at AS last_audit
FROM store_audits sa
LEFT JOIN migration_assessments ma ON sa.store_url = ma.store_url
WHERE sa.migration_advice IN ('recommend_hydrogen', 'consider_hydrogen')
  AND sa.audited_at = (
      SELECT MAX(audited_at) FROM store_audits WHERE store_url = sa.store_url
  )
ORDER BY sa.overall_score ASC;

-- AI content generation stats
CREATE OR REPLACE VIEW v_ai_content_stats AS
SELECT
    store_url,
    content_type,
    COUNT(*) AS total_generated,
    COUNT(*) FILTER (WHERE approved) AS approved_count,
    AVG(tokens_used) AS avg_tokens,
    AVG(generation_time_ms) AS avg_generation_time_ms,
    MAX(created_at) AS last_generated
FROM ai_content_log
GROUP BY store_url, content_type
ORDER BY last_generated DESC;

-- Migration funnel
CREATE OR REPLACE VIEW v_migration_funnel AS
SELECT
    recommendation,
    priority,
    COUNT(*) AS store_count,
    AVG(overall_score) AS avg_score,
    COUNT(*) FILTER (WHERE migration_started_at IS NOT NULL) AS migrations_started,
    COUNT(*) FILTER (WHERE migration_completed_at IS NOT NULL) AS migrations_completed
FROM migration_assessments
WHERE assessed_at > NOW() - INTERVAL '90 days'
GROUP BY recommendation, priority
ORDER BY
    CASE recommendation
        WHEN 'highly_recommended' THEN 1
        WHEN 'recommended' THEN 2
        WHEN 'consider' THEN 3
        ELSE 4
    END;
