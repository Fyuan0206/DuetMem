CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE IF NOT EXISTS duetmem_evidence (
    bank_id text NOT NULL,
    id text NOT NULL,
    session_id text NOT NULL,
    turn_id text NOT NULL,
    role text NOT NULL,
    text text NOT NULL,
    recorded_at timestamptz NOT NULL,
    occurred_at timestamptz,
    embedding vector(384),
    keywords tsvector GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, text)) STORED,
    PRIMARY KEY (bank_id, id)
);

CREATE INDEX IF NOT EXISTS duetmem_evidence_keywords_idx ON duetmem_evidence USING gin (keywords);
CREATE INDEX IF NOT EXISTS duetmem_evidence_session_idx ON duetmem_evidence (bank_id, session_id);

CREATE TABLE IF NOT EXISTS duetmem_events (
    bank_id text NOT NULL,
    id text NOT NULL,
    kind text NOT NULL,
    subject text NOT NULL,
    summary text NOT NULL,
    outcome text,
    actions text[] NOT NULL,
    context jsonb NOT NULL,
    entities text[] NOT NULL,
    occurred_at timestamptz,
    recorded_at timestamptz NOT NULL,
    evidence_ids text[] NOT NULL,
    embedding vector(384),
    keywords tsvector GENERATED ALWAYS AS (
        to_tsvector('simple'::regconfig, summary || ' ' || coalesce(outcome, ''))
    ) STORED,
    PRIMARY KEY (bank_id, id)
);

CREATE INDEX IF NOT EXISTS duetmem_events_keywords_idx ON duetmem_events USING gin (keywords);

CREATE TABLE IF NOT EXISTS duetmem_segments (
    bank_id text NOT NULL,
    id text NOT NULL,
    passes integer NOT NULL DEFAULT 1,
    refused jsonb NOT NULL DEFAULT '[]',
    PRIMARY KEY (bank_id, id)
);

ALTER TABLE duetmem_segments ADD COLUMN IF NOT EXISTS passes integer NOT NULL DEFAULT 1;
ALTER TABLE duetmem_segments ADD COLUMN IF NOT EXISTS refused jsonb NOT NULL DEFAULT '[]';

CREATE TABLE IF NOT EXISTS duetmem_facts (
    bank_id text NOT NULL,
    subject text NOT NULL,
    attribute text NOT NULL,
    value text NOT NULL,
    kind text NOT NULL,
    scope jsonb NOT NULL,
    valid_from timestamptz NOT NULL,
    evidence_ids text[] NOT NULL,
    PRIMARY KEY (bank_id, subject, attribute, kind, scope, valid_from)
);

CREATE TABLE IF NOT EXISTS duetmem_policies (
    bank_id text NOT NULL,
    id text NOT NULL,
    goal text NOT NULL,
    steps text[] NOT NULL,
    evidence_ids text[] NOT NULL,
    conditions jsonb NOT NULL,
    effects jsonb NOT NULL,
    requires_fact jsonb,
    validated_by text,
    kind text NOT NULL DEFAULT 'strategy',
    recovery text[] NOT NULL DEFAULT '{}',
    supersedes text,
    PRIMARY KEY (bank_id, id),
    FOREIGN KEY (bank_id, validated_by) REFERENCES duetmem_evidence (bank_id, id)
);

ALTER TABLE duetmem_policies ADD COLUMN IF NOT EXISTS kind text NOT NULL DEFAULT 'strategy';
ALTER TABLE duetmem_policies ADD COLUMN IF NOT EXISTS recovery text[] NOT NULL DEFAULT '{}';
ALTER TABLE duetmem_policies ADD COLUMN IF NOT EXISTS supersedes text;

CREATE INDEX IF NOT EXISTS duetmem_policies_goal_idx ON duetmem_policies (bank_id, goal);

CREATE TABLE IF NOT EXISTS duetmem_outcomes (
    bank_id text NOT NULL,
    id text NOT NULL,
    policy_id text NOT NULL,
    success boolean NOT NULL,
    evidence_id text NOT NULL,
    context jsonb NOT NULL,
    environment jsonb NOT NULL,
    PRIMARY KEY (bank_id, id),
    FOREIGN KEY (bank_id, policy_id) REFERENCES duetmem_policies (bank_id, id),
    FOREIGN KEY (bank_id, evidence_id) REFERENCES duetmem_evidence (bank_id, id)
);

CREATE INDEX IF NOT EXISTS duetmem_outcomes_policy_idx ON duetmem_outcomes (bank_id, policy_id);

CREATE TABLE IF NOT EXISTS duetmem_observations (
    bank_id text NOT NULL,
    id text NOT NULL,
    event_id text NOT NULL,
    source text NOT NULL CHECK (source IN ('explicit', 'inferred')),
    subject text NOT NULL,
    attribute text NOT NULL,
    value text NOT NULL,
    kind text NOT NULL,
    scope jsonb NOT NULL,
    valid_from timestamptz NOT NULL,
    evidence_ids text[] NOT NULL,
    decision_status text NOT NULL,
    support integer NOT NULL CHECK (support >= 0),
    decision_evidence_ids text[] NOT NULL,
    decision_valid_from timestamptz,
    decision_scope jsonb,
    minimum_support integer NOT NULL DEFAULT 2,
    PRIMARY KEY (bank_id, id)
);

ALTER TABLE duetmem_observations ADD COLUMN IF NOT EXISTS decision_scope jsonb;
ALTER TABLE duetmem_observations
    ADD COLUMN IF NOT EXISTS minimum_support integer NOT NULL DEFAULT 2;

CREATE INDEX IF NOT EXISTS duetmem_observations_candidates_idx
    ON duetmem_observations (bank_id, subject, attribute, kind, scope, valid_from)
    WHERE source = 'inferred';
