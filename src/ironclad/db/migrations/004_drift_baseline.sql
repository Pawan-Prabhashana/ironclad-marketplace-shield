-- What the ranker's inputs look like for expected searches, recorded by the serving pipeline itself.
CREATE TABLE drift_baselines (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    created_at  timestamptz NOT NULL DEFAULT now(),
    searches    integer NOT NULL,
    profile     jsonb NOT NULL
);
GRANT SELECT, INSERT ON drift_baselines TO ironclad_app;
GRANT USAGE ON SEQUENCE drift_baselines_id_seq TO ironclad_app;
ALTER TABLE drift_reports RENAME COLUMN rows TO searches;
