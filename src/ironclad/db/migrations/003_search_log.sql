-- What was searched and shown, so trusted clicks can become training data.
CREATE TABLE searches (
    id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts        timestamptz NOT NULL DEFAULT now(),
    session   text NOT NULL,
    account   text NOT NULL,
    query     text NOT NULL,
    variant   text NOT NULL DEFAULT '',
    products  text[] NOT NULL
);
CREATE INDEX searches_session ON searches (session, ts);
GRANT SELECT, INSERT ON searches TO ironclad_app;
GRANT USAGE ON SEQUENCE searches_id_seq TO ironclad_app;
