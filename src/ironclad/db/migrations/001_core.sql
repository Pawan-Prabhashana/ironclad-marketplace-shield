-- Core schema. Tenant isolation is enforced by Postgres itself, not by application code.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE shops (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    slug        text NOT NULL UNIQUE,
    name        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE members (
    id             uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    shop_id        uuid NOT NULL REFERENCES shops ON DELETE CASCADE,
    email          text NOT NULL UNIQUE CHECK (email = lower(email)),
    password_hash  text NOT NULL,
    created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE products (
    id           text PRIMARY KEY,
    shop_id      uuid NOT NULL REFERENCES shops ON DELETE CASCADE,
    title        text NOT NULL CHECK (length(title) BETWEEN 1 AND 2000),
    brand        text NOT NULL DEFAULT '',
    color        text NOT NULL DEFAULT '',
    bullets      text NOT NULL DEFAULT '',
    price_cents  integer NOT NULL CHECK (price_cents > 0),
    currency     char(3) NOT NULL DEFAULT 'USD',
    active       boolean NOT NULL DEFAULT true,
    embedding    halfvec(96),
    document     tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', title), 'A')
        || setweight(to_tsvector('english', brand || ' ' || color), 'B')
        || setweight(to_tsvector('english', bullets), 'D')
    ) STORED,
    updated_at   timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX products_shop ON products (shop_id);
CREATE INDEX products_document ON products USING gin (document);
CREATE INDEX products_embedding ON products USING hnsw (embedding halfvec_cosine_ops) WITH (m = 16, ef_construction = 128);

-- Accounts are shoppers, real or fake. Trust starts at 1 and is only ever set by the shield.
CREATE TABLE accounts (
    id          text PRIMARY KEY,
    trust       real NOT NULL DEFAULT 1 CHECK (trust BETWEEN 0 AND 1),
    risk        real NOT NULL DEFAULT 0,
    first_seen  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE events (
    id          uuid PRIMARY KEY,
    ts          timestamptz NOT NULL,
    type        text NOT NULL CHECK (type IN ('view', 'click', 'purchase', 'review')),
    account     text NOT NULL,
    session     text NOT NULL DEFAULT '',
    product     text NOT NULL REFERENCES products ON DELETE CASCADE,
    rating      smallint CHECK (rating BETWEEN 1 AND 5),
    device      text NOT NULL DEFAULT '',
    network     text NOT NULL DEFAULT '',
    age_days    real NOT NULL DEFAULT 0,
    CHECK ((type = 'review') = (rating IS NOT NULL))
);
CREATE INDEX events_ts ON events (ts);
CREATE INDEX events_product ON events (product, ts);
CREATE INDEX events_account ON events (account);

-- Two views of the same evidence: everything as reported, and with untrusted accounts removed.
CREATE TABLE product_stats (
    product          text PRIMARY KEY REFERENCES products ON DELETE CASCADE,
    raw_rating       real NOT NULL,
    raw_reviews      integer NOT NULL,
    raw_demand       real NOT NULL,
    trusted_rating   real NOT NULL,
    trusted_reviews  integer NOT NULL,
    trusted_demand   real NOT NULL,
    updated_at       timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE incidents (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    ring_key      text NOT NULL UNIQUE,
    opened_at     timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now(),
    first_event   timestamptz NOT NULL,
    status        text NOT NULL DEFAULT 'contained' CHECK (status IN ('contained', 'released')),
    accounts      text[] NOT NULL,
    products      text[] NOT NULL,
    evidence      jsonb NOT NULL
);
CREATE INDEX incidents_opened ON incidents (opened_at DESC);

CREATE TABLE orders (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    shop_id         uuid NOT NULL REFERENCES shops,
    account         text NOT NULL,
    product         text NOT NULL REFERENCES products,
    quantity        integer NOT NULL CHECK (quantity BETWEEN 1 AND 100),
    amount_cents    integer NOT NULL CHECK (amount_cents > 0),
    currency        char(3) NOT NULL,
    provider        text NOT NULL,
    status          text NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'paid', 'failed', 'cancelled', 'refunded')),
    idempotency_key text NOT NULL UNIQUE,
    created_at      timestamptz NOT NULL DEFAULT now(),
    paid_at         timestamptz
);
CREATE INDEX orders_shop ON orders (shop_id, created_at DESC);

-- A webhook may arrive twice, late or out of order. Each provider event is applied once.
CREATE TABLE payment_events (
    provider     text NOT NULL,
    event_id     text NOT NULL,
    order_id     uuid NOT NULL REFERENCES orders,
    status       text NOT NULL,
    received_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (provider, event_id)
);

-- Double-entry ledger: positive is a debit, negative is a credit, and every order sums to zero.
CREATE TABLE ledger (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id      uuid NOT NULL REFERENCES orders,
    shop_id       uuid NOT NULL REFERENCES shops,
    entry         text NOT NULL CHECK (entry IN ('cash', 'shop_payable', 'platform_fee')),
    amount_cents  integer NOT NULL,
    reason        text NOT NULL CHECK (reason IN ('sale', 'refund')),
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (order_id, entry, reason)
);

CREATE FUNCTION ledger_must_balance() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (SELECT sum(amount_cents) FROM ledger WHERE order_id = NEW.order_id) <> 0 THEN
        RAISE EXCEPTION 'ledger for order % does not balance', NEW.order_id;
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER ledger_balanced AFTER INSERT ON ledger
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION ledger_must_balance();

CREATE TABLE experiments (
    key         text PRIMARY KEY,
    name        text NOT NULL,
    weights     jsonb NOT NULL,
    active      boolean NOT NULL DEFAULT true,
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE exposures (
    experiment  text NOT NULL REFERENCES experiments ON DELETE CASCADE,
    account     text NOT NULL,
    variant     text NOT NULL,
    ts          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (experiment, account)
);

-- Every recommendation slot, with the probability it was shown, so new policies can be
-- evaluated from old logs.
CREATE TABLE impressions (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts          timestamptz NOT NULL DEFAULT now(),
    session     text NOT NULL,
    product     text NOT NULL,
    slot        smallint NOT NULL,
    propensity  real NOT NULL CHECK (propensity > 0 AND propensity <= 1),
    explored    boolean NOT NULL
);

CREATE TABLE model_versions (
    name         text NOT NULL,
    version      integer NOT NULL,
    stage        text NOT NULL CHECK (stage IN ('candidate', 'live', 'retired', 'rejected')),
    path         text NOT NULL,
    sha256       text NOT NULL,
    metrics      jsonb NOT NULL,
    decision     text NOT NULL DEFAULT '',
    created_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (name, version)
);
CREATE UNIQUE INDEX one_live_model ON model_versions (name) WHERE stage = 'live';

CREATE TABLE drift_reports (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts          timestamptz NOT NULL DEFAULT now(),
    rows        integer NOT NULL,
    worst_psi   real NOT NULL,
    drifted     boolean NOT NULL,
    features    jsonb NOT NULL
);
