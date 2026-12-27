-- The API connects as ironclad_app, which owns nothing and cannot bypass row security.
-- A shop is chosen per transaction with: SET LOCAL app.shop_id = '<uuid>'.

DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'ironclad_app') THEN
        CREATE ROLE ironclad_app LOGIN NOSUPERUSER NOBYPASSRLS NOCREATEDB NOCREATEROLE;
    END IF;
END $$;

CREATE FUNCTION current_shop() RETURNS uuid LANGUAGE sql STABLE AS
$$ SELECT nullif(current_setting('app.shop_id', true), '')::uuid $$;

GRANT USAGE ON SCHEMA public TO ironclad_app;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO ironclad_app;
GRANT INSERT, UPDATE ON products, accounts, product_stats, incidents, orders, model_versions TO ironclad_app;
GRANT INSERT ON events, payment_events, ledger, exposures, impressions, drift_reports TO ironclad_app;
GRANT USAGE ON ALL SEQUENCES IN SCHEMA public TO ironclad_app;
REVOKE SELECT ON members FROM ironclad_app;

ALTER TABLE products ENABLE ROW LEVEL SECURITY;
ALTER TABLE orders   ENABLE ROW LEVEL SECURITY;
ALTER TABLE ledger   ENABLE ROW LEVEL SECURITY;

-- Anyone may read active listings. Drafts and all writes belong to the owning shop.
CREATE POLICY listings_read  ON products FOR SELECT USING (active OR shop_id = current_shop());
CREATE POLICY listings_write ON products FOR INSERT WITH CHECK (shop_id = current_shop());
CREATE POLICY listings_edit  ON products FOR UPDATE USING (shop_id = current_shop()) WITH CHECK (shop_id = current_shop());

CREATE POLICY orders_shop ON orders USING (shop_id = current_shop()) WITH CHECK (shop_id = current_shop());
CREATE POLICY ledger_shop ON ledger USING (shop_id = current_shop()) WITH CHECK (shop_id = current_shop());

-- Two narrow doors through row security, for callers that do not know the shop yet.
CREATE FUNCTION login_lookup(p_email text)
RETURNS TABLE (member_id uuid, shop_id uuid, shop_name text, password_hash text)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public, pg_temp AS $$
    SELECT m.id, m.shop_id, s.name, m.password_hash
    FROM members m JOIN shops s ON s.id = m.shop_id WHERE m.email = lower(p_email)
$$;
CREATE FUNCTION order_shop(p_order uuid) RETURNS uuid
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = public, pg_temp AS
$$ SELECT shop_id FROM orders WHERE id = p_order $$;

REVOKE ALL ON FUNCTION login_lookup(text), order_shop(uuid) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION login_lookup(text), order_shop(uuid) TO ironclad_app;
