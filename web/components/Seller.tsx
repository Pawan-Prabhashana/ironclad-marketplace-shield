"use client";

import { type FormEvent, useCallback, useEffect, useState } from "react";
import { ApiError, api, money, post } from "@/lib/api";

type Row = {
  id: string;
  title: string;
  price_cents: number;
  currency: string;
  active: boolean;
  raw_rating: number;
  trusted_rating: number;
  raw_reviews: number;
  trusted_reviews: number;
};
type Overview = {
  shop: string;
  paid_orders: number;
  pending_orders: number;
  sales_cents: number;
  payable_cents: number;
  product_count: number;
  products: Row[];
};
type Sale = { id: string; created_at: string; status: string; amount_cents: number; currency: string; title: string };
const KEY = "ironclad-shop";
const STATUS: Record<string, string> = { pending: "Waiting", paid: "Paid", failed: "Failed", cancelled: "Cancelled", refunded: "Refunded" };

export function Seller() {
  const [token, setToken] = useState<string | null>(null);
  const [view, setView] = useState<Overview | null>(null);
  const [sales, setSales] = useState<Sale[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    try {
      setToken(sessionStorage.getItem(KEY));
    } catch {
      /* private windows can refuse storage, and signing in again is fine */
    }
  }, []);

  const leave = useCallback(() => {
    try {
      sessionStorage.removeItem(KEY);
    } catch {
      /* nothing was stored */
    }
    setToken(null);
    setView(null);
  }, []);

  const load = useCallback(async () => {
    if (!token) return;
    const headers = { authorization: `Bearer ${token}` };
    try {
      const [overview, orders] = await Promise.all([
        api<Overview>("/shop/overview", { headers }),
        api<Sale[]>("/shop/orders", { headers }),
      ]);
      setView(overview);
      setSales(orders);
    } catch (problem) {
      if (problem instanceof ApiError && problem.status === 401) leave();
      setError(problem instanceof ApiError ? problem.message : "Your shop did not load. Try again.");
    }
  }, [token, leave]);
  useEffect(() => void load(), [load]);

  async function signIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    setBusy(true);
    setError("");
    try {
      const reply = await post<{ token: string }>("/shop/login", {
        email: form.get("email"),
        password: form.get("password"),
      });
      try {
        sessionStorage.setItem(KEY, reply.token);
      } catch {
        /* stay signed in for this page only */
      }
      setToken(reply.token);
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "You are not signed in. Try again.");
    } finally {
      setBusy(false);
    }
  }

  async function toggle(row: Row) {
    setError("");
    try {
      await api(`/shop/products/${row.id}`, {
        method: "PATCH",
        body: JSON.stringify({ active: !row.active }),
        headers: { authorization: `Bearer ${token}` },
      });
      await load();
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "The change was not saved. Try again.");
    }
  }

  const alert = error && (
    <p className="alert" role="alert" style={{ marginTop: "1rem" }}>
      {error}
    </p>
  );

  if (!token)
    return (
      <div className="page">
        <h1>Sign in to your shop</h1>
        <p className="lede">
          Each shop sees only its own products, orders and money. The database enforces that, so a bug in the app cannot
          leak one shop to another.
        </p>
        {alert}
        <form className="login" onSubmit={signIn}>
          <label>
            Email
            <input className="field" name="email" type="email" required autoComplete="username" defaultValue="kestrel-outdoor@demo.shop" />
          </label>
          <label>
            Password
            <input className="field" name="password" type="password" required autoComplete="current-password" />
          </label>
          <button className="primary" disabled={busy}>
            Sign in
          </button>
          <p className="meta">The demo password is ironclad-demo. Try maple-row@demo.shop to see a different shop.</p>
        </form>
      </div>
    );
  if (!view) return <div className="page">{alert || <p className="meta">Loading your shop</p>}</div>;
  return (
    <div className="page">
      <h1>{view.shop}</h1>
      {alert}
      <dl className="figures">
        <div>
          <dt>Sales</dt>
          <dd>{money(view.sales_cents)}</dd>
        </div>
        <div>
          <dt>Owed to you after fees</dt>
          <dd>{money(view.payable_cents)}</dd>
        </div>
        <div>
          <dt>Paid orders</dt>
          <dd>{view.paid_orders}</dd>
        </div>
        <div>
          <dt>Products</dt>
          <dd>{view.product_count}</dd>
        </div>
      </dl>
      <h2>Most popular products</h2>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Product</th>
              <th className="num">Price</th>
              <th className="num">Rating</th>
              <th className="num">Trusted reviews</th>
              <th className="num">Fake reviews removed</th>
              <th>Listing</th>
            </tr>
          </thead>
          <tbody>
            {view.products.map((row) => (
              <tr key={row.id}>
                <td className="wide">{row.title.length > 90 ? `${row.title.slice(0, 88)}…` : row.title}</td>
                <td className="num">{money(row.price_cents, row.currency.trim())}</td>
                <td className="num">{row.trusted_reviews ? row.trusted_rating.toFixed(1) : "None"}</td>
                <td className="num">{row.trusted_reviews}</td>
                <td className="num">{row.raw_reviews - row.trusted_reviews}</td>
                <td>
                  <button className="plain" onClick={() => toggle(row)} aria-label={`${row.active ? "Hide" : "Show"} ${row.title}`}>
                    {row.active ? "Hide" : "Show"}
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h2 style={{ marginTop: "2.6rem" }}>Orders</h2>
      {sales.length === 0 ? (
        <p className="meta" style={{ marginTop: "0.6rem" }}>
          No orders yet. Buy one of these products in the store and it appears here.
        </p>
      ) : (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Product</th>
                <th>Placed</th>
                <th>Status</th>
                <th className="num">Total</th>
              </tr>
            </thead>
            <tbody>
              {sales.map((sale) => (
                <tr key={sale.id}>
                  <td className="wide">{sale.title}</td>
                  <td>{new Date(sale.created_at).toLocaleString()}</td>
                  <td>{STATUS[sale.status] ?? sale.status}</td>
                  <td className="num">{money(sale.amount_cents, sale.currency.trim())}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p style={{ marginTop: "2rem" }}>
        <button className="plain" onClick={leave}>
          Sign out
        </button>
      </p>
    </div>
  );
}
