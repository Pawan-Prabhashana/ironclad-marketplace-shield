"use client";

import Link from "next/link";
import { useParams, useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { ForYou } from "@/components/ForYou";
import { ApiError, api, money, post, type Product, track } from "@/lib/api";

type Detail = Product & { bullets: string; similar: Product[] };
type Checkout = { order: string; url: string; fields: Record<string, string> | null };
const NAMES: Record<string, string> = { payhere: "PayHere", stripe: "Stripe", demo: "Demo payment" };

export default function ProductPage() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const [item, setItem] = useState<Detail | null>(null);
  const [providers, setProviders] = useState<string[]>([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const attempt = useRef(""); // one key per purchase, so a double click cannot order twice

  useEffect(() => {
    attempt.current = crypto.randomUUID();
    setItem(null);
    api<Detail>(`/products/${id}`)
      .then((found) => {
        setItem(found);
        track("click", id);
      })
      .catch((problem) => setError(problem instanceof ApiError ? problem.message : "This product did not load."));
    api<string[]>("/payments/providers").then(setProviders).catch(() => setProviders([]));
  }, [id]);

  async function buy(provider: string) {
    setBusy(true);
    setError("");
    try {
      const next = await post<Checkout>("/checkout", { product: id, provider }, { "idempotency-key": attempt.current });
      if (next.fields) {
        const form = document.createElement("form");
        form.method = "POST";
        form.action = next.url;
        for (const [name, value] of Object.entries(next.fields)) {
          const input = document.createElement("input");
          input.type = "hidden";
          input.name = name;
          input.value = value;
          form.append(input);
        }
        document.body.append(form);
        form.submit();
      } else if (provider === "demo") router.push(`/orders/${next.order}`);
      else window.location.assign(next.url);
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "The order was not placed. Try again.");
      setBusy(false);
    }
  }

  if (!item)
    return (
      <div className="page">
        <p className={error ? "alert" : "meta"} role={error ? "alert" : undefined}>
          {error || "Loading product"}
        </p>
        {error && <Link href="/store">Back to the store</Link>}
      </div>
    );
  return (
    <div className="page">
      <Link href="/store">Back to the store</Link>
      <div className="product">
        <div>
          <h1>{item.title}</h1>
          <dl className="facts">
            <dt>Sold by</dt>
            <dd>{item.shop}</dd>
            {item.brand && (
              <>
                <dt>Brand</dt>
                <dd>{item.brand}</dd>
              </>
            )}
            {item.color && (
              <>
                <dt>Colour</dt>
                <dd>{item.color}</dd>
              </>
            )}
            <dt>Rating</dt>
            <dd>
              {item.reviews > 0
                ? `${item.rating.toFixed(1)} out of 5 from ${item.reviews} trusted ${item.reviews === 1 ? "buyer" : "buyers"}`
                : "No reviews yet"}
            </dd>
          </dl>
          {item.bullets && <p className="about">{item.bullets}</p>}
          {item.similar.length > 0 && (
            <section style={{ marginTop: "2.4rem" }}>
              <h2>Similar products</h2>
              <ol className="results" style={{ marginTop: "0.9rem" }}>
                {item.similar.map((other) => (
                  <li key={other.id} className="item">
                    <Link href={`/store/${other.id}`}>{other.title}</Link>
                    <span className="price">{money(other.price_cents, other.currency)}</span>
                  </li>
                ))}
              </ol>
            </section>
          )}
        </div>
        <div style={{ display: "grid", gap: "2rem" }}>
          <div className="buy">
            <p className="price">{money(item.price_cents, item.currency)}</p>
            {providers.map((name) => (
              <button key={name} className="primary" disabled={busy} onClick={() => buy(name)}>
                {name === "demo" ? "Buy with demo payment" : `Buy with ${NAMES[name] ?? name}`}
              </button>
            ))}
            {error && (
              <p className="alert" role="alert">
                {error}
              </p>
            )}
            <p className="meta">This is a demonstration. No real money moves and nothing ships.</p>
          </div>
          <ForYou pulse={id} />
        </div>
      </div>
    </div>
  );
}
