"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useState } from "react";
import { ApiError, api, money, post } from "@/lib/api";

type Order = { id: string; status: string; amount_cents: number; currency: string; title: string; shop: string; provider: string };
const HEADLINE: Record<string, string> = {
  pending: "Waiting for your payment",
  paid: "Paid. Your order is confirmed",
  failed: "The payment did not go through",
  cancelled: "This order was cancelled",
  refunded: "This order was refunded",
};

export default function OrderPage() {
  const { id } = useParams<{ id: string }>();
  const [order, setOrder] = useState<Order | null>(null);
  const [error, setError] = useState("");
  const load = useCallback(
    () =>
      api<Order>(`/orders/${id}`)
        .then(setOrder)
        .catch((problem) => setError(problem instanceof ApiError ? problem.message : "The order did not load.")),
    [id],
  );
  useEffect(() => void load(), [load]);
  const waiting = order?.status === "pending" && order.provider !== "demo";
  useEffect(() => {
    if (!waiting) return;
    const timer = setInterval(load, 3000);
    return () => clearInterval(timer);
  }, [waiting, load]);

  async function settle(outcome: "paid" | "failed") {
    try {
      await post(`/demo/pay/${id}?outcome=${outcome}`);
      await load();
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "The payment was not sent. Try again.");
    }
  }

  return (
    <div className="page">
      <h1>{order ? (HEADLINE[order.status] ?? "Order") : error ? "Order not found" : "Loading order"}</h1>
      {error && (
        <p className="alert" role="alert" style={{ marginTop: "1rem" }}>
          {error}
        </p>
      )}
      {order && (
        <>
          <dl className="facts">
            <dt>Product</dt>
            <dd>{order.title}</dd>
            <dt>Sold by</dt>
            <dd>{order.shop}</dd>
            <dt>Total</dt>
            <dd>{money(order.amount_cents, order.currency)}</dd>
          </dl>
          {order.provider === "demo" && ["pending", "failed"].includes(order.status) && (
            <>
              <p className="lede">
                These buttons play the part of the payment company. Each one sends a signed message to the server, the same
                way PayHere and Stripe do.
              </p>
              <p style={{ display: "flex", gap: "1rem", marginTop: "1rem" }}>
                <button className="primary" onClick={() => settle("paid")}>
                  Approve payment
                </button>
                {order.status === "pending" && (
                  <button className="plain" onClick={() => settle("failed")}>
                    Decline payment
                  </button>
                )}
              </p>
            </>
          )}
        </>
      )}
      <p style={{ marginTop: "2rem" }}>
        <Link href="/store">Back to the store</Link>
      </p>
    </div>
  );
}
