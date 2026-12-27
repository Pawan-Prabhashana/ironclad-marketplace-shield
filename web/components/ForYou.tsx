"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { api, money, type Product } from "@/lib/api";

type Picks = { personal: boolean; results: Product[] };

/** Recommendations. ``pulse`` changes after each action, and the list follows. */
export function ForYou({ pulse }: { pulse: unknown }) {
  const [picks, setPicks] = useState<Picks | null>(null);
  useEffect(() => {
    let live = true;
    const load = () =>
      api<Picks>("/recommendations?limit=6")
        .then((next) => live && setPicks(next))
        .catch(() => undefined);
    void load();
    // The click travels through the event stream first, so look again once it has landed.
    const again = setTimeout(load, 900);
    return () => {
      live = false;
      clearTimeout(again);
    };
  }, [pulse]);
  if (!picks || picks.results.length === 0) return null;
  return (
    <aside className="side">
      <h2>{picks.personal ? "Picked for you" : "Well liked"}</h2>
      <p className="meta">
        {picks.personal ? "Based on what you just opened." : "Open a product and this list changes."}
      </p>
      <ul>
        {picks.results.map((item) => (
          <li key={item.id}>
            <Link href={`/store/${item.id}`}>{item.title}</Link>
            <span className="price">{money(item.price_cents, item.currency)}</span>
          </li>
        ))}
      </ul>
    </aside>
  );
}
