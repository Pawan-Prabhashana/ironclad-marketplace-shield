export type Product = {
  id: string;
  title: string;
  brand: string;
  color: string;
  shop: string;
  price_cents: number;
  currency: string;
  rating: number;
  reviews: number;
};
export type SearchResult = Product & { reasons: string[]; found_by: string[]; relevance: number; score: number };
export type BoardRow = Product & { raw_score: number; trusted_score: number; raw_rating: number; raw_reviews: number };
export type Board = {
  query: string;
  unprotected: BoardRow[];
  protected: BoardRow[];
  raw_position: Record<string, number>;
  trusted_position: Record<string, number>;
};
export type Evidence = {
  accounts: number;
  reviewers: number;
  networks: number;
  devices: number;
  median_account_age_days: number;
  five_star_share: number;
  without_purchase_share: number;
  reviews_span_seconds: number;
};
export type Incident = {
  id: string;
  opened_at: string;
  updated_at: string;
  status: "contained" | "released";
  accounts: number;
  products: string[];
  titles: string[] | null;
  seconds_to_contain: number;
  evidence: Evidence;
};
export type Attack = {
  run: string;
  target: string;
  title: string;
  style: string;
  accounts: number;
  position: number;
  started: number;
};
export type Fake = { account: string; network: string; arrived: number; reviewed: boolean; contained: boolean };

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const reply = await fetch(`/api${path}`, {
    ...init,
    headers: { ...(init?.body ? { "content-type": "application/json" } : {}), ...init?.headers },
  });
  if (!reply.ok) {
    const body = await reply.json().catch(() => null);
    const detail = typeof body?.detail === "string" ? body.detail : "The request did not go through. Try again.";
    throw new ApiError(detail, reply.status);
  }
  return reply.json() as Promise<T>;
}

export const post = <T>(path: string, body?: unknown, headers?: HeadersInit) =>
  api<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body), headers });

export function money(cents: number, currency = "USD") {
  return new Intl.NumberFormat("en-US", { style: "currency", currency }).format(cents / 100);
}

export function seconds(value: number) {
  return value < 90 ? `${Math.round(value)} seconds` : `${Math.round(value / 60)} minutes`;
}

/** Tells the recommender what this visitor looked at. Losing one is harmless, so errors are ignored. */
export function track(type: "view" | "click", product: string) {
  void post("/events", { type, product }).catch(() => undefined);
}
