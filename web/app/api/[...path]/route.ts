import type { NextRequest } from "next/server";

export const dynamic = "force-dynamic";

const FORWARD = ["accept", "authorization", "content-type", "cookie", "idempotency-key", "x-session"];

/** Same-origin gateway to the API, so the browser needs no CORS and cookies stay first-party. */
async function forward(request: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const base = process.env.API_URL ?? "http://localhost:8000";
  const target = new URL(`/${path.map(encodeURIComponent).join("/")}`, base);
  target.search = request.nextUrl.search;

  const headers = new Headers();
  for (const name of FORWARD) {
    const value = request.headers.get(name);
    if (value) headers.set(name, value);
  }
  const client = request.headers.get("x-forwarded-for");
  if (client) headers.set("x-forwarded-for", client);

  try {
    const reply = await fetch(target, {
      method: request.method,
      headers,
      body: request.method === "GET" ? undefined : await request.arrayBuffer(),
      cache: "no-store",
      signal: request.signal,
    });
    const out = new Headers();
    for (const name of ["content-type", "cache-control", "retry-after", "x-request-id"]) {
      const value = reply.headers.get(name);
      if (value) out.set(name, value);
    }
    for (const cookie of reply.headers.getSetCookie()) out.append("set-cookie", cookie);
    return new Response(reply.body, { status: reply.status, headers: out });
  } catch {
    if (request.signal.aborted) return new Response(null, { status: 499 });
    return Response.json({ detail: "The search service is not running. Start it and try again." }, { status: 502 });
  }
}

export { forward as GET, forward as POST, forward as PATCH };
