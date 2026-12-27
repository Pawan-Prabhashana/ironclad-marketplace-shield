"use client";

import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
import { type FormEvent, useEffect, useState } from "react";
import { ForYou } from "@/components/ForYou";
import { ApiError, api, money, type SearchResult } from "@/lib/api";

type Reply = { query: string; results: SearchResult[]; timing: { total_ms: number } };
const IDEAS = ["slowtide beach towel", "milo boots for dogs", "9x12 picture frame", "airpod 2 case cover"];

export function Store() {
  const router = useRouter();
  const query = useSearchParams().get("q") ?? "";
  const [text, setText] = useState(query);
  const [reply, setReply] = useState<Reply | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    setText(query);
    setError("");
    if (!query) return setReply(null);
    const stop = new AbortController();
    api<Reply>(`/search?q=${encodeURIComponent(query)}`, { signal: stop.signal })
      .then(setReply)
      .catch((problem) => {
        if (stop.signal.aborted) return;
        setReply(null);
        setError(problem instanceof ApiError ? problem.message : "The search did not go through. Try again.");
      });
    return () => stop.abort();
  }, [query]);

  const go = (q: string) => router.push(`/store?q=${encodeURIComponent(q)}`);
  const submit = (event: FormEvent) => {
    event.preventDefault();
    if (text.trim()) go(text.trim());
  };

  return (
    <div className="page">
      <h1>Search 24 shops at once</h1>
      <form className="searchbar" role="search" onSubmit={submit}>
        <input
          className="field"
          type="search"
          value={text}
          maxLength={200}
          onChange={(e) => setText(e.target.value)}
          aria-label="Search products"
          placeholder="What are you looking for?"
        />
        <button className="primary">Search</button>
      </form>
      <p className="try">
        Try{" "}
        {IDEAS.map((idea) => (
          <button key={idea} type="button" onClick={() => go(idea)}>
            {idea}
          </button>
        ))}
      </p>
      {error && (
        <p className="alert" role="alert">
          {error}
        </p>
      )}
      <div className="split">
        <section aria-label="Results">
          {reply && (
            <p className="meta" role="status">
              {reply.results.length === 0
                ? `Nothing matches “${reply.query}”. Try fewer or simpler words.`
                : `Top ${reply.results.length} results in ${Math.round(reply.timing.total_ms)} ms`}
            </p>
          )}
          {!reply && !error && <p className="meta">{query ? "Searching" : "Search for something, or pick an example above."}</p>}
          {reply && reply.results.length > 0 && (
            <ol className="results" style={{ marginTop: "0.8rem" }}>
              {reply.results.map((item) => (
                <li key={item.id} className="item">
                  <Link href={`/store/${item.id}`}>{item.title}</Link>
                  <span className="price">{money(item.price_cents, item.currency)}</span>
                  <span className="meta">
                    {item.shop}
                    {item.reviews > 0 && `, rated ${item.rating.toFixed(1)} by ${item.reviews} trusted ${item.reviews === 1 ? "buyer" : "buyers"}`}
                  </span>
                  {item.reasons.length > 0 && <span className="why">{item.reasons.join(". ")}.</span>}
                </li>
              ))}
            </ol>
          )}
        </section>
        <ForYou pulse={query} />
      </div>
    </div>
  );
}
