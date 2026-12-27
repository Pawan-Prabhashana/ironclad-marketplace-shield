"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Crowd } from "@/components/Crowd";
import { Ladder } from "@/components/Ladder";
import { ApiError, api, type Attack, type Board, type Fake, type Incident, post, seconds } from "@/lib/api";

const SEARCHES = ["skirt", "tables", "halloween costumes", "picture frames"];
const STYLES = [
  ["burst", "Rush", "New accounts, all at once"],
  ["device_farm", "Phone farm", "Many accounts on a few phones"],
  ["camouflage", "Camouflage", "Older accounts that also review bestsellers"],
  ["slow_drip", "Sleeper", "Aged accounts on many networks"],
] as const;

export default function Defence() {
  const [query, setQuery] = useState<string>(SEARCHES[0]!);
  const [style, setStyle] = useState<string>("burst");
  const [board, setBoard] = useState<Board | null>(null);
  const [attack, setAttack] = useState<Attack | null>(null);
  const [fakes, setFakes] = useState<Fake[]>([]);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [elapsed, setElapsed] = useState(0);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const latest = useRef({ query, attack });
  latest.current = { query, attack };

  const refresh = useCallback(async () => {
    const { query: q, attack: a } = latest.current;
    try {
      const [nextBoard, nextIncidents, nextFakes] = await Promise.all([
        api<Board>(`/board?q=${encodeURIComponent(q)}`),
        api<Incident[]>("/incidents?limit=6"),
        a ? api<Fake[]>(`/demo/attack/${a.run}`) : Promise.resolve([]),
      ]);
      if (latest.current.query !== q) return;
      setBoard(nextBoard);
      setIncidents(nextIncidents);
      setFakes(nextFakes);
      setError("");
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "The connection dropped. Reconnecting.");
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [query, refresh]);

  useEffect(() => {
    const source = new EventSource("/api/live");
    for (const kind of ["refreshed", "incident_opened", "incident_grew"]) {
      source.addEventListener(kind, () => void refresh());
    }
    return () => source.close();
  }, [refresh]);

  const running = attack !== null && elapsed < 60;
  useEffect(() => {
    if (!attack) return;
    const timer = setInterval(() => setElapsed(Date.now() / 1000 - attack.started), 500);
    return () => clearInterval(timer);
  }, [attack]);

  async function launch() {
    setBusy(true);
    setError("");
    try {
      const plan = await post<Attack>("/demo/attack", { query, style, accounts: 45, seconds: 20 });
      setFakes([]);
      setElapsed(0);
      setAttack(plan);
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "The attack did not start. Try again.");
    } finally {
      setBusy(false);
    }
  }

  async function reset() {
    setBusy(true);
    try {
      await post("/demo/reset");
      setAttack(null);
      setFakes([]);
      setElapsed(0);
      await refresh();
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : "Nothing was cleared. Try again.");
    } finally {
      setBusy(false);
    }
  }

  const mine = attack ? incidents.find((i) => i.products.includes(attack.target)) : undefined;
  const raw = attack && board ? board.raw_position[attack.target] : undefined;
  const held = attack && board ? board.trusted_position[attack.target] : undefined;

  return (
    <>
      <section className="hero">
        <h1>Fake reviews can’t buy the top spot here</h1>
        <p>
          Send in 45 fake accounts and watch one search ranked two ways. One ranking believes everybody. The other is
          Ironclad, which has to work out who is fake on its own.
        </p>
      </section>

      <section className="controls" aria-label="Set up an attack">
        <fieldset>
          <legend>Search to attack</legend>
          <div className="choices">
            {SEARCHES.map((name) => (
              <label key={name} className="choice">
                <input
                  type="radio"
                  name="query"
                  checked={query === name}
                  disabled={running && elapsed < 25}
                  onChange={() => {
                    setQuery(name);
                    setAttack(null);
                    setFakes([]);
                  }}
                />
                <span>{name}</span>
              </label>
            ))}
          </div>
        </fieldset>
        <fieldset>
          <legend>How the fakes behave</legend>
          <div className="choices">
            {STYLES.map(([id, name, about]) => (
              <label key={id} className="choice" title={about}>
                <input type="radio" name="style" checked={style === id} onChange={() => setStyle(id)} />
                <span>{name}</span>
              </label>
            ))}
          </div>
          <p className="hint">{STYLES.find(([id]) => id === style)?.[2]}</p>
        </fieldset>
        <div className="actions">
          <button className="attack" onClick={launch} disabled={busy || (running && elapsed < 25) || !board}>
            Launch attack
          </button>
          <button className="plain" onClick={reset} disabled={busy}>
            Clear all attacks
          </button>
        </div>
      </section>

      {error && (
        <p className="alert" role="alert">
          {error}
        </p>
      )}

      <p className="status" role="status">
        {!attack && "No attack is running. Both rankings agree, because nobody has been lying."}
        {attack && !mine && `“${attack.title}” started at position ${attack.position}. Fake accounts are promoting it now.`}
        {attack &&
          mine &&
          `Contained ${seconds(mine.seconds_to_contain)} after the first fake click. The product sits at position ${raw} without Ironclad and position ${held} with it.`}
      </p>

      {board ? <Ladder board={board} target={attack?.target} /> : !error && <p className="loading">Loading rankings</p>}

      {attack && <Crowd attack={attack} fakes={fakes} elapsed={Math.min(elapsed, 90)} />}

      <section className="cases">
        <h2>Contained rings</h2>
        {incidents.length === 0 ? (
          <p>None yet. Launch an attack to see how Ironclad explains what it found.</p>
        ) : (
          <ul>
            {incidents.map((incident) => (
              <li key={incident.id}>
                <h3>{incident.titles?.[0] ?? "Product removed"}</h3>
                <p>
                  {incident.accounts} accounts on {incident.evidence.networks} networks and {incident.evidence.devices}{" "}
                  devices. {Math.round(incident.evidence.five_star_share * 100)}% of their reviews gave five stars, and{" "}
                  {Math.round(incident.evidence.without_purchase_share * 100)}% came from accounts that never bought the
                  product. Contained in {seconds(incident.seconds_to_contain)}.
                </p>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}
