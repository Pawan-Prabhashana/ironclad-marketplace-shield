"use client";

import { useEffect, useState } from "react";
import { api } from "@/lib/api";

type Models = {
  serving: number;
  versions: { name: string; version: number; stage: string; decision: string; created_at: string }[];
};
type Drift = { searches: number; worst_psi: number; drifted: boolean };
type Experiment = {
  key: string;
  name: string;
  variants: Record<string, { users: number; rate: number }>;
  removed_accounts: number;
  interval: [number, number] | null;
  split_is_healthy: boolean;
  conclusive: boolean;
};
const STAGE: Record<string, string> = { live: "Live", retired: "Retired", rejected: "Rejected", candidate: "Waiting" };

/** What the running system reports about itself. Hidden when the API is not reachable. */
export function Operations() {
  const [models, setModels] = useState<Models | null>(null);
  const [drift, setDrift] = useState<Drift | null>(null);
  const [tests, setTests] = useState<Experiment[]>([]);
  useEffect(() => {
    api<Models>("/models").then(setModels).catch(() => undefined);
    api<Drift>("/drift").then(setDrift).catch(() => undefined);
    api<Experiment[]>("/experiments").then(setTests).catch(() => undefined);
  }, []);
  if (!models) return null;
  return (
    <section style={{ marginTop: "4rem" }}>
      <h2>Running right now</h2>
      <p className="lede">
        {drift && drift.searches > 0
          ? `The ranker has handled ${drift.searches.toLocaleString("en-US")} recent searches. ${
              drift.drifted
                ? "They no longer look like the searches it was released for, so the next maintenance run will retrain it."
                : "They look like the searches it was released for, or there are too few to tell."
            }`
          : "No searches have been scored yet."}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Ranker version</th>
              <th>State</th>
              <th>Why</th>
              <th>Trained</th>
            </tr>
          </thead>
          <tbody>
            {models.versions.map((v) => (
              <tr key={`${v.name}${v.version}`}>
                <td>{v.version}</td>
                <td>{STAGE[v.stage] ?? v.stage}</td>
                <td className="wide">{v.decision}</td>
                <td>{new Date(v.created_at).toLocaleDateString()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {tests.map((test) => (
        <p key={test.key} className="lede" style={{ marginTop: "1.6rem" }}>
          <b>{test.name}</b>{" "}
          {Object.entries(test.variants)
            .map(([name, v]) => `${v.users} ${v.users === 1 ? "visitor" : "visitors"} saw ${name}`)
            .join(" and ")}
          . {test.conclusive ? "There is a clear answer." : "It is too early to say."}
        </p>
      ))}
    </section>
  );
}
