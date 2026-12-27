"use client";

import { useState } from "react";
import type { Attack, Fake } from "@/lib/api";

const W = 720;
const ROW = 26;
const LEFT = 92;

/** Each dot is one fake account, placed by when it arrived and which network it came from. */
export function Crowd({ attack, fakes, elapsed }: { attack: Attack; fakes: Fake[]; elapsed: number }) {
  const [hover, setHover] = useState<Fake | null>(null);
  const networks = [...new Set(fakes.map((f) => f.network))].sort();
  const shown = networks.slice(0, 12);
  const span = Math.max(30, Math.ceil((elapsed + 5) / 10) * 10, ...fakes.map((f) => f.arrived - attack.started + 2));
  const x = (t: number) => LEFT + (Math.max(t, 0) / span) * (W - LEFT - 16);
  const height = Math.max(shown.length, 3) * ROW + 34;
  const caught = fakes.filter((f) => f.contained).length;
  const ticks = Array.from({ length: Math.floor(span / 10) + 1 }, (_, i) => i * 10).filter((t) => span <= 60 || t % 30 === 0);
  return (
    <figure className="crowd">
      <figcaption>
        <h3>The ring arriving</h3>
        <p>
          {fakes.length === 0
            ? "The first fake accounts are on their way."
            : `${fakes.length} fake accounts so far, ${caught} contained.`}
        </p>
        <ul className="legend">
          <li>
            <svg viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="5.500" className="loose" /></svg>
            Still trusted
          </li>
          <li>
            <svg viewBox="0 0 14 14" aria-hidden="true"><circle cx="7" cy="7" r="5.500" className="caught" /></svg>
            Contained
          </li>
        </ul>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${height}`} role="img" aria-label={`${fakes.length} fake accounts, ${caught} contained`}>
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={4} y2={height - 24} className="grid" />
            <text x={x(t)} y={height - 8} textAnchor="middle" className="tick">
              {t === 0 ? "Start" : `${t}s`}
            </text>
          </g>
        ))}
        {shown.map((network, row) => (
          <g key={network}>
            <text x={0} y={row * ROW + 22} className="tick">
              Network {row + 1}
            </text>
            {fakes
              .filter((f) => f.network === network)
              .map((fake) => (
                <circle
                  key={fake.account}
                  cx={x(fake.arrived - attack.started)}
                  cy={row * ROW + 18}
                  r={6}
                  className={fake.contained ? "caught" : "loose"}
                  onPointerEnter={() => setHover(fake)}
                  onPointerLeave={() => setHover(null)}
                />
              ))}
          </g>
        ))}
      </svg>
      <p className="readout" aria-live="off">
        {hover
          ? `Arrived ${Math.max(0, Math.round(hover.arrived - attack.started))} seconds in, ${
              hover.reviewed ? "left a review" : "only clicked"
            }, ${hover.contained ? "now ignored" : "still counted"}.`
          : networks.length > shown.length
            ? `${networks.length - shown.length} more networks are not drawn.`
            : "Point at a dot to see what that account did."}
      </p>
    </figure>
  );
}
