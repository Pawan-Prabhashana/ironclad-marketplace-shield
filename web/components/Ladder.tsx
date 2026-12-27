"use client";

import { useEffect, useRef, useState } from "react";
import type { Board, BoardRow } from "@/lib/api";

const ROWS = 10;
const HEIGHT = 46;

function Column({ rows, target, label, note, side }: {
  rows: BoardRow[];
  target?: string;
  label: string;
  note: string;
  side: "raw" | "trusted";
}) {
  return (
    <section className={`column ${side}`} aria-label={label}>
      <h3>{label}</h3>
      <p>{note}</p>
      <ol style={{ height: ROWS * HEIGHT }}>
        {rows.slice(0, ROWS).map((row, i) => {
          const reviews = side === "raw" ? row.raw_reviews : row.reviews;
          return (
            <li
              key={row.id}
              className={row.id === target ? "rung target" : "rung"}
              style={{ transform: `translateY(${i * HEIGHT}px)`, height: HEIGHT }}
            >
              <span className="place">{i + 1}</span>
              <span className="name" title={row.title}>
                {row.title}
              </span>
              <span className="count">
                {reviews} {reviews === 1 ? "review" : "reviews"}
              </span>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

type Ends = Record<string, [number, number]>;

/** Moves each line's ends smoothly, in step with the rows beside it. */
function useGlide(goal: Ends): Ends {
  const [now, setNow] = useState(goal);
  const from = useRef(goal);
  const key = JSON.stringify(goal);
  useEffect(() => {
    const target = JSON.parse(key) as Ends;
    const start = from.current;
    const began = performance.now();
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let frame = 0;
    const step = (at: number) => {
      const t = still ? 1 : Math.min((at - began) / 700, 1);
      const eased = 1 - (1 - t) ** 3;
      const next = Object.fromEntries(
        Object.entries(target).map(([id, end]) => {
          const begin = start[id] ?? end;
          return [id, [begin[0] + (end[0] - begin[0]) * eased, begin[1] + (end[1] - begin[1]) * eased]];
        }),
      ) as Ends;
      from.current = next;
      setNow(next);
      if (t < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [key]);
  return now;
}

/** The same search ranked twice, with a line joining each product's two positions. */
export function Ladder({ board, target }: { board: Board; target?: string }) {
  const middle = (position: number) => (position - 0.5) * HEIGHT;
  const ends = useGlide(
    Object.fromEntries(
      board.unprotected
        .slice(0, ROWS)
        .map((row, i) => [row.id, [i + 1, Math.min(board.trusted_position[row.id] ?? ROWS + 4, ROWS + 4)]]),
    ),
  );
  const held = target ? board.trusted_position[target] : undefined;
  return (
    <div className="ladder">
      <Column
        side="raw"
        rows={board.unprotected}
        target={target}
        label="Without Ironclad"
        note="Believes every account"
      />
      <svg className="links" viewBox={`0 0 100 ${ROWS * HEIGHT}`} preserveAspectRatio="none" aria-hidden="true">
        {Object.entries(ends).map(([id, [left, right]]) => (
          <path
            key={id}
            className={id === target ? "link target" : "link"}
            vectorEffect="non-scaling-stroke"
            d={`M 0 ${middle(left)} C 50 ${middle(left)} 50 ${middle(right)} 100 ${middle(right)}`}
          />
        ))}
      </svg>
      <Column
        side="trusted"
        rows={board.protected}
        target={target}
        label="With Ironclad"
        note="Believes accounts that earned it"
      />
      {held !== undefined && held > ROWS && (
        <p className="offboard">The promoted product is at position {held} here, below what fits on this list.</p>
      )}
    </div>
  );
}
