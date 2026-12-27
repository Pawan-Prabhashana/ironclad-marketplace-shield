"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  ["/", "Live defence"],
  ["/store", "Store"],
  ["/seller", "For shops"],
  ["/results", "Results"],
] as const;

export function Nav() {
  const path = usePathname();
  return (
    <header className="nav">
      <Link href="/" className="mark" aria-label="Ironclad home">
        <svg viewBox="0 0 28 28" width="26" height="26" aria-hidden="true">
          <path d="M2 5h24v9.5C26 20.5 20 25 14 27 8 25 2 20.5 2 14.500z" fill="currentColor" />
          <path d="M5.500 14.500h17" stroke="#f2b705" strokeWidth="2.600" />
        </svg>
        Ironclad
      </Link>
      <nav aria-label="Main">
        {LINKS.map(([href, label]) => {
          const current = href === "/" ? path === "/" : path.startsWith(href);
          return (
            <Link key={href} href={href} aria-current={current ? "page" : undefined}>
              {label}
            </Link>
          );
        })}
      </nav>
    </header>
  );
}
