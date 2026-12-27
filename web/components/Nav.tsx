"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Logo, Wordmark } from "@/components/Logo";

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
        <Logo size={34} />
        <Wordmark height={13} />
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
