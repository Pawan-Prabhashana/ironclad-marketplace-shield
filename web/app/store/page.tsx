import type { Metadata } from "next";
import { Suspense } from "react";
import { Store } from "@/components/Store";

export const metadata: Metadata = { title: "Store" };

export default function Page() {
  return (
    <Suspense>
      <Store />
    </Suspense>
  );
}
