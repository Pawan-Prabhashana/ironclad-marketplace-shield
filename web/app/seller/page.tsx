import type { Metadata } from "next";
import { Seller } from "@/components/Seller";

export const metadata: Metadata = { title: "For shops" };

export default function Page() {
  return <Seller />;
}
