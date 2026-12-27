import type { Metadata } from "next";
import { Operations } from "@/components/Operations";
import containment from "@/reports/containment.json";
import experiment from "@/reports/experiment_validation.json";
import fraud from "@/reports/fraud_benchmark.json";
import recs from "@/reports/recommendation_benchmark.json";
import search from "@/reports/search_benchmark.json";
import shield from "@/reports/shield_benchmark.json";

export const metadata: Metadata = { title: "Results" };

type Bar = { name: string; value: number; label: string; tone?: "lead" | "bad" };

function Bars({ rows, max = 1, title }: { rows: Bar[]; max?: number; title: string }) {
  return (
    <ul className="bars" aria-label={title}>
      {rows.map((row) => (
        <li key={row.name} className="bar" title={`${row.name}: ${row.label}`}>
          <div className="top">
            <span>{row.name}</span>
            <b>{row.label}</b>
          </div>
          <div className="track">
            <div className={`fill ${row.tone ?? ""}`} style={{ width: `${Math.max(0.6, (row.value / max) * 100)}%` }} />
          </div>
        </li>
      ))}
    </ul>
  );
}

const percent = (value: number, digits = 0) => `${(100 * value).toFixed(digits)}%`;

export default function Results() {
  const judged = search.ranking_judged_products;
  const found = search.full_catalogue_retrieval;
  const unseen = shield.generalisation.unseen_styles;
  const seen = shield.generalisation.seen_styles;
  const wins = experiment.peeking.false_win_rate;
  const lift = experiment.bot_pollution;
  const yelp = Object.entries(fraud.datasets.yelp.models);
  const styles = Object.values(containment.styles);
  const ringsTotal = styles.length * containment.worlds_per_style;
  const ringsFound = Math.round(styles.reduce((sum, s) => sum + s.rings_found * containment.worlds_per_style, 0));
  const best = Math.max(...yelp.map(([, m]) => m.auprc.mean));
  return (
    <div className="page">
      <h1>What was measured, and how</h1>
      <p className="lede">
        Every number here comes from a script in the repository and data it never trained on. Where the data is simulated,
        it says so.
      </p>

      <section className="study">
        <div>
          <h2>Ranking search results</h2>
          <p>
            {search.test_queries.toLocaleString("en-US")} real Amazon searches the models never saw, with{" "}
            {search.test_judgements.toLocaleString("en-US")} human judgements.
          </p>
        </div>
        <div>
          <Bars
            title="Ranking quality"
            rows={Object.entries(judged).map(([name, m]) => ({
              name,
              value: m.ndcg,
              label: m.ndcg.toFixed(3),
              tone: name === "Ironclad reranker" ? "lead" : undefined,
            }))}
          />
          <p className="source">
            NDCG, where 1 is a perfect order. Random order already scores {judged["Random order"].ndcg.toFixed(2)} because
            most judged products are relevant, so compare the gaps and not the totals.
          </p>
        </div>
      </section>

      <section className="study">
        <div>
          <h2>Finding the right products</h2>
          <p>
            How many exact matches appear in the first 100 results, out of {found.catalogue.toLocaleString("en-US")}{" "}
            products.
          </p>
        </div>
        <div>
          <Bars
            title="Exact matches found in the first 100"
            rows={(["Dense", "BM25", "Hybrid"] as const).map((name) => ({
              name: { Dense: "Meaning only", BM25: "Keywords only", Hybrid: "Both together" }[name],
              value: found[name]["recall@100"],
              label: percent(found[name]["recall@100"], 1),
              tone: name === "Hybrid" ? "lead" : undefined,
            }))}
          />
          <p className="source">
            In the first 10 results keywords alone are still better, {percent(found.BM25["recall@10"], 1)} against{" "}
            {percent(found.Hybrid["recall@10"], 1)}. That is why a reranker decides the final order.
          </p>
        </div>
      </section>

      <section className="study">
        <div>
          <h2>Catching attacks nobody has seen</h2>
          <p>
            The detector trained on rushes and phone farms only. Then it met camouflaged and sleeper rings for the first
            time.
          </p>
        </div>
        <div>
          <Bars
            title="Fake accounts caught"
            rows={[
              { name: "Hand-written rules, familiar attacks", value: seen.hand_written_rules.recall, label: percent(seen.hand_written_rules.recall) },
              { name: "Ironclad, familiar attacks", value: seen.ironclad_shield.recall, label: percent(seen.ironclad_shield.recall), tone: "lead" },
              { name: "Hand-written rules, new attacks", value: unseen.hand_written_rules.recall, label: percent(unseen.hand_written_rules.recall, 1) },
              { name: "Ironclad, new attacks", value: unseen.ironclad_shield.recall, label: percent(unseen.ironclad_shield.recall), tone: "lead" },
            ]}
          />
          <p className="source">
            Simulated marketplaces. Both methods may wrongly flag about 1 in 500 honest accounts. New kinds of attack are
            clearly harder, so the live detector trains on all four. With that training it found{" "}
            {ringsFound} of {ringsTotal} new rings, and raised {containment.no_attack.false_incidents} false alarms over{" "}
            {containment.no_attack.honest_accounts.toLocaleString("en-US")} honest accounts.
          </p>
        </div>
      </section>

      <section className="study">
        <div>
          <h2>Fraud on public data</h2>
          <p>
            {fraud.datasets.yelp.nodes.toLocaleString("en-US")} Yelp reviews, {percent(fraud.datasets.yelp.fraud_rate)} of
            them labelled as fake. Average of {fraud.seeds} random splits.
          </p>
        </div>
        <div>
          <Bars
            title="Average precision on YelpChi"
            rows={yelp.map(([name, m]) => ({
              name,
              value: m.auprc.mean,
              label: m.auprc.mean.toFixed(3),
              tone: m.auprc.mean === best ? "lead" : undefined,
            }))}
          />
          <p className="source">Area under the precision-recall curve. The Amazon graph is in the repository report.</p>
        </div>
      </section>

      <section className="study">
        <div>
          <h2>Why live recommendations matter</h2>
          <p>
            {recs.people.toLocaleString("en-US")} real shoppers. Can we name their next purchase from{" "}
            {recs.items.toLocaleString("en-US")} products in ten guesses?
          </p>
        </div>
        <div>
          <Bars
            title="Next purchase guessed"
            max={0.08}
            rows={Object.entries(recs.methods).map(([name, m]) => ({
              name,
              value: m["hit@10"],
              label: percent(m["hit@10"], 1),
              tone: name.startsWith("Live") ? "lead" : undefined,
            }))}
          />
          <p className="source">Amazon Video Games purchases. The scale stops at 8%.</p>
        </div>
      </section>

      <section className="study">
        <div>
          <h2>Experiments that survive bots and impatience</h2>
          <p>{experiment.peeking.worlds.toLocaleString("en-US")} simulated experiments where the right answer is known.</p>
        </div>
        <div>
          <Bars
            title="False winners declared"
            max={0.3}
            rows={[
              { name: "Ordinary test, checked 20 times", value: wins.fixed_horizon_with_peeking, label: percent(wins.fixed_horizon_with_peeking, 1), tone: "bad" },
              { name: "Ordinary test, checked once", value: wins.fixed_horizon_one_look, label: percent(wins.fixed_horizon_one_look, 1) },
              { name: "Ironclad, checked 20 times", value: wins.always_valid_with_peeking, label: percent(wins.always_valid_with_peeking, 1), tone: "lead" },
            ]}
          />
          <p className="source">
            How often each method announces a winner when nothing changed. The scale stops at 30%. In a second test, bots
            turned a true gain of {(100 * lift.true_lift).toFixed(1)} points into {(100 * lift.mean_estimate.polluted).toFixed(1)}.
            Removing accounts with a filter that catches 90% of them brought it to{" "}
            {(100 * lift.mean_estimate.filtered).toFixed(1)}: closer, but still too high.
          </p>
        </div>
      </section>

      <Operations />
    </div>
  );
}
