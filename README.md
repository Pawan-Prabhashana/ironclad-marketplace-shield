<p align="center"><img src="docs/images/logo.svg" alt="Ironclad" width="420"></p>

# Ironclad

[![ci](https://github.com/Pawan-Prabhashana/ironclad-marketplace-shield/actions/workflows/ci.yml/badge.svg)](https://github.com/Pawan-Prabhashana/ironclad-marketplace-shield/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Marketplace search and recommendations that keep working while fake accounts attack them.

![One search ranked twice during an attack: the promoted product is first without Ironclad and back at its honest position with it](docs/images/defence.png)

Sellers buy fake reviews because they work. Every click and star rating a ranking learns from is
also a way to manipulate it. Ironclad treats that as part of the ranking problem: it finds rings of
accounts that act together, stops believing them, and repairs search results, recommendations,
A/B tests and training data that they touched. Nobody has to press a button.

## Try it

You need Docker with about 6 GB of memory.

```bash
git clone https://github.com/Pawan-Prabhashana/ironclad-marketplace-shield.git ironclad
cd ironclad
docker compose up --build
```

Open http://localhost:3000 and press **Launch attack**. 45 fake accounts start promoting a product.
Watch the two rankings split.

| Page | What to try |
| --- | --- |
| Live defence | Four attack styles, two rankings, and the evidence behind each decision |
| Store | Search 20,321 real Amazon products. Open one and the recommendations change |
| For shops | Sign in as `kestrel-outdoor@demo.shop` with `ironclad-demo` |
| Results | Every benchmark below, plus the state of the running models |

**On a slow connection or a small machine**, run
`docker compose -f docker-compose.light.yml up --build`. It leaves out Kafka and Elasticsearch, the two
heaviest downloads, and uses Redis and Postgres for the same jobs. Everything on screen works the same.

If port 3000 is taken, use `WEB_PORT=3005 docker compose up --build`.

## Results

Every number comes from a script in this repository and lands in [`reports/`](reports). Reproduce
them with `make data train reports`, and the speed test with `make load`.

### Search ranking

ESCI, Amazon's public search benchmark: 8,956 US test queries and 181,701 human judgements that no
model here trained on.

| Method | NDCG | 95% interval | NDCG@10 |
| --- | ---: | ---: | ---: |
| Random order | 0.747 | 0.743 to 0.750 | 0.577 |
| BM25 | 0.827 | 0.823 to 0.830 | 0.705 |
| Two-tower encoder | 0.824 | 0.821 to 0.827 | 0.705 |
| **Ironclad reranker** | **0.844** | 0.841 to 0.847 | **0.735** |

The dataset's authors report 0.83 for their BERT baseline. Their figure covers three languages, so
the two are not directly comparable. Ironclad's encoder is a 27 MB file that trained in 14 minutes
on two CPU cores.

Searching all 482,105 products, keywords and meaning together find 61.5% of exact matches in the
first 100 results, against 58.5% for keywords alone. In the first 10, keywords alone are still
better (30.7% against 27.8%), which is why a reranker decides the final order.

### Stopping attacks

300 simulated marketplace weeks that the detector never saw, 60 for each row.

| Attack | Rings found | Fake accounts contained |
| --- | ---: | ---: |
| Rush: new accounts, all at once | 100% | 100% |
| Phone farm: many accounts, few devices | 100% | 100% |
| Camouflage: older accounts that also review bestsellers | 100% | 100% |
| Sleeper: aged accounts, spread over days | 98% | 98% |
| No attack, 155,748 honest accounts | 0 false incidents | |

42 honest accounts were swept up in the 240 weeks that had an attack. In the live demo a ring is
contained about 20 seconds after its first click.

**This is simulation, and I wrote both sides of it**, so treat these figures as proof that the
system works and not as a forecast for a real marketplace. The harder question is what happens
when an attack is new. Trained on rushes and phone farms only, then tested on the other two:

| Tested on unfamiliar attacks | Fake accounts caught | Honest accounts flagged |
| --- | ---: | ---: |
| Hand-written rules | 0.1% | 0.2% |
| Ironclad's classifier | 44% | 0.2% |

### Fraud detection on public graphs

Average precision over 3 random splits.

| Method | YelpChi (45,954 reviews) | Amazon (8,639 users) |
| --- | ---: | ---: |
| Logistic regression | 0.391 | 0.892 |
| LightGBM | 0.832 | 0.904 |
| Relation GraphSAGE, a graph neural network | 0.792 | 0.921 |
| **LightGBM + neighbourhood features** | **0.896** | **0.924** |

The graph helps a lot. The graph *neural network* does not beat boosted trees that are given
neighbourhood averages, so the live detector uses the simpler model. The Amazon labels are weak: a
user counts as a fraudster when fewer than 20% of their votes were helpful.

### Live recommendations

29,341 real shoppers, guessing each one's next purchase from 23,714 products in ten tries.

| Method | Hit rate |
| --- | ---: |
| Popularity | 2.2% |
| **Session vector, updated on every action** | **6.8%** |
| The same vector, one action behind | 4.7% |
| The same vector, five actions behind | 2.0% |

Being a few actions late costs most of the benefit, which is the case for a stream over a nightly
job.

### Experiments

| 2,000 simulated tests where nothing changed | False winners |
| --- | ---: |
| Ordinary t-test, checked 20 times | 25.1% |
| Ordinary t-test, checked once | 5.1% |
| **Confidence sequence, checked 20 times** | **0.9%** |

In a second test, bots turned a true gain of 1.0 points into 4.6. A filter that catches 90% of them
brings it back to 1.4. Closer, but still too high, and worth knowing.

### Speed

`/search` on a cloud machine with 2 shared cores that also ran the database, the worker and the load
generator, using the Postgres search backend:

| Shoppers at once | Searches per second | p50 | p95 | p99 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 22 | 41 ms | 74 ms | 109 ms |
| 4 | 43 | 89 ms | 139 ms | 185 ms |
| 16 | 43 | 361 ms | 525 ms | 620 ms |

That machine is full at 43 searches per second. The API keeps no state, so it scales by adding
copies, but larger setups have not been measured.

## How it works

```mermaid
flowchart LR
    S[Shoppers] --> W[Web] --> A[API]
    A -->|events| K[(Kafka)]
    K --> R[Worker]
    R --> P[(Postgres<br/>pgvector)]
    R -->|session vectors| D[(Redis)]
    R --> H{Shield}
    H -->|trust, incidents,<br/>clean statistics| P
    A --> E[(Elasticsearch)]
    A --> P
    A --> D
    F[Airflow] -->|drift, retrain,<br/>promote or reject| M[Model registry]
    M -->|swapped while running| A
```

**A search** collects 100 candidates by keyword (Elasticsearch) and 100 by meaning (pgvector), then a
LambdaMART model in ONNX orders them by relevance. Reputation, meaning trusted ratings and demand,
decides between products of similar relevance. It fades out for weaker matches, so a popular stroller
never beats a pair of shoes.

**The shield** looks at the last week of events every two seconds when something changed:

1. Builds 20 features per account. The strongest describe *lockstep*: reviewing the same products at
   the same moments as other accounts, weighted down for bestsellers. Dense blocks of accounts and
   products are found by peeling, after [FRAUDAR](https://doi.org/10.1145/2939672.2939747).
2. Scores accounts, then groups suspects by the product they push. A bestseller that several rings
   review as cover is recognised as cover.
3. Adds accounts that pushed the same product from the same network or device. A ring's clicks arrive
   before its reviews, and would otherwise count as demand.
4. Opens an incident with evidence, sets trust to zero and rebuilds the product's statistics.

One odd account is never punished alone. Containment needs a group of at least six, and a person can
overrule it for good with `ironclad release <incident>`.

**The autopilot** keeps the ranker healthy. It compares live searches with a recorded baseline,
retrains with clicks from trusted accounts, and promotes the new model only if a paired bootstrap says
it is better and not worse than the live one. Files are checked by SHA-256, swapped without a restart,
and `ironclad rollback` returns to the previous version.

| Part | Code |
| --- | --- |
| Ring detection and the shield | [`fraud/rings.py`](src/ironclad/fraud/rings.py), [`fraud/shield.py`](src/ironclad/fraud/shield.py) |
| Attack simulator | [`fraud/simulator.py`](src/ironclad/fraud/simulator.py) |
| Hybrid search and reranking | [`search/service.py`](src/ironclad/search/service.py), [`search/features.py`](src/ironclad/search/features.py) |
| Kafka and Redis streams | [`stream/bus.py`](src/ironclad/stream/bus.py), [`stream/worker.py`](src/ironclad/stream/worker.py) |
| A/B tests and off-policy evaluation | [`experiments/`](src/ironclad/experiments) |
| Drift, registry, autopilot | [`mlops/`](src/ironclad/mlops), [`dags/`](dags) |
| PayHere, Stripe and the ledger | [`payments/`](src/ironclad/payments) |
| Row-level tenant isolation | [`002_tenancy.sql`](src/ironclad/db/migrations/002_tenancy.sql) |

## Built to be trusted

- **Tenants are separated by Postgres**, with row-level security and an app role that owns nothing. A
  forgotten `WHERE` cannot leak one shop to another. Tests try to cross the line.
- **Events are counted once.** Kafka delivers at least once, writes are idempotent, and malformed
  events go to a dead-letter topic.
- **Money is applied once.** Webhooks are verified, replays are ignored, a late failure cannot undo a
  payment, and the database refuses a ledger that does not sum to zero. Card details never reach this
  code.
- **Training and serving share their code.** Keyword features are computed from statistics saved with
  the model, never from Elasticsearch scores. Every ONNX export is compared with the original model.
- **Operations are closed by default.** Outside the demo, incidents and experiments need an operator key,
  and the attack buttons do not exist.
- **Addresses are never stored.** Networks are kept as keyed hashes.

## Operations

```bash
docker compose --profile ops up --build
```

| Tool | Address |
| --- | --- |
| Airflow, for daily drift checks and weekly retraining | http://localhost:8080 |
| MLflow, for training runs | http://localhost:5001 |
| Grafana | http://localhost:3001 |
| Prometheus and alerts | http://localhost:9090 |

Airflow prints its admin password in its log: `docker compose logs airflow | grep password`.

## Develop

```bash
make install     # needs uv
make lint test   # tests need Postgres with pgvector, and Redis
make data train  # rebuild every model from raw data
```

Without Kafka and Elasticsearch, `IRONCLAD_EVENT_BUS=redis` and `IRONCLAD_SEARCH_BACKEND=postgres` run the
same product on two services. These are the defaults outside Docker.

## Data

| Dataset | Used for | Licence |
| --- | --- | --- |
| [Shopping Queries (ESCI)](https://github.com/amazon-science/esci-data) | Search models, demo catalogue | Apache 2.0 |
| [YelpChi and Amazon fraud graphs](https://github.com/YingtongDou/CARE-GNN) | Fraud benchmark | Apache 2.0 repository |
| [Open Bandit sample](https://github.com/st-tech/zr-obp) | Checking off-policy evaluation | Apache 2.0 repository |
| [Amazon Video Games sequences](https://github.com/kang205/SASRec) | Recommendation benchmark | Apache 2.0 repository |

`ironclad download` fetches them, checks them against pinned checksums where the source is a fixed
file, and prepares them. **Product text is real. Shops, prices, shoppers and their history in the demo
are invented.**

## Limits

- The live detector has only met attacks I could imagine. A real deployment needs confirmed cases from
  that marketplace, and a person to review incidents.
- Someone with many real, unrelated devices and networks, moving slowly, can still get through. The aim
  is to make manipulation expensive.
- For about 20 seconds before containment, a fake product does rise in the protected ranking too.
- The shield reads its whole window on each pass: 0.7 seconds for 46,000 events. Beyond a few million
  events a week it needs incremental features.
- The Open Bandit sample is small. The true click rate falls inside the estimated interval for all three
  campaigns, but the intervals are wide.
- Live experiments and trusted-click training work, but no real shoppers have used them yet.

## Licence

[Apache 2.0](LICENSE). Data attributions are in [NOTICE](NOTICE).
