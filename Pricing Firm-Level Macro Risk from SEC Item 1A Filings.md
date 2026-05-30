# Pricing Firm-Level Macro Risk from SEC Item 1A Filings

## Executive summary

The strongest single project I would recommend is a **point-in-time textual asset-pricing study of firm-level macro and operational risk exposures extracted from SEC Item 1A risk-factor disclosures**. In practical terms, you would build a monthly and event-time equity signal that maps each firm’s disclosed exposure to topics such as inflation, rates, labour, supply chains, energy inputs, regulation, cybersecurity and financing conditions, and then tests whether those exposures price subsequent returns when the corresponding shocks materialise. This is a materially different direction from the uploaded production-network note, which already develops a supply-chain/news-propagation strategy; here the central object is not a firm-to-firm production graph, but a **firm-to-risk-topic exposure surface** derived from official filings. fileciteturn0file4 citeturn7view1turn7view3turn46view0

The project is PhD-level for three reasons. First, the identification problem is real and interesting: SEC filings give you **ex ante**, filing-date-clean statements of what management says is materially risky, while ALFRED/FRED and official release calendars let you align those disclosures with real-time macro information rather than revised hindsight data. Second, the econometrics naturally span cross-sectional asset pricing, event studies and conditional factor models. Third, the machine-learning layer is economically disciplined rather than ornamental: embeddings, clustering, sparse regularisation and gradient boosting all serve the narrower question of whether textual risk exposures contain priced information beyond standard characteristics and benchmark factors. SEC forms explicitly require Item 1A risk-factor disclosure in Form 10-K, while Form 10-Q requires disclosure of **material changes** in risk factors, which is exactly what makes the signal point-in-time and updateable. ALFRED exists precisely to recover the vintage of data available on a given historical date. citeturn7view1turn7view3turn23view0turn22view0

My recommended default sample is **January 2006 to December 2025**, subject to your actual WRDS entitlement and filing coverage. That start date is defensible because ALFRED provides economic-data vintages “since 2006”, while SEC filing availability and modern parsing quality are substantially better in the post-2005 period. On the market-data side, CRSP provides survivor-bias-free daily and monthly equity histories, delisting information and permanent identifiers, and the CRSP/Compustat Merged database provides the historical identifier bridge to fundamentals. citeturn23view0turn14view0turn15view0

The recommended implementation is **Python-first, R-optional**. Use WRDS through PyWRDS and server-side extraction; use SentenceTransformers for filing embeddings and clustering/topic work; estimate transparent benchmarks with panel regressions and local projections; use Elastic Net and LightGBM as the main predictive workhorses; and reserve graph methods as a second-phase extension rather than the core paper. WRDS officially supports browser workflows, Jupyter, RStudio Server, the WRDS Cloud and local Python/R access; the PyWRDS package exposes `list_libraries()`, `list_tables()` and `describe_table()`, which is important because exact library/table names can differ by subscription and product version. citeturn29view1turn17view0turn35view1turn36view3turn38view0

If executed well, the project yields a rare combination of outputs that read strongly both academically and in quant hiring: a publishable paper, a clean codebase, a disclosure-aware factor engine, a figure pack, a reproducible documentation site, and a convincing demo notebook/dashboard. The remainder of this report gives the exact project question, data plan, modelling stack, robustness design, visualisation pack, repository structure, compute plan and milestone schedule. citeturn40view4turn45view1turn39view0turn40view0turn40view2turn44view0turn43view0

## Why this is the right project

The project idea is:

**Do point-in-time Item 1A and 10-Q risk-factor disclosures reveal firm-specific exposure to macro and operational shocks that is not fully priced in the cross-section of stock returns?**

That question is economically natural because Item 1A is not free-form marketing prose. In Form 10-K, the SEC requires registrants to set forth, under the caption “Risk Factors”, the risks described in Regulation S-K Item 105 that are applicable to the registrant; in Form 10-Q, firms must set forth any **material changes** from the risks previously disclosed in the 10-K. In other words, management is repeatedly telling the market which shocks matter and when those risks changed. That makes risk-factor text unusually well-suited to a point-in-time characteristic in asset pricing, especially compared with web text or post hoc narrative data. citeturn7view1turn7view3turn6view0

This project is also attractive because there is already evidence that disclosure-derived risk measures can matter for returns. Recent work on cyber risk, for example, finds that machine-learned disclosure-based cyber exposure carries cross-sectional pricing content, and recent NLP work shows that structured extraction of 10-K risk disclosures is feasible at scale. Your project would generalise that logic from one narrow topic to a **multi-topic risk map** tied to official macro and market states rather than one hand-built dictionary theme. citeturn32academia7turn31academia3

Three project framings are possible, but only one should be the flagship. A purely monthly cross-sectional design is simple and publishable, but it undersells the timing advantage of filings. A pure event-study design around macro releases is sharp on identification, but it can understate the slow-moving component of expected returns. The best design is therefore a **hybrid conditional factor model**: estimate persistent monthly exposures from filing text, interact them with real-time topic shocks, and evaluate both monthly return prediction and event-time abnormal returns around large releases. That hybrid structure is also the easiest to explain to interviewers and the easiest to visualise. The release infrastructure for FRED, BLS and BEA is official and programmatic, and ALFRED gives you the required vintage discipline. citeturn22view0turn23view0turn24view0turn25view0

The core research questions and hypotheses can be fixed at the outset:

| Research question | Operational hypothesis | Testable implication |
|---|---|---|
| Are disclosed risk exposures priced? | Firms with higher exposure to a risk topic should load more strongly on that topic’s realised shock | High-exposure minus low-exposure portfolios move more on topic-shock days and earn distinct average returns |
| Does the market underreact to the mapping from disclosure to shock? | A topic shock should predict subsequent abnormal returns for firms whose latest disclosures emphasised that topic | Positive out-of-sample return prediction at 1M and 3M horizons after controlling for standard characteristics |
| Do quarterly risk updates matter? | New or intensified topics in 10-Q Item 1A should have incremental pricing content beyond the last 10-K | Exposure change variables carry independent predictive power |
| Are some topics more economically powerful than others? | Inflation, rates, financing, labour and cyber themes should dominate weaker generic topics | Sparse models retain only a subset of topics; topic-managed factors show unequal prices of risk |
| Is the signal mainly characteristic-based or factor-based? | Some of the return variation should be compressible into latent topic factors rather than only stock-specific effects | IPCA / sparse factor discovery extracts a small number of priced latent topic factors |

The important open design choice is the exact taxonomy. I would not start with hundreds of model-generated micro-topics. I would start with a **hierarchical taxonomy of roughly 12–20 economically interpretable topics** and only then allow finer latent subtopics as an extension. That gives you a paper that reads clearly, while still leaving room for a higher-capacity second-stage model. The recent taxonomy-aligned extraction literature on 10-K risk factors supports this general direction. citeturn31academia3

## Research design and hypotheses

The signal should have two layers. The first is a **firm-topic exposure matrix** \(E_{i,k,t}\), measured only with information available at filing date \(t\). The second is a **topic-shock series** \(S_{k,t}\), built from official macro releases, financial conditions and benchmark market movements. The tradeable object is then a managed signal such as:

\[
X_{i,t}=\sum_k E_{i,k,t-1}\times S_{k,t}
\]

with variants for persistence, non-linearity, asymmetry and recent disclosure changes. In plain language: a firm should react more to inflation news if it has recently disclosed strong inflation/input-cost exposure, more to labour-market news if it has disclosed labour intensity or wage risk, and more to cyber/regulatory events if those themes dominate its own risk disclosures.

The causal benchmark should be **local projections around scheduled release dates**, not just rolling return regressions. Local projections are well-suited to horizon-by-horizon impulse-response estimation, and the contemporary inference literature is mature enough to support that choice. The event study should therefore estimate the path of abnormal returns over horizons such as 1 day, 5 days, 20 days and 60 trading days after large topic shocks, conditioning on pre-existing disclosure exposure. citeturn34academia2

For the shock layer, I would define three nested versions. The baseline version uses official realised releases and market state variables. The stronger version uses **real-time vintages** from ALFRED to eliminate revision bias. The strongest version, if your subscriptions permit an expectations dataset later, replaces realised changes with release surprises relative to contemporaneous expectations. The first two are fully implementable with primary official sources today; the third is optional and should not block the project. FRED’s API is explicitly built to retrieve release and series data programmatically, and ALFRED is built to retrieve the vintage available on a specific date in history. The BLS and BEA both publish API access and release schedules. citeturn22view0turn23view0turn24view0turn25view0

The paper should therefore be organised around four empirical blocks. The first block validates the text layer: does the taxonomy make sense, are exposure scores stable absent new filings, and do 10-Q updates move sensible topics? The second block prices exposures with Fama-MacBeth-style cross-sectional regressions and characteristic-managed portfolios. The third block estimates local-projection impulse responses around topic shocks. The fourth block compares predictive models out of sample and asks whether a sparse, disclosure-based factor structure improves on standard anomalies and benchmark factors from the French Data Library. citeturn26view0turn34academia2

A compact but effective sample design is shown below.

| Component | Recommended default |
|---|---|
| Geography | U.S. common stocks only |
| Frequency | Monthly signal formation with daily event windows |
| Sample | 2006-01 to 2025-12 by default |
| Universe | CRSP common shares with price, size and liquidity floors; exclude microcap tails in the main paper |
| Information timing | Exposure becomes active only on filing acceptance date; remains active until replaced |
| Main horizons | Next month, next quarter, and event-time 1D/5D/20D/60D |
| Benchmarks | FF 3 / FF 5, momentum, liquidity and standard firm characteristics |
| Main null | Disclosure text adds no incremental pricing content once standard controls are included |

The filing-date rule is non-negotiable. Form 10-K filing deadlines vary by filer status, and Form 10-Q only updates material changes, so the signal must be activated on actual filing date rather than fiscal period end. That one implementation choice will separate a serious project from a leaky one. citeturn6view0turn7view3

## Data architecture and preprocessing

The data stack should be built around **official disclosures plus WRDS market/fundamental infrastructure**. Because exact SEC and I/B/E/S table names vary by entitlement, the first code module should automate schema discovery through PyWRDS and write a frozen `schema_map.yml`. PyWRDS explicitly supports library listing, table listing and table description, and WRDS officially supports access through web queries, Jupyter, RStudio Server, the WRDS Cloud and local programming environments. citeturn17view0turn29view1

The required source map is as follows.

| Layer | Primary source | Likely WRDS family or official feed | Role in project |
|---|---|---|---|
| Filing text and metadata | SEC | WRDS SEC parsed filings if entitled; otherwise SEC EDGAR full text / EDGAR APIs | Item 1A text, filing date, form type, CIK, accession |
| Equity returns and identifiers | CRSP | CRSP U.S. Stock Databases | Daily/monthly returns, prices, shares, delistings, PERMNO/PERMCO |
| Fundamentals | Compustat | Compustat North America annual and quarterly | Accounting controls and characteristic construction |
| Linkage | CRSP + Compustat | CCM / link-only tables | Point-in-time mapping between PERMNO and GVKEY |
| Benchmark factor data | Kenneth French Data Library | Official FF factors and reference portfolios | Standard asset-pricing benchmarks |
| Macro vintages and release data | St. Louis Fed | FRED / ALFRED | Real-time macro states and vintage discipline |
| Official macro release series | BLS / BEA / Fed / EIA | APIs and release calendars | Topic shocks aligned to scheduled releases |
| Optional attention controls | LSEG I/B/E/S if entitled | account-discovered history and link tables | Analyst coverage, revisions, dispersion |
| Optional crowding controls | CRSP Mutual Fund database | fund history and holdings from 2003 onward | Active/passive ownership pressure |

The reason to use CRSP and CCM rather than improvised ticker joins is straightforward. CRSP’s stock database provides the survivor-bias-free history, corporate actions, delisting information and permanent identifiers you need, while the CRSP/Compustat Merged database explicitly exists to map CRSP market data to Compustat fundamentals through time. CRSP’s own documentation also matters now because market researchers need to be aware that the French Data Library moved to CRSP’s new CIZ format in January 2025; French notes that monthly return construction differs between the legacy FIZ format and the newer CIZ format. You should freeze that decision in your reproducibility notes from day one. citeturn14view0turn15view0turn26view0

For SEC data, use WRDS-parsed tables if your entitlement includes them; otherwise fall back to the official SEC pipeline. The SEC’s filing portal gives free public access to millions of documents in EDGAR, includes full-text search, and offers RESTful APIs for submissions history and XBRL data. That fallback matters because it prevents the whole project from depending on one subscription-specific parsing layer. citeturn46view0

The preprocessing should happen in six deterministic stages. First, extract 10-K and 10-Q filing metadata, keeping accession number, CIK, accepted date-time, filing date and form type, then isolate Item 1A text and normalise Unicode, boilerplate and duplicate amendments. Second, map filings to CRSP/Compustat entities through CIK–GVKEY–PERMNO linkage, preserving one canonical security per firm-month. Third, segment Item 1A into paragraphs or sentences and compute topic embeddings. Fourth, construct the most recent active exposure matrix for every stock-month and every event-day. Fifth, join returns, fundamentals, benchmark factors and macro vintages. Sixth, materialise sparse feature matrices to partitioned Parquet rather than repeatedly reconstructing them in notebooks. This is the right level of data engineering for the scale WRDS and CRSP are built to support. citeturn17view0turn14view0turn15view0turn29view1

The mandatory preprocessing rules are worth stating explicitly. Use only the latest filing available as of the forecast date. Treat 10-Q Item 1A as an update layer, not as a full replacement of the last 10-K unless the filing structure in your parser makes that necessary. Remove firms with missing or clearly malformed Item 1A sections from the main sample, but keep a missingness flag for robustness. Apply standard CRSP equity filters and carry delisting returns into final return calculations. Store topic probabilities, raw counts and continuous embedding-based similarities separately so that you can test representation sensitivity later. citeturn7view1turn7view3turn14view0

The architecture below is the right starting blueprint because it respects WRDS entitlement uncertainty, SEC point-in-time disclosure timing and real-time macro data vintages. citeturn17view0turn29view1turn23view0turn46view0

```mermaid
flowchart LR
    A[WRDS schema inventory] --> B[CRSP + CCM + Compustat extract]
    A --> C[SEC filing metadata and Item 1A parser]
    A --> D[Optional IBES / mutual fund controls]

    C --> E[Sentence segmentation and embedding store]
    E --> F[Hierarchical topic taxonomy]
    F --> G[Firm-topic exposure matrix]

    B --> H[Returns and firm characteristics]
    D --> I[Attention / crowding controls]

    J[FRED / ALFRED vintages] --> K[Topic shock engine]
    L[BLS / BEA / Fed release calendars] --> K

    G --> M[Monthly panel]
    H --> M
    I --> M
    K --> M

    M --> N[Econometric benchmarks]
    M --> O[Sparse ML + boosting]
    M --> P[Factor discovery]

    N --> Q[Paper tables and figures]
    O --> Q
    P --> Q
```

## Econometric and machine-learning pipeline

The text-representation problem has several plausible solutions, but only one should lead the paper. A pure dictionary approach is interpretable but too brittle. Full LLM extraction is fashionable but introduces more moving parts and weaker reproducibility. The best core choice is **sentence embeddings plus a supervised or weakly supervised topic taxonomy**, because it is expressive enough to capture varied phrasing while still producing stable, auditable topic scores. SentenceTransformers explicitly supports computing embeddings, clustering, topic-modelling workflows and accelerated encoding. citeturn38view0turn38view1turn38view2

The method horse race should look like this.

| Layer | Alternative | Strength | Weakness | Recommendation |
|---|---|---|---|---|
| Text representation | Dictionary counts | Simple and transparent | Misses context and paraphrase | Use only as robustness |
| Text representation | TF-IDF / linear topic model | Fast and easy to interpret | Weaker semantic robustness | Useful benchmark |
| Text representation | Sentence embeddings + taxonomy | Good semantic coverage; reproducible | Requires taxonomy curation | **Core choice** |
| Text representation | LLM extraction | Rich structure | Higher cost; harder reproducibility | Extension only |
| Cross-sectional model | OLS / Fama-MacBeth | Transparent | Misses non-linearity | **Core benchmark** |
| Dynamic response | Local projections | Interpretable horizon-by-horizon IRFs | Less efficient than a fully specified parametric DGP | **Core causal benchmark** |
| Regularised model | Elastic Net / group lasso | Sparse, stable, topic selection | Mostly linear | **Core selection tool** |
| Non-linear model | LightGBM | Strong tabular performance, GPU support | Less structural interpretation | **Core predictive challenger** |
| Factor discovery | IPCA / sparse factor extraction | Connects characteristics to latent factors | More demanding exposition | **Core latent-factor test** |
| Deep model | GNN on firm-topic graph | Flexible on heterogeneous structure | Complexity may exceed benefit | Extension, not core |

The baseline asset-pricing specification should be monthly Fama-MacBeth-style cross-sectional regressions of future excess return on topic exposures, exposure changes and standard controls. The controls should include market equity, book-to-market, profitability, investment, leverage, recent momentum, idiosyncratic volatility, turnover/liquidity and, if entitled, analyst coverage or forecast dispersion. Benchmark factor adjustment should use the French Data Library’s standard factors and portfolios. Because the French Data Library now relies on CRSP CIZ for current U.S. research returns, you should harmonise all benchmark pulls to the same format and document the break carefully. citeturn26view0

The factor-discovery layer should be serious but not baroque. I would estimate **topic-managed portfolios** first, then run a sparse latent-factor decomposition or IPCA-style model on those returns. The point is not to “discover as many factors as possible”; it is to see whether a small number of disclosure-implied topic factors explains a meaningful share of cross-sectional expected returns after standard controls. That is a much cleaner contribution than dropping a generic autoencoder into the repo.

For prediction, the recommended sequence is **Elastic Net first, LightGBM second**. Elastic Net gives you shrinkage, stability and interpretable topic selection. LightGBM gives you interactions, thresholds and nonlinearities, and its official documentation highlights parallel learning schemes and GPU support, which fits your hardware. Use Optuna for hyperparameter search, because it supports pruning unpromising trials and parallel study execution. citeturn36view2turn36view1turn36view3turn36view4

Validation must be leakage-aware and strictly temporal. Use rolling or expanding windows with an embargo between train and test windows. Scikit-learn’s `TimeSeriesSplit` includes a `gap` parameter specifically for excluding a buffer between train and test sets, and you should use that idea even if you implement a custom financial splitter. A good default is: train 2006–2017, validate 2018–2020, roll forward through 2025 with annual re-fitting. Evaluate 1M and 3M ahead returns for the monthly signal, plus 1D/5D/20D post-event abnormal returns for release windows. citeturn36view0

The causal layer should use local projections on event dates for large topic shocks. For example, define a large inflation shock day from the official CPI release; then estimate the return response of firms with high versus low inflation exposure, while controlling for beta, size, momentum and industry. Repeat that design for labour, rates, energy and financing conditions. The release calendars and programme interfaces from BLS, BEA and FRED/ALFRED are official; the inference logic comes from the modern local-projections literature. citeturn24view0turn25view0turn22view0turn23view0turn34academia2

Your robustness agenda should be at least as strong as the main result. The minimum credible list is: alternative topic taxonomies; dictionary versus embedding representations; 10-K only versus 10-K plus 10-Q updates; size/liquidity subsamples; industry-neutral estimation; exclusion of crisis windows; future-filing placebo exposures; shuffled-topic placebo tests; alternative benchmark factors; transaction-cost overlays; and sensitivity to the 2025 CRSP format transition. The purpose is not only to defend the paper, but also to create a recruiter-friendly result that survives contact with implementation reality. citeturn26view0turn14view0

## Outputs, visualisation and repository design

The project should produce a paper-style output, not just a backtest notebook. The expected core tables and figures are below.

| Output | Exact content |
|---|---|
| Sample table | Universe construction, filing availability, final panel counts by year |
| Topic-validation table | Topic labels, top phrases, inter-annotator or manual spot-check accuracy, stability by year |
| Main regression table | Monthly cross-sectional pricing of topic exposures with standard controls |
| Event-study table | Local-projection coefficients by horizon for major scheduled topic shocks |
| Factor table | Topic-managed portfolio means, alphas and latent-factor diagnostics |
| Predictive table | OOS \(R^2\), rank IC, decile spread, turnover, gross and net Sharpe |
| Robustness table | Alternative taxonomies, subsamples, placebo tests, crisis exclusions |
| Figure pack | Nine to twelve publication-grade figures plus two documentation diagrams |

The figure plan should be fixed early and entirely script-driven. At a minimum I would generate: a filing/sample waterfall; a heatmap of topic intensity by industry and year; a UMAP or PCA plot of Item 1A sentence embeddings; a stacked-area plot of aggregate topic salience over time; event-study ribbon charts from local projections; cumulative long-short returns for exposure-sorted portfolios; rolling information coefficients; a SHAP summary for LightGBM; a firm-topic bipartite network or topic co-occurrence network; and a final paper diagram showing the data-to-signal pipeline. For static publication output, Plotly supports export to PNG, SVG and PDF via Kaleido, while interactive figures can be saved to fully self-contained HTML via `write_html`. citeturn43view0turn44view0

A good documentation stack is **MkDocs + Material for MkDocs**. MkDocs is explicitly a Markdown-based static documentation generator, and Material adds searchable documentation, diagram support, strong mobile rendering and polished presentation. That matters because this project will benefit enormously from a clean public methods site with figures, replication notes and an interactive appendix. citeturn40view4turn45view1turn45view0

The repository should be structured like a research product:

```text
sec-risk-pricing/
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
├── environment.yml
├── Dockerfile
├── Makefile
├── .pre-commit-config.yaml
├── .github/workflows/
│   ├── ci.yml
│   ├── docs.yml
│   ├── notebooks.yml
│   └── release.yml
├── configs/
│   ├── schema_map.yml
│   ├── data.yml
│   ├── taxonomy.yml
│   ├── features.yml
│   ├── models.yml
│   └── backtest.yml
├── sql/
│   ├── wrds_extract/
│   └── wrds_checks/
├── src/sec_risk_pricing/
│   ├── access/
│   ├── filings/
│   ├── text/
│   ├── topics/
│   ├── shocks/
│   ├── features/
│   ├── econometrics/
│   ├── models/
│   ├── evaluation/
│   ├── visualise/
│   └── dashboard/
├── notebooks/
│   ├── exploratory/
│   ├── paper/
│   └── interview_demo/
├── tests/
│   ├── test_point_in_time.py
│   ├── test_crsp_links.py
│   ├── test_topic_pipeline.py
│   ├── test_no_lookahead.py
│   └── test_backtest_metrics.py
├── docs/
│   ├── index.md
│   ├── methodology.md
│   ├── data.md
│   ├── results.md
│   ├── robustness.md
│   └── figures/
└── artifacts/
    ├── derived/
    ├── figures_static/
    ├── figures_html/
    └── runs/
```

For engineering hygiene, use pre-commit for repository-wide hooks, GitHub Actions for matrix CI, nbconvert to execute notebooks in CI, and a multi-stage Docker build for lean reproducible images. All four are directly supported by their respective official documentation. citeturn42view0turn39view0turn40view2turn40view0

The project should also ship three hiring-oriented presentation artefacts. The first is a **one-page summary** with the economic intuition, data schematic, headline chart and one table of results. The second is a **10–12 slide deck** with a precise story arc: motivation, data, signal construction, identification, prediction, robustness, implementation realism and “what I learned”. The third is an **interactive notebook** that lets a reviewer pick a firm, inspect its most recent risk-topic profile, view relevant release shocks and trace its predicted return path. Plotly’s HTML export makes that last artefact easy to circulate without standing up a full application server. citeturn44view0

The following Mermaid timeline diagram is suitable for the docs site and slide deck.

```mermaid
gantt
    title SEC risk-pricing project timeline
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d

    section Planning
    Schema discovery and project scaffold :a1, 2026-05-27, 7d

    section Data
    Filing extraction and Item 1A parser  :a2, after a1, 10d
    CRSP/CCM/Compustat panel build        :a3, after a2, 7d
    Topic taxonomy and embedding store    :a4, after a3, 7d

    section Models
    Econometric benchmarks                :b1, after a4, 7d
    Sparse ML and boosting                :b2, after b1, 10d
    Factor discovery                      :b3, after b2, 7d

    section Validation
    Event studies and robustness          :c1, after b3, 10d
    Costs and implementation checks       :c2, after c1, 7d

    section Delivery
    Docs, figures, notebook, release      :d1, after c2, 10d
```

## Execution plan and milestones

Your hardware is more than adequate if you keep the workflow disciplined. The heavy jobs are filing extraction, embedding generation and repeated robustness runs, not the final regressions. WRDS officially provides browser access, Jupyter, RStudio, the WRDS Cloud and local access; PyWRDS lets you interrogate schemas before you pull data; SentenceTransformers and LightGBM can use accelerated hardware efficiently; and Plotly/MkDocs/GitHub Actions can make the delivery layer reproducible without expensive extra infrastructure. citeturn29view1turn17view0turn38view0turn36view1turn40view4turn39view0

A realistic compute plan is:

| Stage | Main resource | Expected runtime on your stack |
|---|---|---:|
| WRDS schema inventory and dry-run pulls | CPU / network | 1–3 hours |
| Filing extraction and section parsing | CPU / RAM | 4–12 hours |
| Embedding generation and topic scoring | GPU | 2–8 hours |
| Panel merges and feature materialisation | CPU / RAM / NVMe | 3–10 hours |
| Econometric benchmark suite | CPU | 1–4 hours per major specification |
| Elastic Net / LightGBM tuning | CPU + optional GPU | 2–6 hours per horizon |
| Factor discovery and managed portfolios | CPU | 1–3 hours |
| Robustness, bootstraps and placebo runs | CPU parallel | 6–18 hours |
| Figure and docs build | CPU | under 1 hour once caches exist |

In practice, the best cadence is to treat the repo as a set of frozen layers. Release **v0.1.0** after schema discovery and raw extraction scripts; **v0.2.0** after the filing parser and topic taxonomy; **v0.3.0** after the baseline cross-sectional results; **v0.4.0** after the event-study and predictive model comparison; and **v1.0.0** after docs, figures and the public demo notebook. Use small, typed commits grouped by layer rather than giant notebook dumps.

Reproducibility has to be explicit because this is a restricted-data project. The public repository should contain: code; environment files; schema manifests; tiny synthetic fixtures; YAML configs; paper and docs source; executed demo notebooks built on synthetic or user-supplied toy data; and deterministic figure scripts. It should not assume that downstream users can redistribute or receive raw WRDS/vendor data. The right pattern is “public code, private data, repeatable build instructions”. Use CI to run unit tests, linting, notebook smoke tests and docs builds on every pull request. GitHub Actions matrix jobs, pre-commit hooks and nbconvert-based notebook execution provide the necessary backbone. citeturn39view0turn42view0turn40view2

The weak point in many projects of this kind is presentation, not modelling. I would therefore define the public-facing release criteria in advance. The repo should not be tagged `v1.0.0` until the README contains: the project question in one sentence; the data-access note; a “how to reproduce with WRDS access” section; a “how to run the public demo without WRDS access” section; three headline figures; and a short paragraph on main findings and limitations. The docs site should mirror that structure and add a methods page, a replication page, and a figure gallery.

## Open questions and limitations

The main unresolved issue is **exact filing-source entitlement inside your WRDS account**. PyWRDS makes that easy to solve programmatically, but until you inventory the available SEC/I/B/E/S libraries you should treat table names as provisional aliases rather than hard-coded truth. citeturn17view0

The second open question is the **shock-definition ladder**. The base project is fully viable with official realised releases and real-time vintages from FRED/ALFRED, BLS and BEA. A stricter “surprise” design relative to market expectations is better if later entitlement allows it, but it should be treated as an enhancement, not a blocker. citeturn22view0turn23view0turn24view0turn25view0

The third limitation is sample composition. Smaller reporting companies are not required to provide Item 1A in the same way as larger filers, and 10-Q Item 1A only reports material changes. That means the signal is naturally cleaner in larger, better-covered firms and in post-filing windows. Rather than fighting that, make it a documented design choice and keep a large-cap main specification with a broader-sample appendix. citeturn7view1turn7view3

On balance, this is the best single project under your constraints: it is distinct from the uploaded production-network idea, grounded in primary official disclosure data, feasible on your machine, rich enough for PhD-level asset-pricing work, and naturally extensible into a public GitHub artefact that will still look serious to a hiring manager six months after release. fileciteturn0file4 citeturn7view1turn23view0turn14view0turn29view1