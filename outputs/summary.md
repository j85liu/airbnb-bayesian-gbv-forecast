# Airbnb FY2027: what a public review panel can and can't tell you

*Independent research, not investment advice. Data: Inside Airbnb (CC BY 4.0) and Airbnb shareholder letters. The consensus figure is a placeholder. Full analysis: [notebooks/01_story.ipynb](../notebooks/01_story.ipynb).*

**Bottom line.** FY2027 revenue has a median of **$16.2bn** (+13% Y/Y), with an 80% interval of **$15.4–17.1bn**. Against a $16.0bn placeholder consensus, **P(beat) ≈ 64%**. GBV has a median of $123bn (+14%) and nights 659mm (+11%).
- **Biggest swing factors:** the dollar and how long the 2026 nights acceleration lasts.
- **The review panel:** handled correctly, it tracks Airbnb's growth. But as of today it adds almost nothing to the FY2027 view, because reported Q3'26 data is newer than the panel.

## 1. The raw signal is badly biased, and the bias can be measured

![](figures/fig1_panel_vs_reported_corrected.png)

Raw review counts in 11 cities (ex-NYC) grow 24–44% a year, while Airbnb's nights grow 7–16%. The main cause is **survivorship**: a snapshot keeps only listings active today, so the reviews of delisted listings vanish.

Comparing the same past months across quarterly archived snapshots (Lisbon, London, LA) measures the loss directly. About **22% of recent reviews disappear within a year**, falling to about 11% a year for old reviews. That inflates each quarter's Y/Y growth by **13–21pp**, most for the latest quarters. The correction brings 2024–25 panel growth to 5–11%, against reported 7–12%.

Tokyo is dropped from the base panel. Archived snapshots show its coverage expanding (reviews for past months appear later), and its "growth" of +100% is an artefact. NYC is excluded because Local Law 18 (2023) caused a regulatory break.

## 2. The corrected panel tracks growth, but it is noisy and geographically skewed

- **Calibration on quarterly Y/Y growth:** the corrected panel runs about 2pp below reported nights growth, with 1.3pp residual sd.
- **Out of sample:** it beats naive benchmarks for ex-FX revenue (RMSE 2.7pp vs 3.3pp) but not for nights. With only 10–14 quarters, none of this is precise.
- **The levels regression** (R² 0.99) is a spurious-regression artefact and isn't used.
- **The 2026 divergence is the informative part.** The panel's mature tourist cities *slowed* to ~6% while Airbnb *accelerated* to 10–16%. That matches the reported regional commentary (LatAm and APAC >20%): growth is coming from expansion markets that a big-city panel doesn't see.

## 3. FY2027 distribution

![](figures/fig4_distribution.png)

The drivers are underlying stays growth, ADR ex-FX, take rate and FX. Each comes from a local-level model (conjugate normal updates) fitted to reported data and the panel. FY2027 = FY2026 (Q4 at guidance) × exp(nights + ADR + FX + take).
- Nights growth mean-reverts toward 9%, because Q3'26's +16% includes about 3pp of Reserve-Now-Pay-Later timing.
- The nights–ADR correlation is an *assumption* (−0.15, swung 0 to −0.3), not an estimate.

## 4. What drives the answer

![](figures/fig5_tornado.png)

- **FX** contributes about half the variance of FY2027 revenue. A ±2pp view on the dollar moves P(beat) from 45% to 80%.
- **Nights growth persistence** comes next: its long-run level, and how quickly the 2026 acceleration fades.
- **Every panel choice** (survival curve, Tokyo in or out, the panel on or off) moves P(beat) by under one point.

## So what

**FY2027 debate.** The debate is about expansion-market growth carrying nights near 10% as RNPL laps, and about the dollar.

**Where the panel adds value.**
- **Ahead of earnings.** A December snapshot read with this calibration could nowcast Q4'26 stays about two months before the February print. The calibration's out-of-sample errors are the honest measure of how much to trust it.
- **Geography.** It shows *where* growth isn't coming from.

**Limitations.**
- 10–14 quarters of data.
- The survival curve comes from 3 cities and 9 months of archives.
- The panel is mostly European capitals.
- Stays are never reported, so both stays proxies rest on assumptions.
- FX is modelled without a view.
- The consensus is a placeholder.

**What richer data would add.**
- Many more cities, weighted by regional GBV.
- A full snapshot archive, giving per-city survival curves and real-time backtests.
- Calendar and pricing data, as a forward booking and ADR signal.
