# R4 ML Inspection — ML Responsibility at HEAD

> **Status:** READ-ONLY RECONNAISSANCE — no source modified.
> **Date:** 2026-09-05
> **Baseline:** HEAD `27c7919` (map baseline `21b946f` on `main` 2026-08-15).
> **Method:** Literal re-derive, not trust. Every claim below was re-checked by
> `Read` of the cited file at this HEAD plus `Grep` for callers. Map line
> numbers are treated as leads only — R1 extracted the pipeline into five
> coordinators (`SignalDecisionCoordinator`, `BarOrchestrator`, …), R9 removed
> dead config leaves (`fefb86b`), `b8587d5` deleted `OHLCVCache`, and `27c7919`
> deleted the `LiveDataFeed` subscriber registry, so current locations are
> cited directly.
> **Classification:** `CONFIRMED` (still true) / `CHANGED-SINCE` (true at map
> baseline, different now) / `WRONG` (map claim incorrect).
> **Test/lint state at HEAD:** carry-forward; `lint-imports` re-run in this
> audit: 4 kept / 0 broken.

---

## 1. Re-verification of §6 (Current ML Architecture)

### 1.1 §6.1 Production inference path — CONFIRMED (location shift only)

The map's pipeline is byte-for-byte the current path, with the caller moved
`BotEngine._process_bars` → `SignalDecisionCoordinator.process_bars`:

* `core/factory.py:123-148` — wiring order unchanged:
  `FeatureEngineer` (`:124`) → `PredictionCache` (`:128`) →
  `RegimeClassifier` (`:132`) → `SignalFilterModel` (`:136`) →
  `MLPredictor` (`:140-146`).
* `core/factory.py:150-166` — load block unchanged: only
  `signal_filter.joblib` loaded (`:155-159`); regime artifact explicitly
  not loaded (`:151-154` comment).
* `ml/serving/predictor.py:64-70` — `engineer.compute` in
  `asyncio.to_thread`, `feature_hash = sha256(str(last_row.tolist()))`.
* `ml/serving/predictor.py:73 get` → `:94-95 _run_inference` →
  `:154 regime.detect` + `:165 signal_filter.filter` (features injected
  via `dataclasses.replace` into signal metadata `:158-163`) → clamp
  `:168` → `put :134`.
* `core/signal_decision.py:169-187` — NEUTRAL dummy `TradingSignal`
  (`signal_type=NEUTRAL`, `amount=Decimal("1")`, dummy `ml_prediction`
  dict) built per bar, then `predict(bars, dummy_signal)` at `:188`,
  `SignalContextBuilder` at `:190-198`
  (`correlation_id = strategy-{sym}-{tf}-{hash[:12]}`,
  `strategy/context.py:97-102`), 8 strategies via `asyncio.gather`
  at `:204-205`, `filter :218` → `combine :219` → sequential
  per-signal loop `:233-236`. The map's `bot_engine.py:1205-1224` /
  `bot_engine.py:1139-1280` citations are stale after the R1 extraction;
  behavior is identical.

### 1.2 §6.2 What the current model is — CONFIRMED + CHANGED-SINCE (provenance)

* `models/signal_filter.joblib` still the served artifact
  (`factory.py:155-159`); `models/` now also holds
  `signal_filter.joblib.bak`, `regime_classifier.joblib` +
  `.joblib.bak`, `scalping/`, `triple_barrier/` — none loaded.
* `model_version` is **still the save timestamp**
  (`ml/training/trainer.py:212-215`
  `"model_version": datetime.now(UTC).isoformat()`).
* **New since the map:** sidecar manifests exist —
  `models/signal_filter.manifest.json` + `models/regime_classifier.manifest.json`,
  built by `ml/training/manifest.py:176-265` (`build_artifact_manifest`:
  artifact sha256, git hashes, env versions, config hashes,
  hyperparameters, training-data hashes, evaluation) and written by
  `scripts/train_models.py:141-172`. **But** the committed sidecars are
  backfilled without retraining: `training_data`/`evaluation` are null
  (`"backfill_note": "Backfilled without retraining … honest unknown"`;
  only hash/git/env/hyperparams factual). So the provenance gap is
  **narrowed, not closed** — artifact identity is now pinned, data
  lineage for the served model is still unknown.
* Stale docstring from map §16 #2 still present:
  `ml/models/signal_filter.py:3` claims `GradientBoostingClassifier`
  while the artifact and the `_predict_proba_safe` comment (`:21-29`)
  are `RandomForestClassifier`.

### 1.3 §6.3 `direction` is NOT a model output — CONFIRMED

* `ml/serving/predictor.py:115-123` — `direction = 1 if LONG else -1`,
  with a comment block (`:115-122`) explaining the NEUTRAL-dummy
  pinning explicitly. Dummy path `signal_decision.py:169-187` pins
  `direction = -1` every bar; fallback `predictor.py:85-91`
  (`direction=0`) reachable only on inference timeout.
* `strategy/base.py:131-150` `_is_ml_contradicting` still hardcoded
  `return False` with the same documented rationale. 8 impl guards
  still call it (`rsi.py:124`, `ema_cross.py:120`, `macd.py:135`,
  `bollinger.py:134`, `atr_breakout.py:133`, `donchian.py:127`,
  `vwap_pullback.py:148`, `obv.py:116`).

### 1.4 §6.4 Who consumes ML values — CONFIRMED (one correction)

Full path re-traced at HEAD:

| Value | Consumer | Effect | Consequential? |
|---|---|---|---|
| `confidence` raw | `portfolio/tracker.py:172-174` → `Position.entry_confidence` (`portfolio/snapshot.py:29`) → replacement delta `signal_decision.py:523-526` (`new_conf < entry_confidence + min_delta`) | raises replacement bar | **YES** |
| `confidence` raw | `MLConfidenceFilter` gate `strategy/signals/filter.py:73-83` | no-op at `0.0` | no today |
| `confidence` direction-aware | `strategy/base.py:152-166` (`SHORT → 1−P`) → 8 impls blend `tech*(1−w)+ml*w`, `w=0.3` (e.g. `rsi.py:115-150`) → signal existence (`confidence==0 → return []`, `rsi.py:149-150`) | combiner priority + existence | **YES** |
| `regime` | `context.regime` (`strategy/context.py:107`) → strategy vetoes + UNKNOWN 0.5 penalty | blocks/reduces signals | **YES** |
| `direction` | filter HOLD gate + contradiction veto | inert (pinned −1 / hardcoded False) | no |
| `model_version` | log/metadata only (`predictor.py:129` reports `RULE_MODEL_VERSION`) | — | no |
| `feature_hash` | cache key + `correlation_id` | — | no |

**Correction to the map:** the combiner does **not** sort by raw ML
confidence. `strategy/signals/combiner.py:83-91` prefers
`blended_confidence` and falls back to raw `ml_prediction.confidence`
only for unblended signals. Since blended is per-strategy, dedup is a
real priority ordering, not the "pure iteration-order tiebreak" the
old fallback would have been. (The map's §2 stage-11 wording
"sort by blended_confidence" is right; §6.4's "raw confidence →
combiner priority" row understates it.)

### 1.5 §6.5 Inert ML pathways — CONFIRMED

* `regime_classifier.joblib (+.bak)` — still not loaded (`factory.py:151-154`).
* `ml/features/multi_timeframe.py:85`, `cross_asset.py:60`,
  `store.py:13`, `loader.py:17` — `Grep` at HEAD: zero production
  importers. Hits are tests (`test_multi_timeframe.py`,
  `test_cross_asset.py`, `test_feature_store.py`, `test_loader.py`,
  `test_ml_pipeline.py`) and `ml/features/README.md` docs only.
  `cross_asset`/`multi_timeframe` additionally referenced by
  `scripts/diagnostics/*` (OFFLINE).
* `ml/training/*` — never imported in LIVE/PAPER paths (offline only;
  `scripts/train_models.py` the sole entry).
* `min_ml_confidence = 0.0` (`config/default.json:11`,
  `defaults.py:42`) — filter LIVE-called (`signal_decision.py:218`)
  but both gates unsatisfiable (see R10 §6 re-verification).
* `VolatilityAdjustedSizer` (`risk/sizing.py:246-310`, `use_regime_scaling`
  leaf `:290-302`) — still unreachable at default `kelly`
  (`factory.py:298-311`, `models.py:142`).

### 1.6 §6.6 Provenance / trainer-serving gap — CHANGED-SINCE (partially fixed)

As §1.2: timestamp-versioning unchanged, but sidecar manifests now pin
artifact identity. The trainer/serving **divergence** itself is unchanged
(trainer still fits + saves a regime RF, `trainer.py:105-118`; serving
still uses the direct rule, `regime.py:1-22`).

---

## 2. Re-verification of §19 (Architectural Questions) — all 7 CONFIRMED open

| # | Question | Current truth @ `27c7919` | Class |
|---|---|---|---|
| 1 | Should ML confidence drive replacement + combiner priority, given per-bar P(up) training? | Unchanged wiring: replacement reads raw confidence (`signal_decision.py:505-526`, `tracker.py:172-174`); combiner sorts blended (`combiner.py:58-63`). Model still per-bar quality scorer (`dataset.py:406-472`). | **CONFIRMED open** |
| 2 | First-come-first-served exposure budget? | Unchanged: `risk/manager.py` exposure/max-open gates + sequential loop `signal_decision.py:232-236`. | **CONFIRMED open** |
| 3 | Market-time clock end-to-end? | Unchanged: `opened_at`/`close_time`/snapshot still wall-clock (`tracker.py:170`, `types.py:71` `WallClockTime` docs). | **CONFIRMED open** |
| 4 | Keep `direction` while fake? | Unchanged: still pinned −1, still in `MLPrediction` contract (`types.py:293`). | **CONFIRMED open** |
| 5 | Per-symbol Kelly isolation sufficient? | Unchanged: per-symbol snapshot `signal_decision.py:341` before `size_position :342`. | **CONFIRMED open** |
| 6 | Persistent feature snapshot vs recomputation? | Unchanged: no snapshot persisted; recomputation via `entry_bar_index` the path (contract §9 V1 decision stands). | **CONFIRMED open** |
| 7 | Trim inert `min_ml_confidence` / `ml_contradiction_threshold`? | Unchanged: both still present + inert (`models.py:134-135`, `default.json:11-12`). R9 (`fefb86b`) removed 14 other dead leaves but kept these two deliberately (live-gate semantics, see `docs/n1v2_r9_config_ownership_map.md:78-79`). | **CONFIRMED open** |

No §19 question was resolved by the coordinator extraction, R9 cleanup,
or the `b8587d5`/`27c7919` deletions (those removed §17 items —
`OHLCVCache`, feed registry — not §19 questions).

---

## 3. Full inventory of ML-touching code

### 3.1 Training (`ml/training/` + entry script) — OFFLINE

| File | Role | Key lines |
|---|---|---|
| `ml/training/dataset.py` | `DatasetBuilder.build` — parquet load, featurise, label, per-symbol 80/20 split | `:106-125` build; `:158` `engineer.compute`; `:161` warmup drop 50; `:168-174` sentinel-zero drop; `:187-192` labels; `:203-205` trim to `usable_len`; `:216-223` per-symbol split |
| `ml/training/dataset.py` | `_label_regime` — ADX col 15 / vol col 20 / 20-bar pct | `:363-404` (thresholds from `config.ml`, `:388-389`, else 25.0/0.03) |
| `ml/training/dataset.py` | `_label_signal` — fwd-return + consistency + volume AND | `:406-472` (`label_forward_bars` default 5, `label_return_threshold` 0.008, `:430-431`) |
| `ml/training/trainer.py` | `ModelTrainer` — fits + saves both RFs | regime RF(100, d10) `:143-164`; signal RF(100, d8, balanced) `:166-191`; `_save_artifact` `:193-224` (timestamp version `:214`) |
| `ml/training/evaluator.py` | `ModelEvaluator` — accuracy + ROC-AUC | `:67-127` regime (OvR), `:129-185` signal |
| `ml/training/manifest.py` | `build_artifact_manifest` / `write_manifest` — sidecar JSON | `:176-265` / `:268-274` (hyperparams `:29-43`, config hashes `:87-117`, data section `:120-173`) |
| `scripts/train_models.py` | CLI orchestration: build → train → evaluate → manifests | `:84-101` build; `:104-113` train; `:115-139` evaluate; `:141-172` manifests (best-effort) |

### 3.2 Serving / inference (runtime path)

| File | Role | Key lines |
|---|---|---|
| `core/factory.py` | ML wiring + artifact load | `:123-148` components; `:150-166` load (signal filter only) |
| `ml/features/engineer.py` | 21-feature compute (single shared impl) | names `:28-42`; `compute :44-242` (float64→float32 `:239`, single-slot cache `:62-65`, zero-fill rules `:80-82,103-104,111-112,122-123,163`) |
| `ml/serving/cache.py` | `PredictionCache` — feature_hash key, TTL 3600, LRU 1000 | `:25-73` |
| `ml/serving/predictor.py` | `MLPredictor.predict` / `_run_inference` | `:53-147` / `:149-170` (semaphore 4 `:51`, hash `:68-70`, fallback `:85-91`, direction `:123`, clamp `:168`) |
| `ml/models/regime.py` | `RegimeClassifier` — direct ADX/vol rule, no artifact | `:36-41` cols + `RULE_MODEL_VERSION`; `:60-96` detect |
| `ml/models/signal_filter.py` | `SignalFilterModel` — RF wrapper, cold-start 0.0 | `:56-73` load; `:75-112` filter (`_predict_proba_safe :21-36`) |
| `ml/interfaces.py` | Protocols (regime/filter/loader/engineer) | `:12-49` |
| `core/signal_decision.py` | Per-bar ML orchestration + consumption | dummy `:169-187`; predict `:188`; context `:190-198`; fan-out `:204-211`; filter+combine `:218-219`; sequential loop `:232-236`; replacement `:512-562` |
| `strategy/context.py` | `SignalContextBuilder` (ml_prediction required `:91-95`) | `:55-110` |
| `strategy/base.py` | `_is_ml_contradicting` (inert `:150`) + `_direction_aware_ml_confidence` (`:152-166`) | `:131-166` |
| `strategy/impls/*.py` (8) | ML read (`context.ml_prediction`), blend, contradiction guard, `ml_prediction`+`blended_confidence` in metadata | e.g. `rsi.py:115-150,171-184` (pattern identical ×8) |
| `strategy/signals/filter.py` | `MLConfidenceFilter` — HOLD + threshold gates | `:17-88` |
| `strategy/signals/combiner.py` | Dedup/sort/cap (prefers blended) | `:28-76`, `_extract_confidence :82-106` |
| `portfolio/tracker.py` + `portfolio/snapshot.py` | Capture raw confidence at open | `tracker.py:172-174`, `snapshot.py:29` |
| `risk/sizing.py` | `use_regime_scaling` leaf (unreachable at default) | `:290-302` |

### 3.3 Feature computation for training vs inference

`FeatureEngineer.compute` call sites at HEAD (4):

1. `ml/serving/predictor.py:64` — serving, full buffer every bar.
2. `ml/models/regime.py:65` — serving, **same bars recomputed**
   (no sharing with site 1 except the engineer's single-slot
   `(symbol, ts, len)` cache, `engineer.py:62-65` — hits only when
   buffer length is unchanged between the two calls).
3. `ml/training/dataset.py:158` — training, per-symbol full history.
4. `ml/features/loader.py:87` — `MLDatasetLoader` (tests only).

Plus OFFLINE-only: `ml/features/multi_timeframe.py:85-95` (7 feats),
`ml/features/cross_asset.py:60-139` (4 feats, leave-one-out basket).

### 3.4 Train/serve-skew assessment

**The 21 production features share one implementation — low skew risk
there.** Serving (sites 1–2) and training (site 3) all call
`ml/features/engineer.py:44`, so names, order, dtypes, and zero-fill
rules cannot diverge without changing the single file both import.

**The surrounding contracts diverge in 5 places import-linter cannot see
(all within `ml/` or via config):**

1. **Warmup/filtering asymmetry** (intentional, but undocumented as a
   pair): training drops 50 warmup rows (`dataset.py:36,161`) +
   sentinel-zero rows (`:168-174`) + last 5 label rows (`:203-205`);
   serving scores every buffered bar with in-place zero-fill
   (`engineer.py:80-112`) behind the orchestrator warmup skip
   (`core/bar_orchestrator.py:20,176-181,400`). Same code, different
   row populations by construction.
2. **`MLDatasetLoader` regime definition contradicts `DatasetBuilder`'s:**
   `loader.py:99-148` labels via SMA20/50 + ATR/close > 5%
   (`_TRENDING_THRESHOLD = 0.02`, `:24-28`) — a wholly different rule
   from `_label_regime`'s ADX/vol (`dataset.py:363-404`). `loader.py`
   is tests-only today (`test_loader.py`), and `train_models.py` uses
   `DatasetBuilder`, but two canonical regime labelers coexist in
   `ml/` with no marker of which is authoritative.
3. **Serving regime edge case has no training counterpart:**
   `regime.py:76-82` zeroes `adx`/`pct` when `len(close) < 21`;
   training never exercises this (`_MIN_USABLE_ROWS = 100`,
   `dataset.py:39`). Harmless today, silent if thresholds change.
4. **Double-split in the training script:** `DatasetBuilder` already
   emits per-symbol 80/20 splits (`dataset.py:216-223`), but
   `train_models.py:118-129` re-splits the merged arrays with
   `train_test_split(shuffle=False)`. The evaluator (`:137-139`) sees
   the second split. Duplicative; also `ModelTrainer`'s docstring
   (`trainer.py:60-62`) still claims *it* splits 80/20 while the code
   consumes the builder's pre-split fields (`:107-124`).
5. **`volume_ratio` tautology persists:** `engineer.py:218-226`
   re-encodes `_label_signal`'s volume-confirmation condition
   (`dataset.py:456-464`) — the §16 #1 / contract-§2.1 caveat. No fix;
   still inflates any future signal-filter AUC measured on this label.

**Verdict:** no live train/serve skew on the 21 features (shared code);
the risk surface is the label/split/warmup contracts around them
(items 2 + 4 are the ones a future retrain could silently trip on).

---

## 4. The import-linter boundary

Re-run at this HEAD (`lint-imports`): **4 kept / 0 broken**
(`pyproject.toml:72-96`): `data ⊀ {strategy,risk,execution}`,
`strategy ⊀ {risk,execution}`, `risk ⊀ execution`,
`ml ⊀ {strategy,risk,execution}`.

What this means for "ML responsibility leakage" (map §16 #6):

* The leakage described — ML blending in `strategy/` (`base.py:152-166`
  + 8 impls), the `MLConfidenceFilter` living in `strategy/signals/`,
  ML orchestration (dummy construction, replacement confidence read)
  in `core/signal_decision.py:169-187,504-526` — is **outside the
  enforced boundary in the permissive direction**. `strategy` is
  *allowed* to import `ml` (and does), `core` may import everything
  (orchestrator). Linter only forbids the reverse (`ml → strategy`),
  which is clean — `Grep` shows no `ml/` import of `strategy`/`risk`/
  `execution` in production code.
* Conversely, the within-`ml/` duplication (§3.4 items 2–4) is
  **inside one package** and invisible to linter by construction.
* `risk/` reads `signal.metadata["ml_prediction"]["regime"]`
  (`sizing.py:291-293`) via untyped dict, no import — also outside
  linter's surface.

**So: if "leakage" means a layer violation, there is none to find —
the boundary holds. The real shape is (a) ML-adjacent logic housed in
`strategy/`/`core/` that *could* live in `ml/serving/` but violates no
contract, and (b) train/serve contract duplication *within* `ml/`
that no import rule would catch.**

---

## 5. Concrete assessment: do R4 / R11 / R5 have real work?

### R4 (ML responsibility separation) — REAL but narrow; no violation to fix

Candidates (moves, not violations):

* `strategy/base.py:152-166` direction-aware mapping + the identical
  blend expression in 8 impls (e.g. `rsi.py:143-147`) → centralize in
  `ml/serving/` (note `ml/prediction.py`, `ml/inference.py` exist as
  0-byte stubs — §5 R5 — a natural home if revived, else a new
  `ml/serving/blending.py`).
* `strategy/signals/filter.py:17-88` `MLConfidenceFilter` — a post-ML
  gate owned by `core/signal_decision.py:218`; belongs in
  `ml/serving/` semantically (or `risk/` if treated as a risk gate;
  owner call — see Open Questions).
* `core/signal_decision.py:169-187` dummy construction +
  `:504-510` confidence extraction — ML orchestration in `core`;
  could be `MLPredictor` helpers (e.g. `predict_for_bars(bars)`).
* Double `engineer.compute` per bar (`predictor.py:64` +
  `regime.py:65`) — pass the already-computed matrix into
  `RegimeClassifier.detect` (signature change on `RegimeDetectorProtocol`,
  `ml/interfaces.py:12-18`) or accept the cache-mediated cost.

None is a correctness bug; each is a small scoped move. Do not frame
R4 as "fix leaking imports" — there are none.

### R11 (trainer/serving alignment) — REAL; 4 specific items

1. **Regime RF trained but never served** (`trainer.py:105-118` writes
   it; `factory.py:151-154` never loads; `regime.py:1-22` documents
   the substitution with a 208+26-trade zero-diff measurement).
   Decide: stop training/saving it (and its manifest) or re-serve
   behind a flag to detect rule↔model drift.
2. **Two regime labelers** (§3.4 item 2): `dataset.py:363-404` (live)
   vs `loader.py:99-148` (tests-only, contradictory rule). Delete
   `MLDatasetLoader` or unify on `DatasetBuilder`.
3. **Double split + stale docstring** (§3.4 item 4):
   `train_models.py:118-129` vs `dataset.py:216-223`;
   `trainer.py:60-62` docstring claims a split the code doesn't do.
4. **Version reporting**: serving reports `RULE_MODEL_VERSION`
   (`predictor.py:129`) / artifact timestamp; manifests now carry the
   artifact sha (`manifest.py:240-248`) but nothing at runtime surfaces
   it. Plumbing `manifest sha → prediction.model_version` (or
   documenting why not) closes the loop the sidecar opened.

### R5 (ML data-contract cleanup) — REAL; surface cleanup, contracts healthy

Frozen contracts verified healthy at HEAD:

* `MLPrediction` (`infrastructure/types.py:289-367`): `direction ∈
  {-1,0,1}`, `confidence ∈ [0,1]`, regime ∈ `RegimeLabel`,
  strict `from_dict` (`:311-357`).
* `TradingSignal.__post_init__` requires `ml_prediction` in metadata
  (`infrastructure/signals.py:84-85`) — Invariant 5 enforced.
* `SignalContextBuilder` requires bars + ml_prediction
  (`strategy/context.py:73-95`); `TrainingDataset.__post_init__`
  pins 21 columns (`dataset.py:69-92`); `FeatureEngineerProtocol`
  (`ml/interfaces.py:43-49`) pins the compute contract.

Cleanup surface (safe-and-small batch material):

* **7 empty stub files in `ml/`:** `features.py`, `inference.py`,
  `model_loader.py`, `model_monitor.py`, `pipeline.py`,
  `prediction.py`, `trainer.py` (all 0 bytes; `ml/__init__.py` also
  0 bytes). No importers found. Delete or revive-one (R4 blending home).
* **Dead ML config leaves** (R9 kept risk-side, left ml-side open):
  `ml.confidence_threshold` / `ml.regime_confidence_threshold`
  (`models.py:177-178`, defaults `0.6`, 0 prod reads — prod uses
  `risk.min_ml_confidence`; see `docs/n1v2_r9_config_ownership_map.md:101-102,276-278,361-362`).
  Either wire or remove (unify Decimal-vs-float with
  `risk.min_ml_confidence` if kept).
* **Stale docstring:** `ml/models/signal_filter.py:3`
  (`GradientBoostingClassifier` vs RF artifact).
* **`feature_hash` fragility:** `sha256(str(list).encode())`
  (`predictor.py:68-70`) depends on float repr; stable under one
  numpy version, not a contract. `tobytes`-based hashing would pin it.
* **`.bak` artifacts** (`signal_filter.joblib.bak`,
  `regime_classifier.joblib.bak` + `.joblib`) — untracked-or-stale
  copies with no loader; decide keep-as-record vs delete.

---

## 6. Open Questions (owner decisions)

1. `MLConfidenceFilter` home: `ml/serving/` (ML gate) or `risk/`
   (risk gate)? Blocks scoping the R4 move.
2. Directional model ever planned? If permanently no, R10-FU-06/07
   (delete filter threshold stub + contradiction veto) fold into the
   R4/R5 cleanup batch; if yes, keep stubs and R4 must preserve the
   `predictor.py:123` derivation point.
3. R11 item 1: stop writing `regime_classifier.joblib` (+ manifest)
   or re-serve behind a flag for drift detection?
4. Canonical warmup constant: expose `WARMUP_BARS = 50` from
   `ml/features/engineer.py` so `dataset.py:36`,
   `core/bar_orchestrator.py:20`, `core/bot_engine.py:100` share one
   definition instead of three literals?
5. `volume_ratio` tautology (§3.4 item 5): keep flagged, or remove the
   feature and retrain (breaks the 21-count + manifest history)?
6. Backfilled manifests assert artifact identity but not data lineage
   (`training_data`/`evaluation` null): accept as record, or schedule
   one clean retrain so a manifest with full lineage exists?

---

## Evidence Index

| Area | Files (key spans at `27c7919`) |
|---|---|
| Factory wiring + load | `core/factory.py:123-166,226-234,298-311` |
| Serving | `ml/serving/predictor.py:53-170`, `ml/serving/cache.py:25-73` |
| Models | `ml/models/regime.py:36-96`, `ml/models/signal_filter.py:21-112` |
| Features | `ml/features/engineer.py:28-242`, `loader.py:17-149`, `store.py:13-68`, `multi_timeframe.py:85-95`, `cross_asset.py:60-139` |
| Training | `ml/training/dataset.py:36-42,106-275,363-472`, `trainer.py:54-224`, `evaluator.py:67-185`, `manifest.py:29-43,176-274`, `scripts/train_models.py:84-172` |
| Consumption | `core/signal_decision.py:169-236,341-342,504-562`, `strategy/context.py:55-110`, `strategy/base.py:131-166`, `strategy/impls/rsi.py:115-184` (×8 pattern), `strategy/signals/filter.py:17-88`, `strategy/signals/combiner.py:28-129` |
| Contracts | `infrastructure/types.py:289-367`, `infrastructure/signals.py:56-101`, `ml/interfaces.py:12-49` |
| Config | `infrastructure/config/models.py:134-135,177-185`, `defaults.py:42,61-67`, `config/default.json:11-12,91-95`, `pyproject.toml:72-96` |
| Persistence | `portfolio/tracker.py:161-182`, `portfolio/snapshot.py:29` |
| Artifacts | `models/signal_filter.joblib(+.bak+.manifest.json)`, `models/regime_classifier.joblib(+.bak+.manifest.json)` |
| Prior audits | `docs/n1v2_architecture_map.md:§6,§16,§17,§19`, `docs/n1v2_r10_dead_path_audit.md:§6-7`, `docs/n1v2_r9_config_ownership_map.md:78-79,101-102,276-278` |

---

```
R4 ML INSPECTION COMPLETE

Document:
docs/n1v2_r4_ml_inspection.md

Status:
DRAFT / UNCOMMITTED

Baseline:
27c7919 (map baseline 21b946f)

§6 re-verification:
§6.1 CONFIRMED (caller moved bot_engine -> SignalDecisionCoordinator)
§6.2 CONFIRMED + CHANGED-SINCE (sidecar manifests backfilled; data lineage still null)
§6.3 CONFIRMED (direction pinned -1, veto hardcoded False)
§6.4 CONFIRMED with correction (combiner sorts blended, not raw)
§6.5 CONFIRMED (all inert pathways still inert)
§6.6 CHANGED-SINCE (provenance narrowed; trainer/serving divergence unchanged)

§19 re-verification:
all 7 CONFIRMED open (none resolved by R1/R9/b8587d5/27c7919)

Train/serve skew:
21 features share one implementation (low risk); 5 contract
divergences around them (warmup populations, loader-vs-builder
regime rules, serving-only len<21 edge, double train_test_split,
volume_ratio tautology)

R4/R11/R5 scoping:
R4 REAL-narrow (moves, no violation) / R11 REAL (4 items:
regime-RF fate, two labelers, double split, version plumbing) /
R5 REAL (contracts healthy; 7 empty stubs + 2 dead ml.* leaves +
stale docstring + hash fragility + .bak artifacts)

Source modifications:
NONE

Commits:
NONE
```
