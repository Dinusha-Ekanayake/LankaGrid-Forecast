# Daily PUCSL data refresh

## Start here with Terra High

Use one ticket per turn, in the order below. The tickets are the work queue. The six numbered sections later in this document supply background when a ticket refers to them. Keep the same thread while the context remains useful. For a fresh thread, paste the next ticket ID and the previous handoff. The model can inspect the diff directly.

**Copy this prompt and replace the ticket ID for each pass.**

> Use Terra High. Implement ticket A1 from docs/DAILY_DATA_REFRESH_PLAN.md. Read “Contract shared across tickets”, that ticket, and its named files. Use the repo graph for symbol discovery. Preserve unrelated working-tree changes. Implement the ticket and run its checks. Report changed paths, the command and result, and the next ticket or concrete blocker in up to five lines. Use offline fixtures. Leave live publication to the rollout ticket.

### Contract shared across tickets

- **Inputs:** immutable baseline under `data/raw/pucsl/`, existing config and curated events, previously accepted overlay, and explicit Colombo end date. The frozen CSV SHA-256 at planning time is `a237f6cd4c645c38895925f6c763b85388b00babfd2d2d420d4fbb06d882ffc6`. Read the expected value from `models/selected_features.json` in tests. Never update that value to make a test pass.
- **Release identity:** hash a canonical UTF-8 serialization of schema version and both public CSV content hashes, with stable key order. Keep provenance separate: record a digest of sorted effective source paths and payload hashes plus the preprocessing config and curated input hashes. Exclude retrieval time, build time, absolute paths and the Git commit being created from identity. This avoids circular hashes and daily no-op releases. Track raw-only changes in the overlay manifest. Use the Git SHA that last changed the published release files when reconciling HF; an unrelated README commit must not republish the dataset.
- **Proposed CLI:** `python scripts/refresh_pucsl.py --end YYYY-MM-DD --stage-dir PATH` builds a candidate without remote writes. With omitted end, use Colombo yesterday. Expose manual older backfill via `--start YYYY-MM-DD`. Return zero for validated change or no change, nonzero for an incomplete or invalid candidate. Write `result.json` under the staging directory with separate `raw_changed` and `release_changed` flags, requested range, trusted-through date, changed dates/counts and content hashes. The workflow decides whether to commit or mirror. A mirror retry needs only an accepted Git revision and its release files.
- **Test commands:** examples use the activated project Python 3.12 environment. On Windows substitute `.venv/Scripts/python` for `python` if needed. Suggested new test filenames below are implementation targets. Reuse existing fixtures where practical. Run the focused command after each ticket; reserve the full suite for F1. Never print raw archives, notebook JSON, a whole CSV or a dependency-install log into the model context.

### Tickets and acceptance checks

**A1 · Reproduce the frozen build at another path.** Read section 1, `scripts/build_dataset.py`, `tests/test_build.py` and the signature of `validation.run_checks`. Thread raw/output directory arguments through `load_inputs`, validation and output writing. Keep existing command defaults. Build into a temporary directory using `python scripts/build_dataset.py --raw-dir data/raw/pucsl --out-dir <temp>`. Independently hash the written CSV, compare with the pinned hash above and check the processed folder is unchanged. Run `python -m pytest -q tests/test_build.py`. Keep the full-archive rebuild as an integration check; a small fixture cannot reproduce a 12-year hash.

**A2 · Define a deterministic release manifest.** Read section 1 and `build.write_csv`. Add the manifest creation/verification functions in `src/lankagrid/data/release.py` and tests in `tests/test_data_release.py`. Derive counts, dates and trusted-through from the written CSV. Distinguish a missing live directory on first use from a live CSV with a missing manifest. Test identical inputs under different clocks/paths, a one-byte CSV change, malformed manifest and a mismatched dictionary hash. Run `python -m pytest -q tests/test_data_release.py`.

**B1 · Fetch a complete correction window.** Read section 2, `PucslClient.fetch_range`, `month_chunks`, and `tests/test_pucsl.py`. Implement window calculation and checked retrieval in `src/lankagrid/data/refresh.py`. Example: end 2 January 2027 and trusted-through 3 December 2026 requests November, December and January through the 2nd. Fetch in an empty staging root. Verify the union of successful leaf ranges exactly covers each requested interval; do not infer success from a nonempty list. A 200 response with no records is a successful request with zero observations, subject to B2 coverage rules. Test split success, one failed leaf, midnight in Colombo, leap day and a multi-month outage. Run `python -m pytest -q tests/test_pucsl.py tests/test_refresh.py`.

**B2 · Materialize one effective archive.** Read section 2 and `raw_loader.verify_manifest/load_daily_generation/load_plants`. Merge files in a temp root shaped as `raw/pucsl/` so manifest paths resolve. Use the previous accepted overlay before superseding refreshed months. Preserve exact response bytes, including on Windows: check that `.gitattributes` applies `-text` to live raw payloads ahead of publication (its existing JSON rule also matches nested JSON; put the specific override last). Keep baseline files read-only if using hard links. Do not write through linked paths. Test replacing an old partial month, replaying an identical response, conflicting duplicate plant-days, a known day disappearing and a genuinely empty unpublished tail. Confirm the effective manifest verifies and loading yields one effective record per plant-day after documented duplicate handling. Run `python -m pytest -q tests/test_raw_loader.py tests/test_refresh.py`.

**C1 · Build and gate the staged candidate.** Read section 3, A1/A2/B2 interfaces, and `validation.run_checks`. Implement the CLI contract in `scripts/refresh_pucsl.py`. Two existing validation details need explicit coverage:

- The three annual calendar checks currently group all years from 2015 onward. A January refresh would incorrectly fail full-year holiday counts. Apply these three checks only to complete Jan–Dec calendar years. Keep row-level calendar/schema checks active on partial years. Test both a partial January that passes and a complete year with invalid counts that fails.
- The current build passes the same in-memory frame as both the saved and processed tables. Validate the staged CSV after reading it back with a date index. Compare all required columns with appropriate CSV round-trip precision. Use the real baseline for the 30-day random raw recomputation check, which requires at least 30 trusted dates.

Use fixtures for unchanged, raw-only, changed and failed outcomes. A trusted date moving backwards or a historical change outside the expected correction scope requires a review report and a nonzero exit. Test on a staged candidate that the committed model produces a finite GWh prediction at the latest valid date. Run `python -m pytest -q tests/test_build.py tests/test_refresh.py tests/test_data_release.py`.

**D1 · Serve the same release throughout one render.** Read section 4, `src/lankagrid/serving.py`, `app/streamlit_app.py`, and `tests/test_serving.py`. Preserve `load_data(explicit_path)`. Resolve the identity once in the app and thread it through cached functions that depend on observations, including sidebar range, forecast and importance. Verify full file hashes once per release load, not on every widget event. Test frozen fallback, corrupt live data and two consecutive valid release IDs in the same process. Show the trusted date for the release used to produce the forecast. Run `python -m pytest -q tests/test_serving.py tests/test_data_release.py` plus the focused same-process app test.

**E1 · Mirror an accepted release with a fake Hub client first.** Read section 5. Implement `scripts/mirror_dataset.py` and `tests/test_dataset_mirror.py`. Input is a checkout of the accepted revision and its source SHA. The first managed card update must reconcile any existing hard-coded coverage counts in the public card while preserving attribution and YAML; test against a representative copy. Use one conditional Hub commit, then verify the two downloaded CSVs at its immutable revision. If the remote already matches, return success without writing. Test remote divergence, mismatch after upload, unchanged Git release after an HF outage and rerunning after upload succeeded but local verification was interrupted. Run `python -m pytest -q tests/test_dataset_mirror.py`. No token is needed for these tests.

**F1 · Wire CI and rehearse failure paths.** Read section 6 and the CLI help from C1/E1. Add the workflow and a short operator section to the README. Manual modes: dry run, publish, mirror only. Dry run is the manual default. Gate scheduled publication with a repository variable until rollout succeeds. Dry runs use read-only permissions and no Hub secret. A publishing run validates first, applies only allowlisted staged files, checks the diff, then pushes before mirroring. On no-change runs still check for a stale mirror. Prevent an older retry from replacing a newer accepted release: resolve the current authoritative release on the default branch before mirroring. Test the workflow's commands in a temporary Git repository with a fake Hub. Run `python -m pytest -q` and inspect the workflow diff for path scope, concurrency, permissions and secrets. Report any cloud behaviour still unverified.

**F2 · Operator rollout.** Follow the five rollout steps in section 6. Set the dataset-scoped token as a GitHub secret, run manual dry run, then publish and inspect the public artifacts before enabling cron. Record the Actions run URL, Git SHA, HF revision, both CSV hashes and the date shown by the public app. A green dry run is evidence for fetching and validation only; matching public files and an app forecast are the release acceptance check.

## Outcome and scope

Every morning a GitHub Actions job checks for new daily generation reports and recent corrections. A successful run publishes one validated snapshot for the Streamlit app and mirrors the same bytes to the existing Hugging Face dataset. The app shows the latest trusted observation date and extends its selectable dates using the existing publication lag. If PUCSL is late, the last good release stays available.

Keep the submitted training snapshot, model, feature list, evaluation results, presentation and notebooks fixed. A dataset refresh updates inputs to the fitted model. Retraining and changes to manually curated holidays, elections, disruptions or exclusions are separate reviewed changes. A daily job cannot guarantee the upstream source is current.

## Repository facts that govern the design

| Existing component | Implication |
|---|---|
| `scripts/fetch_pucsl_data.py`, `src/lankagrid/data/pucsl.py` | The downloader skips existing range filenames. It recursively splits failed requests and can return partial results after one child fails. A successful process exit alone does not establish coverage. Preserve its existing archive/backfill behaviour. |
| `src/lankagrid/data/raw_loader.py` | The daily loader globs all JSON files. Adding overlapping monthly requests alongside old partial months can duplicate or conflict with previous plant-day records. The manifest verifier hashes every referenced file. |
| `scripts/build_dataset.py` | Reuse its preprocessing, dictionary and validation code. Inputs and output directory currently point to fixed paths. The summary includes a wall-clock timestamp, so it cannot by itself detect content changes. |
| `src/lankagrid/models/benchmark.py` | Training verifies the processed CSV against the feature-selection SHA-256. Overwriting that CSV breaks reproducibility. |
| `src/lankagrid/serving.py`, `app/streamlit_app.py` | Serving currently reads the training CSV and caches data, forecasts and importance. A new file alone is insufficient if a warm app continues to return cached results. |
| Hugging Face dataset | The public dataset exposes `README.md`, `lka_daily_generation.csv` and `data_dictionary.csv` at its root. Preserve these paths and card metadata. The local `dataset/data/` directory is not the publication destination. |

## Implementation sequence for the coding agent

### 1. Introduce a live snapshot without disturbing training

Use `data/live/` for `lka_daily_generation.csv`, `data_dictionary.csv`, and `release.json`. Keep a small, versioned raw overlay in `data/live/raw/` containing replacement or new months relative to the frozen archive. Git retains prior published versions. Never copy the entire baseline archive into Git again.

Define the release metadata once: schema version, CSV and dictionary SHA-256, raw-input manifest hash, row count, trusted-day count, first dataset date, last dataset date, latest **trusted** date, and creation time in UTC. Give each release a deterministic identity derived from canonical content hashes and schema version. Exclude timestamps from identity. Store refresh attempts and last-check timestamps in Actions summaries. A repeated check of identical inputs should create no commit.

Parameterize the existing build entry points to accept raw and output directories, with their current defaults preserved. Build in a temporary directory. Keep the same external event tables, preprocessing config, unit conventions and dictionary.

**Done when:** an offline build from the frozen raw files reproduces the existing processed CSV hash and leaves all tracked training artifacts untouched.

### 2. Fetch corrections and catch up after missed runs

Add `scripts/refresh_pucsl.py` as the orchestration entry point. Accept an explicit end date for deterministic testing. By default compute yesterday using `Asia/Colombo`. Use the latest trusted published date as the catch-up watermark, falling back to the frozen CSV for the first release. Start from the earlier of the first missing day and the beginning of a rolling 35-day correction window. Round the start down to the beginning of its calendar month. Fetch complete month partitions, with the final partition ending on the requested day. Allow manual backfill of older corrected months. The 35-day default is an operational choice.

Fetch the daily per-plant generation endpoint and the plant metadata needed to interpret it. Inspect all raw inputs consumed by the validation functions before finalizing the endpoint list. Keep the remaining baseline verification inputs available. Quarter-hour dispatch downloads are unnecessary for the daily target. Reuse the existing request encoding, Sri Lankan date normalization, rate limiting and retry logic. Refresh requests must bypass the existing range cache in a staging directory.

For each affected month, account for every requested subrange, including failed leaf requests. Validate response shape, local date bounds, plant IDs, numeric fields and conflicting duplicates. Compare with the previously accepted plant-day coverage. Accept revised values with a recorded diff. Treat unexplained disappearance of previously reported plant-days as a review condition. A valid empty tail can mean late publication. A missing middle partition, or an empty replacement for a previously populated month, must never silently erase history.

Construct a temporary **effective archive** from the baseline and the latest accepted overlay. Supersede every old shard belonging to a refreshed month, including partial-month filenames. Generate a manifest describing exactly the files present with the relative paths expected by the loader. Keep the frozen manifest intact. Compare metadata payloads by content to avoid timestamp-only churn. Stage changes together and expose them only after all required partitions and validations succeed.

**Done when:** offline fixtures cover a month boundary, partial month becoming complete, a revised past value, a missed month, a failed child request, and an unchanged upstream response. No duplicate plant-days or stale manifest entries survive.

### 3. Validate the candidate and select a release

Run the existing builder and validation functions against the effective archive. Reload the written CSV from disk and check its bytes against the proposed hash. Verify unique, ascending, contiguous calendar dates, expected columns/units, and the existing trusted-target rules. Dates with flagged or missing generation remain legitimate calendar rows. Reject an unexpected regression of the latest trusted date. Compare historical output against the last good release: summarize added, revised and newly excluded dates. Full-history preprocessing can propagate a raw correction outside the fetched window. Surface unexpected historical rewrites for review rather than silently changing years of data.

Smoke-test serving with the committed model and the candidate CSV. Use the existing `forecastable` calculation, forecast the latest allowed day and require finite generation in the expected unit. Check that the historical feature cut-off still holds. Preserve the D-minus-2 rule.

Distinguish three outcomes: validated release, successful check with no publishable change, and failed/incomplete input. On failure retain diagnostics and leave both public copies alone. If accepted raw input changes but processed bytes do not, persist the validated raw overlay when needed for future builds; avoid an HF data release solely for an attempt timestamp.

### 4. Point Streamlit at the released snapshot

Resolve the live CSV when a valid release manifest exists. On first installation, the absence of a live release selects the frozen CSV. A present but inconsistent live release must produce an actionable error. Preserve explicit-path callers of `load_data` and leave benchmark/training paths alone.

Read the lightweight release identity before entering cached functions. Pass it as an ordinary, hashed argument to cached data, forecast and importance functions. Use the same identity throughout a render. Keep the saved model cached independently. Display “Latest trusted observation” with the actual date, including when PUCSL publication is delayed.

**Done when:** the same running app process sees release B after release A, its forecast range updates, and the frozen fallback still works before the first release.

### 5. Publish and recover across GitHub and Hugging Face

Treat the accepted Git commit as the authoritative release. Stage only the approved live paths, commit on the current default branch using a normal fast-forward push, and retain the SHA. On a concurrent branch update, rebuild against the new head or fail and retry. Never force-push. Confirm the repository's branch rules allow the chosen write path; if direct bot writes are blocked, use a data-only PR and mirror the accepted merge commit.

Mirror from the **accepted commit**, never from an uncommitted candidate. Use one Hugging Face dataset commit containing the two existing root CSV paths, release metadata and the updated machine-managed data-card facts (coverage, row counts, hash and source Git SHA). Preserve the card's YAML front matter, attribution, limitations and hand-written content. Pin the Hub client in workflow-only dependencies. Use a fine-grained write token scoped to the dataset, stored as `HF_TOKEN` in GitHub Actions secrets. Use the Hub's expected parent revision to detect conflicting edits.

After upload, read files at the returned Hub revision and compare SHA-256 hashes against Git. On **every** scheduled or manual run, reconcile the latest published Git release with the Hub, even if the fetch has no new rows. Allow a manual mirror-only retry by accepted SHA. Two services cannot share an atomic commit: if the HF upload fails after Git succeeds, report partial publication and retry the missing mirror without minting another data version. Never roll back valid Git data solely because HF is temporarily unavailable.

### 6. Schedule, observe and roll out

Add `.github/workflows/refresh-pucsl.yml` with manual dispatch and a daily cron. Suggested schedule: `17 3 * * *` UTC, **08:47 Sri Lanka time**. This schedules a check, not a promised PUCSL publication time. Use one concurrency group across scheduled and manual publishing runs and `cancel-in-progress: false`. Restrict write permissions and the HF secret to publishing jobs on trusted default-branch code. Keep normal PR tests offline and read-only. Put dependent Git and HF steps in the same workflow or explicitly dispatch the mirror; do not rely on bot-generated pushes starting another Actions workflow.

The run summary should report requested/retrieved coverage, trusted-through date, changed and flagged dates, validation outcome, release hash, Git SHA and HF revision where available. Distinguish a successful no-change run from upstream data becoming increasingly stale. Report source lag in Colombo calendar days; choose an alert threshold after observing the actual publication cadence. Preserve failure details in workflow artifacts, excluding credentials.

Roll out in this order:

1. Run fixture-based tests and baseline reproducibility checks locally.
2. Dispatch a live **dry run**. It may fetch and build but must not publish. Compare revised dates and the latest valid forecast with the current app.
3. Configure the HF secret and Git permissions. Dispatch one real publication. Verify the CSV hashes on both services and check a forecast on the public app.
4. Run the workflow again on unchanged input. Confirm no redundant commit and no redundant HF upload. Exercise a failed HF mirror followed by a mirror-only retry.
5. Enable the daily schedule. Keep the assessment snapshot reproducible and record the first successful workflow link in the README.

For rollback, revert the complete erroneous live release on Git, run the mirror against the restored release, and verify the public app and both hashes again.

## Minimum regression suite

| Case | Expected result |
|---|---|
| First run from frozen snapshot; delayed upstream tail | Original history remains intact; trusted-through date follows observations. |
| Calendar month rollover; leap day; UTC/local midnight boundary | Each observation maps to its correct local date exactly once. |
| Corrected recent value; identical retry | One accepted revision for the correction; repeat produces no timestamp-only commit. |
| Partial response, hard HTTP failure, invalid metadata, conflicting duplicate | Failure is visible; published release and model remain unchanged. |
| Stable inputs and missing or corrupted live manifest | First-install fallback and corrupt-release error are distinguishable. |
| Same model/day across two live releases | Cached forecasts and importance follow the new data identity. |
| Git succeeds, HF fails, next run has no data change | Only the missing mirror is repaired and hashes match. |
| Simultaneous manual and scheduled runs | Serialization or fast-forward conflict handling prevents lost updates. |

## Handoff for a smaller coding model

Implement one numbered section per pass. Read the files named in the relevant section and their nearest tests only. End each pass with the changed paths, exact test command and result, and remaining external verification. Use temporary directories and mocked HTTP for regression tests. Never execute the notebooks, retrain a model, regenerate slides or rewrite the source ZIP as part of this pipeline. The only rollout actions that need live credentials are publication and the public deployment check.

Operational references: [GitHub scheduled workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) and [Hugging Face Hub commit API](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_commit).
