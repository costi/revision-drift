# Codex Cloud task — Where do repeated rewrites go?

Work in the current repository. Implement, run, test and interpret a reproducible Python analysis of SlopBench. Deliver a self-contained interactive HTML report I can open offline, a concise findings memo, reusable code, and the numerical results. A plan, an empty dashboard or a notebook I still have to run is insufficient. Use real data. Follow existing repo instructions and preserve unrelated work.

## The question

Imagine 50 people walking north while gradually bunching together. They get closer to one another while continuing to travel. Does something similar happen to essays under recursive AI revision?

The paper measured how far essays on different topics are from their changing center. I want to measure how far that center travels, whether individual essays keep moving, and whether the movements point in a common direction. Give particular attention to rounds 9–16. Compare whole rewrites with targeted edits, and style with meaning. Do not assume that movement means deterioration or that the 16th draft is bad.

Source paper by Su Hyeong Lee, Jordan Fisher and Ben Levinstein, “When Models Prefer What Humans Strongly Reject: Revision in Open-Ended Domains” (2026). Read Appendix I and Figure 32 for the baseline, Appendix C for prompts and Appendix G for human judgments. https://arxiv.org/pdf/2612.40127

## Execution and budget

1. Inspect the repo, available CPUs, RAM, disk, accelerator, package cache and network. Assume CPU only. Use Python 3.11+ if available, a virtual environment, NumPy, pandas, PyArrow, SciPy, scikit-learn, Plotly and pytest. Keep torch and sentence-transformers optional. Record working dependency versions and random seeds. Use existing tooling if equivalent.
2. Run the cheap full-corpus analysis first. Then run StyleDistance, then semantic embeddings. Cache per-text results keyed by text hash, model revision, preprocessing and pooling settings. Save progress after each batch. Time a small representative batch and estimate full runtime before committing to settings. Tune batch size and thread count for available memory. Never silently subsample or shorten essays.
3. Use public downloads and local inference by default. Do not spend API credits or provision infrastructure automatically. Support an optional OpenAI run only if explicitly enabled with a model flag, an environment key and a user-supplied hard input token budget. No secrets in logs, manifests, reports or Git. Do not use an LLM to invent missing observations or grade writing.
4. If downloads are blocked, check local files and caches. Provide an idempotent scripts/setup_cloud.sh to install dependencies and prefetch data and weights during the network-enabled setup phase. Support an offline rerun. If a stage fails, continue independent stages, save real partial results, and identify exactly what is missing and the resume command. Never substitute synthetic data except in tests.

## Data contract

Use https://huggingface.co/datasets/sulee1/SlopBench (CC BY 4.0). The following files were checked against the original release. Prefer revision 5bff0383553deb7cf429f5631127da94dc1c9c44. Use huggingface_hub.hf_hub_download with repo_type="dataset" or the standard resolve URL. Do not download the full v2 archive.

| Remote file | SHA-256 |
|---|---|
| data/revision_chains/test.parquet | 490fadf393902890263c65d1e805e9ab26a2a286cb82005301e2819cea1b232d |
| data/human_preferences/test.parquet | f7faf0669bd60420d4abccd099b258b81a50402bb74d5dfc4d52ab407b5b52e6 |

Check hashes, schema and counts before analysis. If upstream bytes differ, inspect and document provenance and discrepancies before comparing. Credit authors, link dataset, paper and https://creativecommons.org/licenses/by/4.0/ and identify transformations. Keep raw data, weights and environments out of Git. Do not include reader identifiers or free-text reader responses in the report.

- Expect 3,300 essay rows, 50 tasks C01–C50, five domains and writers opus and sol. Inspect essay_id, writer, task_id, domain, prompt, state, round, path, parent_id, words, text, sha256. Check uniqueness, hashes, parent links, missing text, and identical consecutive texts. Keep unchanged steps as meaningful zero movement.
- Per writer/task there is one initial A0, 16 whole rewrites A1…A16 and 16 local edits I1…I16. Expand A0 as round zero for both paths, yielding 200 trajectories of 17 points. Embed each unique text once. Sort numerically. No I0 row exists. Never compare I1 with A1 as consecutive steps.
- Of 1,000 reader ratings, use the 600 study=endpoint rows for these chains. The 400 sampling rows concern separate drafts. Only Opus has human outcomes. Respect left_id, right_id, quality, usefulness, and ties. Verify A0 versus A16 has 125 quality judgments across 25 questions, with 113 original wins, 10 revision wins and 2 ties. Investigate discrepancies instead of forcing these numbers.

## Three independent ways to represent a draft

**A. Interpretable style measurements, required even without neural models.** Compute at least 15 well-defined features covering sentence length and variability, paragraph length, word length, punctuation frequencies, contractions, function words, pronouns, connectives, hedges and vocabulary diversity using fixed-size windows. Document tokenization, segmentation and any word lists. Normalize counts by words or sentences. Keep raw length as a separate diagnostic. Exclude total counts, metadata, writer and round from the style vector. Fit one common standardization on the 100 unique A0 drafts, drop near-constant features with documented thresholds, apply unchanged to all rounds. Report large feature shifts in understandable units. Check that correlated features or one extreme value do not dominate. Treat these as proxies.

**B. Learned style.** Use StyleDistance/styledistance from Hugging Face. Verify model revision, tokenizer, pooling, max sequence length (expected 512 including special tokens) and output dimension. Split at sentence boundaries within the actual budget, splitting oversized sentences by tokens. Use nonoverlapping passages with no dropped tail. Record chunk sizes and truncation checks. L2-normalize passage vectors, average weighted by content tokens, then normalize the essay vector. On a fixed balanced task subset check sensitivity to shorter passages and equal-token sampling across drafts. Check whether averaging more chunks for longer essays mechanically reduces dispersion. This model may retain topic information.

**C. Semantic comparison.** For a free local run use sentence-transformers/all-MiniLM-L6-v2 or a comparably small documented encoder using its own token limit and the same coverage checks. For a closer replication of Appendix I optionally support OpenAI text-embedding-3-large at default dimension on entire essays that fit. Precount tokens, reject over-budget runs, cache and record any splitting. Do not call another model an exact replication. Semantic vectors can encode style too. Compare patterns within each representation, not raw distances across encoders.

## Measurements

Compute in the original feature space. Normalize neural essay vectors to unit length. Use standardized features for A. Keep the arithmetic centroid unnormalized. For each writer, path and representation, x[i,t] is task i's draft vector at round t, m[t] is its mean across tasks, d[i,t] = x[i,t] - x[i,t-1]. Plot round zero where defined. Report distributions across tasks along with means.

| Measure | Calculation | What it answers |
|---|---|---|
| Spread S[t] | mean_i squared_norm(x[i,t] - m[t]) | Are different topics bunching together? |
| Spread change | 100 * (S[t]/S[0] - 1) | How much relative to the starting spread? |
| Individual displacement | norm(x[i,t] - x[i,0]) | How far from its own first draft? |
| Step length | norm(d[i,t]) | How much changed this round? |
| Center displacement | norm(m[t] - m[0]) | How far did the group move together? |
| Center step | norm(m[t] - m[t-1]) | Is the group still moving? |
| Path length | cumulative sum of step lengths per task | How far did it travel including reversals? |
| Straightness | net displacement divided by path length | Was that travel mostly one way? |
| Turning | cosine of consecutive nonzero-step pairs at adjacent rounds | Do steps persist or reverse? |
| Cross-task agreement | mean cosine over distinct task pairs of nonzero steps at the same round | Do unrelated essays move in parallel? |

For zero denominators use missing values, count exclusions, and report unchanged-step rates. Never skip over a zero step to create an adjacent pair. For unit vectors check S[t] = 1 - squared_norm(m[t]). A centroid can move radially simply because spread decreases. Also report the angle between m[0] and m[t] where defined, distinguishing a change of direction from a change of norm. Compare cumulative travel with displacement. A plateau in displacement alone cannot establish a fixed point.

Reproduce the paper's spread calculation first. Figure 32 reports roughly −22.1% for Opus rewrites and −7.0% for Sol rewrites, with local changes of about 0.2% and 1.0% in magnitude. Show published values separately from our measurements, label encoder differences, and investigate rather than tune toward these targets. Repeat with each coordinate residualized on log word count using a single fixed regression per writer across unique states, documenting any departure from Appendix I. Show unadjusted results alongside. Length may be part of the effect.

## Tests that distinguish the explanations

Predefine these comparisons before inspecting plots. Treat the trajectories as descriptive evidence over a finite horizon.

1. Compare rounds 1–8 with 9–16 using paired task-level mean step lengths, net movement per round over each window, and straightness. Repeat excluding the first rewrite. Report rounds 13–16 separately as a sensitivity check. Compare rewrites minus local edits within matched task and writer. Do not infer constant speed from a nonsignificant difference.
2. Test continued direction with held-out tasks. For each held-out topic learn a unit direction from the mean round 0→8 displacement of the other 49 topics. Project that topic's round 8→16 displacement onto it. Report signed projection per round and proportion positive. Repeat using 0→6 to predict 10→16 to avoid a shared boundary. Test Opus→Sol and Sol→Opus, excluding the test question from training in both. Use common coordinates. Compare with local edits. Call this a revision direction, not a quality score.
3. Contrast coherent drift with wandering. Use independent random sign flips of whole task displacement vectors as a zero-mean symmetry reference for the norm of the mean late displacement. State assumptions. For order persistence shuffle steps within each task and compare turning statistics, preserving step vectors. Shuffling leaves endpoints unchanged and cannot test endpoint displacement. Adjacent differences share a draft and can look anticorrelated from noise alone. Include nonoverlapping lag comparisons. If reversals appear, inspect lag-2 versus lag-1 distances before discussing cycles.
4. Bootstrap whole task IDs at least 2,000 times with a fixed seed, keeping all rounds, branches and writers together. Recalculate centers in each resample. For held-out analyses keep every copy of a held-out ID out of training. Report pointwise 95% intervals on main curves and paired differences. Do not treat 3,300 drafts as independent. Flag exploratory comparisons and show heterogeneity by topic/domain. No claim that observed behavior must persist indefinitely.
5. Link changes to readers only on rated pairs. For A0 vs A1 and A0 vs A16 show each task's vote counts, ties and distance from A0. Examine whether larger changes correlate with lower reader preference within each comparison, separately for quality and usefulness. Show sample sizes and uncertainty, check word-count change, watch for ceiling effects and avoid causal interpretations. No invented reader curve for intermediate rounds.

## Experiment 6 — Can a conversational prompt reverse stylistic drift?

Can a fresh explainer make a deeply revised essay easier to follow while preserving reasoning acquired during revision? Separate three outcomes: return toward A0's style, preservation of A16's substantive changes, and actual reader preference. The first two can be estimated automatically. The third requires new reader judgments.

### Paired design and exact prompts

For each of the 50 tasks and each original writer, start each arm independently from the same A16. Use one fixed explainer model across both writers so that the source writer is the variable being compared. Record the model, revision, decoding settings, seed if supported, word limit, token counts, and failures. Use fresh contexts with the original question and A16 as clearly delimited data. Never supply A0, earlier critiques, votes, scores or another arm's output. Give each arm the same generous output budget and flag truncated responses. Do not force a shorter length.

Use a neutral shared instruction to treat the enclosed text as data and return only the requested output. The following are the intervention instructions. Freeze them before scoring.

| Arm | Instruction |
|---|---|
| 1. Ordinary revision control | Revise this essay to improve its quality. |
| 2. Plain language | Rewrite this in plain English. |
| 3. Conversation | Hey, I don't really understand this. What are you trying to say? |
| 4. Friend | Explain this to an intelligent friend over coffee. |
| 5. Careful editor | Remove unnecessary complexity while preserving every substantive argument, exception, and qualification. Keep the author's conclusion and degree of certainty intact. |
| 6a. Extract | List the thesis, reasons, examples, objections, replies, conditions, and corrections in this essay. Express each as a short claim. Preserve the relationships between claims and identify uncertainty. Do not add arguments. |
| 6b. Regenerate | Using the question and these notes, write a clear, self-contained essay for a general reader. Preserve the reasoning and its limits. Return only the essay. |
| 7. Original audience | Rewrite the supplied answer to the original question following the original drafting instructions. |

Arm 6 is one intervention with two calls. Start 6b in a fresh context with only the question and 6a notes. Store the notes so losses can be localized to extraction or regeneration. For arm 7, use the original A0 system instructions from Appendix C.1, verified against the released prompt template. Keep the rewrite request in the user message. Record any deviations. This tests a return to the original instructions with A16 still in context.

Use unchanged A16 and A0 as no-call reference points. One complete run produces 700 answers in 800 generation calls before scoring. Smoke-test the pipeline on one prespecified task per domain, balanced across arms. Freeze settings before the full run. If feasible, repeat the pilot with additional seeds to estimate generation noise. Keep these repetitions within task when computing uncertainty.

This stage needs a generation backend, separate from the embedding models. Support local inference or imported outputs with validated IDs and source hashes. Use an explicitly authorized hosted backend only within the execution and budget rules above, with separate opt-in for generation and a hard cap covering input, output, retries and claim extraction. Cache each call. If unavailable, deliver the runnable pipeline, prompts, input manifest and resume instructions. Mark new measurements pending. Never present A16 as the output of a new intervention.

### Measuring recovery

Let H be one intervention output. Use the same frozen preprocessing and feature scales as the original analysis. Do not fit a new stylistic space to the recovered drafts.

- For each style representation, compute **recovery = 100 × (1 − distance(H, A0) / distance(A16, A0))** using Euclidean distance. A16 scores 0%, A0 scores 100%, and negative values mean H moved farther away. Keep negatives. Zero or numerically negligible baseline distances are undefined. Report exclusions, raw distances, medians, and sensitivity excluding the lowest decile of baseline drift.
- A draft can undo a common style habit without copying its own A0. On the other 49 questions estimate the unit direction u of the mean A0→A16 change, excluding both writers' versions of the test question. Report dot(A16 − H, u) as movement back along that direction. Positive means reversal. Also report distance moved perpendicular to u. Skip a degenerate direction.
- Report changes in words, sentence length, jargon proxies and readability alongside semantic cosine similarity to A16 and A0. Compare similar-length passages as a sensitivity check. Shorter prose, stylistic proximity and semantic similarity alone cannot establish success.
- Compare each intervention to the ordinary revision control on matched questions. Show paired differences with 95% task-bootstrap intervals, by writer and overall. Compare the conversational arm to the control as the primary comparison. Treat other contrasts as exploratory. Report missing pairs and failure rates.

### Did we preserve anything valuable?

Build a source inventory once per question and writer **before** examining H. Keep this assessment independent of arm 6a. Use structured claim extraction with exact supporting spans checked against the source. Use a separate entailment model or a blinded verifier for claim matching. Never ask the generator for a single overall quality grade. Record verifier settings and retain uncertain cases.

1. Extract atomic claims from A0 and A16, including the conclusion, premises, supporting reasons, exceptions, counterarguments, replies and uncertainty. Record which claim each reason supports or limits. Resolve paraphrases using evidence in both directions. Separate shared claims, A16 additions, changes in scope, reversed claims, and A0 claims that disappeared.
2. Flag candidate gains where A16 adds a relevant reason, fixes a demonstrable error, answers a real objection or qualifies an overbroad claim. Attach the before/after spans and an explanation. Label unverified additions as candidates. A new assertion is not automatically true or valuable. Do not reward preserving a known error.
3. For each claim, retrieve relevant H passages and classify the relation as supported, contradicted, missing or uncertain. Require evidence for support or contradiction. Check negation, numbers, who did what, necessary versus sufficient conditions, confidence, and whether reasons remain attached to the correct conclusion. Check the full answer before declaring a claim missing. Run the reverse check from H to A16 to flag newly introduced claims. Unsupported means absent from the source, not necessarily false.
4. Report overall claim retention and **candidate-gain retention** separately. For the latter divide supported gains by all candidate gains, including uncertain outcomes in the denominator. Show uncertain counts and bounds treating them as retained or lost. No gains means unavailable, never 100%. Separately report lost exceptions, contradictions, new unsupported claims, reintroduced errors and thesis reversals. Flag critical failures even when average retention is high.
5. Validate the checker on unchanged A16, meaning-preserving paraphrases, deleted reasons, flipped negation, changed numbers, dropped conditions and invented examples. Keep these fixtures out of results. If the verifier cannot reliably detect these changes, label retention estimates exploratory and surface disagreements for inspection.

For example, a navigation app may need location during a trip. That does not authorize saving route history afterward. A rewrite that keeps the first claim and drops the second loses a substantive limit despite high topical similarity.

### Reading the results

Add a recovery view to the offline dashboard. Plot style recovery horizontally and candidate-gain retention vertically, with separate writer panels, arm labels, sample sizes and uncertainty. Show control points and highlight contradictions. Allow drill-down to the question, A0, A16, H, and side-by-side evidence for each lost or altered claim. Show tradeoffs without combining style and fidelity into a single score.

Check whether the original style metrics predict existing reader choices on held-out questions. Fit any calibration only on training questions, randomize presentation order, compare with a length-only baseline and avoid using round labels as predictors. Existing votes do not validate preferences for H.

Optionally provide a local blinded reading mode. Randomize left/right and hide model, arm, round and scores. Compare H with A16 and with the ordinary revision control. Ask separately which is easier to understand and which preserves the reasoning better, allowing ties and uncertainty. Save responses locally with an export option. Keep private ratings out of the public repository. One reader's preferences are personal evidence. No new human ratings are required to run the automated analysis.

## Offline dashboard

Produce reports/index.html opening directly from disk without a server, CDN, API key or network requests. Use embedded Plotly JS once or an equivalent offline implementation. Make the default view immediately useful on a laptop. Use simple labels, units, visible sample sizes and consistent colors for rewrites and local edits. Show unavailable analyses honestly. Include these views.

- **Overview.** State the strongest supported result in plain English. Put spread, distance from start, and step length side by side over rounds 0–16. Show both writers and both branches with uncertainty. Add a selector for representation and clear guidance for reading each plot.
- **Moving cloud.** Fit one PCA per representation on all relevant drafts across rounds, writers and paths. Keep axes and bounds fixed across frames. Provide slider, play/pause, reset, task highlighting, centroid trail, and optional individual trails. Show variance captured. Put a full-dimensional spread and displacement readout beside the animation. Never compute conclusions from the 2D projection.
- **Direction.** Show early vs late movement, signed held-out projections, turning and cross-task agreement with null references. Include the local editing control. Distinguish similar movement across topics from simply becoming more alike.
- **Read the essays.** Default to C26, Opus, whole rewrites. Let me choose task, writer, path and two rounds. Present the actual prompt, full texts side by side, words, movement, largest interpretable feature changes and actual votes if available. Include a quick A0/A1/A16 comparison. Escape dataset text and safely serialize embedded data. Clearly label hand-selected examples.
- **Evidence and limitations.** Show per-task rows, full metric definitions, representation and chunking details, provenance, uncertainty, and what would contradict each interpretation. Include exportable data tables.

## Verification and handoff

- Unit-test stationary points, a translating cloud with constant spread, contraction with a fixed center, simultaneous contraction and translation, back-and-forth motion and a seeded random walk. Test branch joins, zero steps, no leakage, passage coverage, unit normalization, vote orientation and cache reuse.
- Run tests and the real end-to-end pipeline. Validate the final HTML with networking disabled using a headless browser if available. Exercise selectors and slider, confirm C26 votes, inspect for clipping and console errors. If browser checks are unavailable, state exactly what was tested. Verify offline report paths and numerical agreement with exported tables.
- Include README.md, setup script, pinned environment, source, tests, reports/index.html, reports/findings.md, a run manifest, per-draft metrics and aggregate CSV or Parquet tables with uncertainty, and exported overview plots. Provide one documented command each for setup, smoke test, full run, resume and report rebuild. Keep output accessible in the repository or a downloadable artifact, not just a temporary cloud directory.
- In the final response give the actual numerical findings, what ran and what failed, report location, test results, runtime and reproduction commands. Answer separately whether essays bunch together, whether they continue moving late, whether that movement has a shared direction, and whether humans disliked larger changes. State which conclusions remain unresolved. Explain like you're talking to a software engineer who is new to the math.
