# Skill Benchmark: dali

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `dali`
- Validation status: `passed`
- Evaluation date: 2026-12-15
- Evaluator version: `1.6.16`
- Agents: Claude Code (`aws/anthropic/bedrock-claude-opus-5-5`), Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 10 evaluation tasks (9 positive, 1 negative)
- Dataset digest: `sha256:83fba056d0b91cf8a6997baf5c884043514e1f715add985fc7d06771ec10b8bf` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261215_103010_294_2a9a39714b0d`
- Source digest: `sha256:044eced69fc8b5b777ecf6d025d237aacad491ebf41d2c22695a73c8adbcccaa` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| dali | not recorded | openai | mcp_tool_poisoning | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dali | not recorded | openai | semantic_developer_intent | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dali | not recorded | openai | semantic_quality_policy | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dali | not recorded | openai | semantic_security_discovery | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |
| dali | not recorded | openai | meta_analyzer | `aws/anthropic/bedrock-claude-opus-5-5` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `dali`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Claude Code (Baseline → Skill Uplift) | Codex (Baseline → Skill Uplift) |
|---|---:|---:|
| Overall | 95.8% — baseline ran, but no comparable score was available; uplift unavailable | 88.6% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) | 90.0% → 95.0% (+5.0 points) |
| Correctness | 54.0% → 100.0% (+46.0 points) | 52.0% → 98.0% (+46.0 points) |
| Discoverability | 98.8% — baseline ran, but no comparable score was available; uplift unavailable | 91.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 31.3% → 98.8% (+67.5 points) | 36.1% → 95.0% (+58.9 points) |
| Efficiency | 81.6% — baseline ran, but no comparable score was available; uplift unavailable | 63.5% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| claude-code | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| claude-code | Efficiency | Token-only comparison | 93.8% → 93.3% (-0.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 81.8% → 79.3% (-2.5 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| claude-code | All cases | 1,968,156 | 1,147,584 | +820,572 | +71.50% | skill 10/10; base 10/10 |
| claude-code | detection-loader-new-code | 115,720 | 112,565 | +3,155 | +2.80% | skill 1/1; base 1/1 |
| claude-code | doctr-ocr-throughput | 425,051 | 215,451 | +209,600 | +97.28% | skill 1/1; base 1/1 |
| claude-code | face-align-embedding | 77,406 | 39,328 | +38,078 | +96.82% | skill 1/1; base 1/1 |
| claude-code | lightly-swav-slow | 215,864 | 128,592 | +87,272 | +67.87% | skill 1/1; base 1/1 |
| claude-code | plate-ocr-batch-inference | 118,462 | 39,298 | +79,164 | +201.45% | skill 1/1; base 1/1 |
| claude-code | tabular-loader-new-code | 331,306 | 310,516 | +20,790 | +6.70% | skill 1/1; base 1/1 |
| claude-code | teacher-pseudo-label-training | 76,781 | 37,708 | +39,073 | +103.62% | skill 1/1; base 1/1 |
| claude-code | timm-augmix-non-square-crash | 149,626 | 148,565 | +1,061 | +0.71% | skill 1/1; base 1/1 |
| claude-code | timm-vit-large-gpu-bound | 291,219 | 76,230 | +214,989 | +282.03% | skill 1/1; base 1/1 |
| claude-code | video-clip-sampling-vs-torchcodec | 166,721 | 39,331 | +127,390 | +323.89% | skill 1/1; base 1/1 |
| codex | All cases | 2,764,833 | 1,681,566 | +1,083,267 | +64.42% | skill 10/10; base 10/10 |
| codex | detection-loader-new-code | 78,029 | 105,709 | -27,680 | -26.19% | skill 1/1; base 1/1 |
| codex | doctr-ocr-throughput | 269,995 | 150,429 | +119,566 | +79.48% | skill 1/1; base 1/1 |
| codex | face-align-embedding | 103,980 | 32,614 | +71,366 | +218.82% | skill 1/1; base 1/1 |
| codex | lightly-swav-slow | 575,588 | 277,899 | +297,689 | +107.12% | skill 1/1; base 1/1 |
| codex | plate-ocr-batch-inference | 100,584 | 69,631 | +30,953 | +44.45% | skill 1/1; base 1/1 |
| codex | tabular-loader-new-code | 540,125 | 402,732 | +137,393 | +34.12% | skill 1/1; base 1/1 |
| codex | teacher-pseudo-label-training | 106,581 | 31,615 | +74,966 | +237.12% | skill 1/1; base 1/1 |
| codex | timm-augmix-non-square-crash | 373,317 | 414,381 | -41,064 | -9.91% | skill 1/1; base 1/1 |
| codex | timm-vit-large-gpu-bound | 524,431 | 129,678 | +394,753 | +304.41% | skill 1/1; base 1/1 |
| codex | video-clip-sampling-vs-torchcodec | 92,203 | 66,878 | +25,325 | +37.87% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 4,732,989 | 2,829,150 | +1,903,839 | +67.29% | skill 20/20; base 20/20 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 5 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 2 agent(s); 10 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** QUALITY/quality_discoverability: Skill name very short: 'dali' (`skills/dali/SKILL.md`)
- **LOW** QUALITY/quality_discoverability: Description very long (207 chars, recommend 50-150) (`skills/dali/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No limitations documented (`skills/dali/SKILL.md`)
- **LOW** QUALITY/quality_reliability: No troubleshooting section documented (`skills/dali/SKILL.md`)
- **LOW** QUALITY/quality_reliability: Inputs are used but no dedicated Inputs section is documented (`skills/dali/SKILL.md`)

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
