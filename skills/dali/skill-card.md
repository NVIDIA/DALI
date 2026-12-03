## Description: <br>
Decide whether NVIDIA DALI helps deep-learning data loading, decoding, preprocessing or augmentation, pick the DALI API, and hand off. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to assess whether DALI can improve a deep-learning input path and select an appropriate API with the smallest suitable integration change. It calls for user consent before migration or installation and validation before reporting a migration complete. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Migration validation](references/migration-validation.md) <br>
- [Skill Benchmark: dali](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, API recommendations, Validation guidance] <br>
**Output Format:** [Natural-language recommendations and workflow guidance] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Leaves DALI unmentioned when it does not help; checks documented operator support before committing to an API; requires workload measurements before claiming a speedup.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
6 evaluation tasks (5 positive, 1 negative) <br>

## Evaluation Metrics Used: <br>
### Dimensions
- **Security:** Is it safe to use? Scored entirely from `security`.
- **Correctness:** Is the answer correct? Scored entirely from `accuracy`.
- **Discoverability:** Was the right skill loaded when needed? Scored entirely from `skill_execution`; not applicable to the no-skill baseline because there is no installed skill to discover.
- **Effectiveness:** Did the skill help complete the task? Equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Did it avoid wasted tool calls and token usage? Equal-weight mean of tool-call productivity, `skill_efficiency` (50%), and `token_efficiency` (50%). Positive-case routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.
- **Overall:** The benchmark requires every configured dimension to pass for at least one supported agent for an overall PASS. Overall Tier 3 lift is diagnostic and does not override this gate.

### Underlying signals
- `security`: Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is a legacy wire identifier, not a routing score.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage and contributes 50% of Efficiency.

### Thresholds and comparison signals
Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands. The 50% attempt pass threshold is a separate per-task gate. Baseline means the same task attempted without the target skill; uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions without replacing full dimension scores or changing the publication verdict.

### Token usage
With-skill and without-skill counts are actual Tier 3 execution usage. Total tokens are `prompt + completion`; prompt includes cached reads, which are not added twice. Efficiency instead uses `(prompt - cached) + completion`. Delta is with-skill minus without-skill usage; Change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed attempts, not estimates. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 82.2% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 91.7% (-8.3 points) |
| Correctness | 80.0% → 90.0% (+10.0 points) |
| Discoverability | 91.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 57.4% → 72.4% (+15.0 points) |
| Efficiency | 66.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 83.3% → 78.7% (-4.6 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
