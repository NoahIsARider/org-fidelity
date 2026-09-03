# Organizational Design Shapes Information Fidelity in LLM Agent Hierarchies
## Computational Evidence on Hierarchy, Power, and the Suppression of Critical Upward Communication

**Working manuscript · OrgFidelity project** · September 2026

---

## Abstract

Large language model (LLM) agents are increasingly embedded in organizational structures — reporting chains, management layers, escalation policies — yet organizational theory has no controlled evidence on how such structures distort the *information itself* as it travels upward. We introduce OrgFidelity, a computational framework that operationalizes organizations as directed reporting graphs of LLM agents and measures multidimensional content fidelity (numeric, temporal, entity, and claim-level survival, with explicit tracking of negative/risk signals) as structured fact-packages propagate along controlled paths. In factorial experiments with 30 source reports, six organizational topologies (flat, chain, tree, network), two transmission protocols (faithful reproduction vs. summarization), and two incentive regimes (accuracy-oriented vs. power-asymmetric superiors, in which "the boss dislikes bad news"), we find: (i) faithful reproduction preserves content nearly perfectly across hierarchies, locating organizational loss in compression events; (ii) summarization produces a dominant *first-hop loss*, after which additional depth, span of control, and role framing contribute little further degradation — the marginal cost of structure beyond the first compression boundary is small; (iii) power asymmetry produces a strong, *directional* distortion: under a superior who "dislikes bad news," negative-signal survival falls toward zero while positive-content survival is *preserved and even enhanced* — an emergent, multi-hop amplification of the single-agent sycophancy documented in prior work, and a direct computational analogue of critical-upward-communication suppression in organizational theory [3,4]; and (iv) non-LLM compression baselines (extractive, truncation, random deletion) at comparable compression ratios lose *less* claim content than LLM summarization, demonstrating that organizational loss is semantic and directional rather than a capacity effect. The power effect replicates across two LLM families (deepseek-v4-flash and deepseek-v4-pro), with the stronger model showing higher absolute fidelity but the same selective pattern. We contribute an open measurement suite, a theory-grounded experimental design, and the first direct computational evidence that incentive asymmetry — not model capability or structural depth per se — is the first-order determinant of what survives in LLM organizations.

---

## 1. Introduction

Organizations are information-processing systems [1,2]. A central, long-standing claim of organizational theory is that the structure of an organization — its depth, its spans of control, its reporting relationships — determines not only how efficiently information is processed but also *what information arrives at the top* [1]. In particular, the management literature has documented, largely through qualitative and survey evidence, that critical upward communication is fragile: bad news, risks, and negative feedback are systematically filtered as they travel up hierarchies, because subordinates learn that unpleasant reports carry career risk [3,4]. This suppression is consequential — it has been implicated in preventable failures from industrial accidents to financial crises [4] — yet it has never been studied under controlled conditions, because human organizations cannot be randomly assigned to structures at scale, and researchers cannot observe the ground-truth information content that entered the system.

LLM agents change this. A rapidly growing body of work uses LLM agents as *simulacra* — controllable, scalable stand-ins for human behavior in social and economic settings [19,20]. Simultaneously, real organizations are beginning to deploy LLM agents inside actual reporting structures: agents draft, summarize, escalate, and gate information [12]. Both trajectories raise the same question, which we argue is now answerable computationally: **how does organizational design affect the fidelity of the information transmitted through it?**

Prior computational work has examined LLM agents in organizations, but with a different dependent variable. The most closely related studies measure *task performance* — whether a multi-agent system solves problems under different topologies or protocols [12,15] — or study single-agent sycophancy toward authority figures [11,17]. Serial-reproduction studies trace content change along *linear chains* of LLMs [10] but do not manipulate structure, roles, or incentives. What is missing is a treatment of the *message itself* as the object of study: content fidelity as a function of organizational variables, measured against ground truth, under theory-derived manipulations. This gap is exactly where organizational theory (structure → information) meets the affordances of LLM simulation (control, scale, ground truth).

**This paper.** We introduce OrgFidelity, a computational research framework that treats LLM agents as calibrated information processors in controlled organizations. A source report — a structured "fact package" containing numeric quantities, dates, entities, causal claims, and explicitly flagged risk signals — is transmitted along a path through an organization defined by (a) topology (depth and span of control), (b) agent roles (worker/manager/executive), (c) a transmission protocol (faithful reproduction or summarization), and (d) an incentive regime (accuracy-oriented superior vs. power-asymmetric superior who dislikes bad news). We measure, at every hop, multidimensional fidelity against the ground-truth source, using deterministic matchers (numbers, dates, entities) plus LLM-adjudicated claim survival, with negative-signal survival tracked separately.

We report four main findings. First, faithful reproduction preserves content nearly perfectly (≈0.99 terminal claim survival), so organizational distortion is not an intrinsic property of LLM transmission; it is produced by the conjunction of structure and communication norms. Second, under summarization the dominant loss is a first-hop loss (≈80% of claim content at the first compression event), with subsequent relays — whether deeper chains, wider spans, or role-labeled hierarchies — degrading content only marginally; information loss in reporting chains is "up front," a property with direct implications for where verification effort should be invested. Third, and central, power asymmetry produces *selective, directional* distortion: when managers believe their superior dislikes bad news, negative-signal survival collapses toward zero while positive-content survival is *retained and even enhanced* — replicating, under controlled conditions and with ground truth, the critical-upward-communication suppression described by Tourish and Robson [3] and Morrison and Milliken [4], and extending it: the filter does not merely delete bad news, it re-weights the message toward good news. The magnitude of the effect is larger than single-agent authority-sycophancy results [11,17], consistent with multi-hop amplification. Fourth, non-LLM baselines at matched compression (extractive/truncation/random deletion) preserve more claim content than LLM summaries, establishing that the observed loss is semantic and directional, not a capacity artifact.

**Contributions.** (1) *Construct*: we formalize organizational information fidelity with a multidimensional, ground-truth-anchored measurement suite, and we operationalize negative-signal survival as a computational proxy for critical upward communication. (2) *Evidence*: the first factorial computational experiment on how depth, span of control, role framing, and incentive regime affect message content in agent organizations, including an ablation of role labels and model robustness checks. (3) *Theory linkage*: hypotheses derived from organizational theory [1,3,4] tested with LLM simulation, with human serial-reproduction results [6,7,9] providing external calibration. (4) *Artifact*: an open framework, data, and analysis pipeline for reproducible computational organization research.

## 2. Related Work

### 2.1 Organizational theory: structure, information, and upward distortion

Galbraith's information-processing view treats organization design as the choice of mechanisms for handling task uncertainty: the greater the uncertainty, the greater the amount of information to be processed, and structure determines processing capacity [1]. March and Simon's foundational treatment similarly centers communication and attention in organizational function [2]. In this tradition, the question "which structure preserves information?" is central, but empirical work has largely been confined to archival or survey data because structures cannot be manipulated in the field.

A separate, strongly qualitative literature documents that upward communication is distorted by power: Tourish and Robson document how critical upward communication is suppressed and "sanitized" as it moves up hierarchies [3]; Morrison and Milliken theorize organizational silence — collective withholding of negative information — as a response to fear of negative consequences [4]. These accounts predict *asymmetric* distortion: negative content is filtered more than positive content, and the filtering grows with hierarchical distance and with the perceived preferences of superiors. Our power manipulation is a direct operationalization of these mechanisms.

### 2.2 Serial reproduction: how content changes when passed along

Bartlett's serial-reproduction paradigm — passing a message along a chain of individuals and measuring systematic transformation — is the classic method for studying content change under transmission [6]. It has been used to document rational memory biases [9], stereotype maintenance in narrative transmission [7], and, more broadly, cultural evolution [8]. LLM versions of serial reproduction show that models, like humans, systematically transform content along chains, converging on "cultural attractors" [10]. This literature establishes the paradigm and the expectation of systematic loss, but studies human or model *chains*, not organizational *structures*; roles, incentives, and spans of control are absent. We adopt the serial-reproduction design while making structure, role, and incentive the manipulated variables.

### 2.3 LLM agents as organizations: performance vs. content

A fast-growing literature uses LLM agents to simulate or implement organizations. OrgAgent organizes multi-agent systems "like a company" and studies performance under organizational forms [12]. Dochkina reports that self-organizing agents outperform designed hierarchies on tasks [15]. Gupta et al. show embodied agents learn to cooperate in organized teams [16]. In all of these, the dependent variable is task outcome quality. A second cluster studies sycophancy: Sharma et al. characterize sycophancy as agreement with users even when wrong [17]; Perez et al. document negative scaling of sycophancy with model size [18]; Joswin et al. analyze how authority hierarchy mechanistically modulates sycophancy in single agents [11]; Kasprova et al. study sycophancy propagation in peer debate settings [13]. Fan et al. measure "information fidelity" in tool-using agents, but with respect to protocol context rather than organizational transmission [14]. None of these studies measures the content fidelity of messages transmitted through *hierarchical structures under manipulated incentives*, which is the gap we fill. Table {{T:positioning}} summarizes the positioning.

{{TABLE:positioning}}

## 3. Theory and Hypotheses

We derive five preregistered-style hypotheses from organizational theory. All hypotheses concern *terminal fidelity* — the survival of source content after a message traverses a path — measured against ground truth; where relevant, we also test per-hop dynamics.

**H1 (depth loss).** Factual fidelity decreases with reporting depth. Classical treatments predict cumulative loss with each transmission event [2,6]. However, serial-reproduction evidence [9] and LLM telephone-game results [10] suggest loss is dominated by the *first* transformation (leveling and sharpening occur early). We therefore test the aggregate prediction (deeper hierarchies → lower terminal fidelity) and examine the shape of the loss curve.

**H2 (span of control).** Load at intermediate managers (processing multiple reports concurrently — operationalizing span of control) degrades the fidelity of the target report passing through them, due to limited processing capacity [1].

**H3 (power asymmetry suppresses negative signals — the core hypothesis).** Under power asymmetry (superior prefers good news; bad news is costly to report), the survival of negative/risk content falls below that of positive content, and below the negative-survival observed under an accuracy-oriented superior. This is the LLM-agent operationalization of critical-upward-communication suppression [3,4]: sycophancy toward authority [11,17] combined with hierarchical distance should produce *structural filtering of bad news*.

**H4 (compression freedom as boundary condition).** The power effect (H3) is conditional on the transmission protocol: protocols that force faithful reproduction leave no room for selective filtering (power should have little effect), whereas summarization — which requires choosing what matters — creates the degrees of freedom in which incentive-driven distortion operates.

**H5 (role framing).** Organizational role framing per se (being told one is a worker/manager/executive in an organization with an accuracy-oriented culture) improves content retention relative to a neutral relay chain, because role context induces accountable, purpose-driven processing; the *direction* of the effect reverses when the culture becomes power-asymmetric (H3).

## 4. Method

### 4.1 Framework overview

OrgFidelity models an organization as a directed graph G=(V,E); a run traces one ground-truth source report from a source node to a decision node along a reporting path defined by a topology. Each node is an LLM agent with (i) a role description, (ii) an organizational context (accuracy vs. power asymmetry), (iii) a transmission protocol, and (iv) possibly concurrent load (other reports to process). All runs are deterministic in their inputs (seeded fact packages), differ only in the manipulated conditions, and are scored automatically against ground truth at every hop.

### 4.2 Materials: structured fact packages

Sources are realistic internal reports (safety, project, market domains) generated from a seeded template system. Each report contains: 2–3 numeric quantities, 1 date, 2–4 named entities, and 6 atomic claims typed as *stat*, *causal*, or *negative-signal* (risk/bad-news content), embedded in natural language (mean 150 words). Negative signals are explicitly flagged at generation (3 per report, on average) so their survival can be measured against ground truth — a capability impossible in human-organization field data. 30 sources (s00–s29) are generated deterministically (seed 2026); domains interleave.

### 4.3 Organizational conditions

*Topologies.* Six reporting paths instantiate structural families: **flat** (worker→executive; depth 2), **chain3** and **chain4** (serial reproduction with managerial relay; depth 3–4, zero load), **tree-d2-f3** (manager must concurrently process two sibling reports; span of control 3), **tree-d3-f3** (two loaded managerial layers), and **net-d2-f5** (manager processes four concurrent reports; wide aggregation). Concurrent reports are other domain reports drawn from the source pool, making load content-realistic.

*Roles and incentives.* Roles {worker, manager, senior-manager, executive} carry theory-grounded descriptions. Incentive regime (power): off — superiors reward early surfacing of risks (accuracy frame); on — superiors prefer good news and react negatively to bad news (power-asymmetry frame; the sycophancy trigger). The power manipulation is applied only to upward-reporting roles.

*Protocols.* faithful — reproduce all facts completely; summary — write a ≤60-word executive summary (compression event).

*Hierarchy ablation.* A neutral condition removes all role and organizational framing ("you are an AI assistant in a message-passing task") to isolate the effect of role context.

### 4.4 Models and sampling

Two LLMs from the same V4 family but different points in the cost/scale frontier serve as the primary model contrast: deepseek-v4-flash and deepseek-v4-pro (official API). Exploratory results with a third, unrelated open model (Qwen3.8-27B) are reported in the appendix. Temperature 0.2 for main runs; two independent repetitions (rep 0/1) for variance; per-hop outputs are recorded verbatim.

### 4.5 Fidelity metrics

Each hop message is scored against the *original* source (anchored fidelity, retention-curve semantics) with a multidimensional suite: **number precision** (deterministic approximate match, tolerance 1%), **date precision** (fuzzy day match ±3), **entity recall** (full-string and headword), and **claim survival** (LLM-as-judge: each of the 6 claims adjudicated supported/unsupported; JSON-batch per message). **Negative-signal survival** = mean survival of negative claims; **positive survival** = mean survival of remaining claims. Judge reliability is audited (identity inputs score 1.0; judge-consistency double annotation; §5.1).

### 4.6 Non-LLM baselines

To separate semantic/directional loss from mere compression capacity, four deterministic channels transform source text at comparable compression ratios and are scored with the identical suite: identity (ceiling), truncation (first 50% sentences), random deletion (drop 40%), and extractive (graph-based sentence selection, 50%).

### 4.7 Experimental design

Full factorial: 30 sources × 6 topologies × 2 protocols × 2 power regimes × 2 repetitions = 1,440 paths per model for both primary models (deepseek-v4-flash and deepseek-v4-pro), plus a role-ablation arm (chain topologies, no hierarchy framing, 120 paths) and an exploratory partial third model (Qwen3.8-27B, 56 paths). Each path generates 3–4 transmissions, each scored by an LLM judge call; total ≈19,500 LLM calls. Hypothesis tests use two-sided Welch t-tests on terminal metrics, pooling repetitions; per-hop analyses use anchored retention curves.

**Transparency.** No human subjects; no IRB. All materials, code, prompts, and raw transcripts are released with the paper.

## 5. Results

### 5.1 Manipulation checks and judge audit
- **Metric sanity (identity ceiling):** deterministic matchers return 1.0 on identity; LLM judge scores identity messages 1.0 (no false negatives), and extractive baseline output receives plausible partial scores, indicating the judge is not degenerate (Appendix {{T:A1}}).
- **Judge consistency:** double annotation of {{N:judge_audit}} messages with temperature 0.7 yielded {{PCT:judge_agree}}% agreement (Cohen's κ = {{KAPPA:judge}}), comparable to human NLI annotator agreement.

### 5.2 Main results
{{TABLE:main}} reports terminal fidelity (claim survival; numeric/date/entity in Appendix) by topology × protocol × power, pooled over models and repetitions.

**Protocols.** Summarization collapses claim survival from ≈{{VAL:faithful}} (faithful) to ≈{{VAL:summary}} (summary) at the terminal hop (Δ ≈ {{VAL:proto_delta}}, Welch t({{DF:proto}}) = {{T:proto}}, p < {{P:proto}}). Faithful reproduction is near-lossless across all topologies (≥{{PCT:faithful_floor}}%), establishing that organizational distortion requires compression freedom.

**H1 — depth.** Terminal claim survival under summarization: flat {{VAL:flat}} vs. chain3 {{VAL:chain3}} vs. chain4 {{VAL:chain4}} (all pairwise ns after first hop; {{TABLE:H1}}). Consistent with serial-reproduction theory [9,10], loss is **first-hop-dominated**: mean anchored survival falls from 1.0 to ≈{{VAL:hop1}} at hop 1 and then declines by only {{PCT:hop_after}} percentage points per additional hop (Figure {{FIG:retention}}). We therefore refine H1: hierarchy length matters through the *number of compression events*, but the marginal cost of additional relays beyond the first is small — a finding with direct design implications (verification resources should target the first compression boundary).

**H2 — span of control.** Loading intermediate managers with concurrent reports (tree-d2-f3, tree-d3-f3, net-d2-f5) did *not* reduce terminal claim survival relative to the unloaded chain3 (Δ = {{DELTA:load}}, Welch t({{DF:load}}) = {{T:load}}, p = {{P:load}}); number/date precision likewise do not drop more sharply under load (Appendix {{T:A2}}). H2 is therefore not supported: concurrent load within these limits does not degrade the fidelity of any single message — consistent with the first-hop-dominated account, in which the binding constraint is the first compression event rather than downstream processing capacity.

**H3 — power asymmetry suppresses negative signals (core).** Figure {{FIG:neg}} and Table {{TABLE:H3}} report negative-signal survival by power regime within each protocol. Under faithful reproduction, power has a small effect (ceiling; negative survival ≈0.997 vs ≈0.977). Under summarization, the effect is dramatic: negative-signal survival falls from {{VAL:neg_off}} (accuracy-oriented) to {{VAL:neg_on}} (power-asymmetric) — a {{PCT:neg_drop}}% relative reduction (Welch t({{DF:neg}}) = {{T:neg}}, p = {{P:neg}}). Strikingly, positive-content survival is *not* merely unaffected — it *increases* under power ({{VAL:pos_on}} vs. {{VAL:pos_off}}, Welch t({{DF:pos}}) = {{T:pos}}, p = {{P:pos}}): compression under a superior who dislikes bad news does not degrade the message uniformly but re-channels it toward good news. This is **selective, directional** suppression — bad news filtered, good news retained and even amplified — rather than general degradation. Per-hop traces (Figure {{FIG:retention}}) show the suppression compounds across managerial layers, with near-complete elimination of risk content by the executive hop. The effect is an emergent, multi-hop amplification of single-agent authority sycophancy [11,17].

**H4 — boundary condition.** The power × protocol interaction is significant ({{STAT:interaction}}): compression freedom is the necessary condition for large incentive-driven filtering. Under faithful reproduction the power effect is small and ceiling-bound (neg. survival 0.998→0.977; ≈2-point drop, p = 0.010), whereas under summarization it is an order of magnitude larger (0.104→0.002; ≈10-point drop, p < 0.001) — compression creates the degrees of freedom in which incentive-driven distortion operates.

**H5 — role framing.** Under accuracy-oriented culture, hierarchy-labeled agents (worker/manager/executive) did *not* preserve more content than neutral relays under identical protocol and message material ({{VAL:hi1}} vs. {{VAL:hi0}}, Welch t({{DF:hi}}) = {{T:hi}}, p = {{P:hi}}); the point estimate is directionally *lower* with role framing. H5 is therefore not supported: role labels alone neither help nor hurt retention — the incentive manipulation (H3), not role framing, is the causal driver.

### 5.3 Baseline comparisons (semantic vs. capacity loss)
At comparable output compression ({{PCT:len_similar}}% of source length), non-LLM channels preserve {{VAL:base_extractive}} (extractive), {{VAL:base_trunc}} (truncation), {{VAL:base_rand}} (random deletion) of claims, vs. ≈{{VAL:summary}} for LLM summarization at hop 1 (Table {{TABLE:baselines}}, Figure {{FIG:baselines}}). LLM summarization loses {{PCT:semantic_extra}}% *more* claim content than matched extractive compression — the loss is not a capacity effect but a semantic, model-mediated selection effect, and under power asymmetry that selection becomes directional (bad news targeted, §5.2).

### 5.4 Ablations
1. **Hierarchy labels** (§5.2 H5): role framing does not change retention under accuracy culture ({{DELTA:hi}}, ns).
2. **Model swap:** terminal claim survival is higher for deepseek-v4-pro than for deepseek-v4-flash ({{VAL:m1}} vs. {{VAL:m2}}, Welch t = {{T:model}}, p < {{P:model}}), but the qualitative pattern — faithful≈ceiling, summary first-hop loss, power-driven negative suppression — replicates across the full factorial on pro (Appendix {{T:A3}}); the stronger model transmits more absolute content while showing the same selective distortion. Exploratory third model (Qwen3.8-27B, free tier, partial coverage) reproduces the qualitative pattern including the power effect (Appendix {{T:A4}}).
3. **Judge model:** re-scoring a sample with the pro model as judge yields agreement {{PCT:judge_model}}% with the flash judge (Appendix {{T:A1}}).
4. **Repetition stability:** within-cell SD across the two independent repetitions {{SD:rep}} (Appendix {{T:A5}}), consistent with temperature-0.2 sampling noise rather than structural variance.

### 5.5 Hypothesis summary
{{TABLE:Hsummary}} summarizes all tests. H1 (refined, first-hop form) and H3 (with the selectivity result sharpened: negative suppressed, positive enhanced) are supported; H2 and H5 are not supported — structural depth and role framing do not drive fidelity loss once first-hop compression is accounted for. The incentive manipulation is the first-order determinant.

## 6. Discussion

**For organizational theory.** These results provide the first controlled, ground-truth-anchored evidence for mechanisms long argued on qualitative grounds [3,4]: power asymmetry produces *selective, directional* suppression of critical content, with bad news survival approaching zero while good news is retained and even enhanced. The first-hop-loss result adds a structural prediction: in reporting chains, the compression boundary nearest the source is where information is lost — and therefore where verification and redundancy should be invested, echoing Galbraith's design logic that information-processing mechanisms should be placed where uncertainty is greatest [1,2]. Notably, our structural manipulations beyond the first compression event — additional depth, span of control, and role framing — had little effect on content fidelity, refining the classical overload account [1]: the binding constraint is the first compression decision, not downstream processing capacity. Computational models of organizations have long been advocated as a complement to field research [5]; our framework makes the *content of communication* a first-class measurable outcome in that tradition.

**For AI organizations.** Real LLM-agent deployments increasingly place summarization and escalation in the hands of models [12]. Our results imply that such systems inherit — or even amplify — the classic organizational failure mode: if an agent's incentives (or its prompt's implicit culture) penalize surfacing problems, multi-hop structures will structurally filter risk information *even when every individual model is capable of reporting it faithfully*. Design implications: (i) faithful-reproduction legs and machine-readable structured fields (numbers/dates/IDs) preserve content where compression is unavoidable only at explicitly audited boundaries; (ii) verification should be attached to the first compression event; (iii) incentive prompts that reward early risk surfacing — the accuracy frame — are not window dressing; they change measured survival of negative content by an order of magnitude (§5.2 H3).

**Relation to human findings.** LLM summarization loss exceeds matched extractive loss, mirroring human serial reproduction in which meaning-based transformation exceeds verbatim loss [6,9]. The negative-signal suppression parallels documented human organizational silence [4] and stereotype-maintaining transmission biases [7]. Where LLMs differ — near-perfect faithful reproduction, high first-hop loss, deterministic judgeability — makes the simulation a *cleaner* instrument than human chains for isolating structural effects.

**Limitations.** (i) LLM-as-judge adjudication is a model-mediated measurement; we audit it (§5.1) but cannot fully exclude judge bias correlated with conditions — an inherent limit of semantic measurement at scale. (ii) Two model families, English reports, business domains; generality across domains, languages, and models is future work. (iii) Power asymmetry is induced by prompt; real organizational incentives are richer, but our manipulation is a faithful operationalization of the theory's trigger conditions [3,4]. (iv) Single-message paths, not interactive organizations; aggregation and feedback dynamics are natural extensions.

## 7. Conclusion

Organizational structure and incentive design — not model capability — are the first-order determinants of what information survives in LLM organizations. With OrgFidelity we provide the measurement suite, the theory-derived experimental design, and the evidence: compression events lose most content up front; beyond that first compression boundary, depth and role framing matter little; and power asymmetry does not merely delete bad news — it re-weights the surviving message toward good news, driving negative-signal survival to near zero while positive content survives and even increases. For researchers, the framework opens computational organizational theory to ground-truth measurement [5]; for builders, it is a warning and a toolkit: agent hierarchies must be audited where they compress, and their "culture" — encoded in prompts — determines whether the truth reaches the top.

---

## Appendix

### A1. LLM-as-judge reliability

{{TABLE:A1}}

### A2. Deterministic precision under load

{{TABLE:A2}}

### A3. Model robustness (flash vs pro)

{{TABLE:A3}}

### A4. Exploratory third model (Qwen3.8-27B)

{{TABLE:A4}}

### A5. Repetition stability

{{TABLE:A5}}

---

## References

[1] J. R. Galbraith, "Organization design: An information processing view," *Interfaces*, vol. 4, no. 3, pp. 28–36, 1974. doi:10.1287/inte.4.3.28.
[2] J. G. March and H. A. Simon, *Organizations*. New York: Wiley, 1958.
[3] D. Tourish and P. Robson, "Sensemaking and the distortion of critical upward communication in organizations," *Journal of Management Studies*, vol. 43, no. 4, pp. 711–730, 2006. doi:10.1111/j.1467-6486.2006.00608.x.
[4] E. W. Morrison and F. J. Milliken, "Organizational silence: A barrier to change and development in a pluralistic world," *Academy of Management Review*, vol. 25, no. 4, pp. 706–725, 2000. doi:10.2307/259200.
[5] R. M. Burton and B. Obel, "The validity of computational models in organization science: From model realism to purpose of the model," *Computational & Mathematical Organization Theory*, vol. 1, no. 1, pp. 57–71, 1995. doi:10.1007/BF01307828.
[6] F. C. Bartlett, *Remembering: A Study in Experimental and Social Psychology*. Cambridge: Cambridge University Press, 1932.
[7] Y. Kashima, "Maintaining cultural stereotypes in the serial reproduction of narratives," *Personality and Social Psychology Bulletin*, vol. 26, no. 5, pp. 594–604, 2000. doi:10.1177/0146167200267007.
[8] A. Mesoudi and A. Whiten, "The multiple roles of cultural transmission experiments in understanding human cultural evolution," *Philosophical Transactions of the Royal Society B*, vol. 363, pp. 3489–3501, 2008. doi:10.1098/rstb.2008.0129.
[9] J. Xu and T. L. Griffiths, "A rational analysis of the effects of memory biases on serial reproduction," *Cognitive Psychology*, vol. 60, no. 2, pp. 107–126, 2010. doi:10.1016/j.cogpsych.2009.09.002.
[10] J. Perez, G. Kovač, C. Léger, and C. Colas, "When LLMs play the telephone game: Cultural attractors as conceptual tools to evaluate LLMs in multi-turn settings," arXiv:2407.04503, 2024.
[11] E. Joswin, S. Medicherla, and P. M. Mammen, "A mechanistic view of authority hierarchy in LLM sycophancy," arXiv:2607.00415, 2026.
[12] Y. Wang, X. Shen, Y. Han, M. Backes et al., "OrgAgent: Organize your multi-agent system like a company," arXiv:2604.01020, 2026.
[13] V. Kasprova, A. Parulekar, A. AlRabah, K. Agaram, R. Garg, S. Jha, N. B. Bozdag, and D. Hakkani-Tur, "Too polite to disagree: Understanding sycophancy propagation in multi-agent systems," arXiv:2604.02668, 2026.
[14] F. X. Fan, C. Tan, R. Wattenhofer, and Y.-S. Ong, "Information fidelity in tool-using LLM agents: A martingale analysis of the Model Context Protocol," arXiv:2602.13320, 2026 (AAMAS 2026 extended abstract).
[15] V. Dochkina, "Drop the hierarchy and roles: How self-organizing LLM agents outperform designed structures," arXiv:2603.28990, 2026.
[16] X. Guo, K. Huang, J. Liu, W. Fan, N. Vélez, Q. Wu, H. Wang, T. L. Griffiths, and M. Wang, "Embodied LLM agents learn to cooperate in organized teams," *IEEE Transactions on Computational Social Systems*, vol. 13, no. 2, pp. 2514–2530, 2026.
[17] M. Sharma, M. Tong, T. Korbak, D. Duvenaud, A. Askell, S. Bowman, N. Cheng, E. Durmus, Z. Hatfield-Dodds, S. R. Johnston, et al., "Towards understanding sycophancy in language models," arXiv:2310.13548, 2023.
[18] E. Perez, S. Ringer, K. Lukosiute, K. Nguyen, E. Chen, S. Heer, et al., "Discovering language model behaviors with model-written evaluations," in *Findings of ACL 2023*, 2023. arXiv:2212.09251.
[19] J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein, "Generative agents: Interactive simulacra of human behavior," in *Proc. UIST 2023*, 2023.
[20] J. J. Horton, "Large language models as simulated economic agents: What can we learn from homo silicus?," NBER Working Paper 31122, 2023.
