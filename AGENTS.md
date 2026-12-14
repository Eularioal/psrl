# Project Contract

## Experiment memory entry

Before a new experiment, an interrupted run continuation, or a repaired retry, read [the launch failure review and preflight requirements](docs/psrl/psrl-run-guide/02-集群预检_依赖地址与GPU资源核验.md#171-近期连续失败暴露的启动检查缺口). Check the generated command and batching contract on the execution host. Record concrete preflight results separately from reading the guide. Related evidence already verified in the current task may be reused within its stated scope.


## Science scheduling comparisons

RLinf and DynaRL are the external baselines. Episode, Command and full Env are our methods. Treat Command as the static ablation of cross-role scheduling. Prioritize algorithms under sustained GPU queues. Retain a small low-pressure control for overhead. Report measured pressure on the static reference, including whether the pressure is simulated, separately from throughput.

## Author baseline identity and comparison gate

Prioritize distinct workload mixes, heterogeneity and resource-pressure scenarios in the current scheduling study. Continue healthy prepared method queues automatically. Do not schedule random-seed-only repetitions in this phase. Preserve independent profiling, the five matched methods, bounded short validation and per-scenario resource fairness. Repetition statistics remain a separately scheduled later task.

Use the pinned authors public implementation directly when available. Preserve and report author-owned defects, inefficiencies and unsupported cases. Do not tune, repair or enhance an author baseline and present it as the released method. Optimize our own method. Trace local adapter defects separately from author defects, retain the already authorized common correctness guards, and disclose unavoidable interface or platform adaptations individually. Unchanged policy-directory hashes do not establish that the whole author framework is unmodified. Record original failure evidence and supported scope when an author defect prevents execution.

For RLinf/DynaRL comparisons, prefer the authors' executable released scheduling implementation at a pinned commit. Preserve its resource decisions, migration, and supported resizing. A common execution backend is allowed and preferred for scheduler comparisons. Its adapter must preserve the author's supported resource choices and transitions, including temporal placement, migration, and actor resizing. Task/backend bridges and correctness fixes must be disclosed separately. Judge fairness within the declared comparison scenario. Missing multi-node or larger-model coverage is a scope limit, not evidence of an unfair current comparison. Embodied simulation scheduling is outside the current Science command workload. Do not present that unrelated path as a missing baseline capability for this comparison or require its implementation before proceeding. Audit workload semantics, resource budgets, executable policy actions, and adapter-induced delays separately. Require source hashes, active configuration, and execution evidence before calling a run an author implementation. File presence or framework use alone is insufficient.

The local `rlinf_fixed_workflow` equal-card cycle policy and `dynarl_rollout` reconstruction are adaptation ablations. They are not the two papers' original implementations. RLinf's official documentation identifies its dynamic scheduling feature with DynaRL. Historical `rlinf_dynamic` names are retained in raw artifacts, with this identity explained in reports. An unimplemented public interface establishes a limitation of that checked release, not invalidity of the paper. Do not fill an unspecified policy with a local choice and present its performance as the original baseline. See the research report's [author baseline audit](docs/env-worker-deep-dive/milestones/05-调度研究_研究全景与证据详解.md#作者开源基线与本地重建的边界).

Treat the current validated author-policy comparisons as paper foundation experiments. Preserve frozen source, author provenance, configurations, seeds, node identity, raw timings, completed workload, failures and physical cleanup receipts. Keep historical local reconstructions as separate ablations. Report within-scenario, within-length, same-node comparisons and disclose common backend engineering. Pending work contributes progress only, not full-job speedups. Record repetitions explicitly and add uncertainty estimates when repeated measurements are available. Changes to policy or execution conditions require separately identified results, not replacement of old snapshots.

## ALWAYS

- Apply first-principles thinking. Do not assume that I always have a clear understanding of what I want or how to achieve it. Stay cautious and start from the fundamental needs and problem. If the motivation or objective is unclear, pause and discuss it with me. 
- When running scripts or inspecting the environment, please activate the conda environment by executing `source /apdcephfs_zwfy10/share_303541817/lhy/env/psrl.sh`. All dependencies and packages are installed within this environment.
- Make architectural decisions for the long term. Do not accept a stopgap that only works for now and is meant to be replaced later.
- Do not preserve backward compatibility. Remove obsolete paths instead of adding compatibility layers, fallbacks, or migrations.
- Keep components modular and concerns clearly separated.
- Prefer established, well-maintained libraries when they reduce overall complexity or improve reliability. Do not reimplement common functionality without a clear reason.

## Coding Guidelines

Three reference files live under `.claude/`:

- **`.claude/coding-style.md`** — formatting rules, naming conventions, docstrings, logging, and annotation markers. Ordered by risk (silent-bug rules first).
- **`.claude/codebase-map.md`** — system architecture, directory tree, configuration hierarchy, quick-lookup indices, and import dependency graphs.
- **`.claude/readme-style.md`** — what belongs in a README and what does not. Read it before writing or editing any user-facing `.md`.

Claude must read and apply these guides when writing or modifying code.

## Documentation

- Chapter figures must answer the section’s main questions through a readable scenario, state changes and causal evidence. Agree on the questions before drawing, organize dense material into a clear reading order, and inspect at the actual document width. Image presence alone is not a quality check.

- Follow the parent workspace `AGENTS.md` for audience, explanation depth, visual explanations, rendered figure checks, experiment evidence, documentation updates and link checks. Keep these shared rules there rather than duplicating them here.
- Every maintained document under `docs/`, including READMEs and short references, must embed a relevant explanatory color figure. Follow the parent rules for meaningful diagrams, sources, rendered inspection and the figure coverage check.
- Maintain documentation in this repository's `docs/`, merge into existing topics, and update the relevant indexes and relative links.
- Assume familiarity with machine learning, LLMs and agents, but less experience with computer systems. Explain the system mechanisms needed to follow the project, keep the main explanation self-contained, and offer optional topic links or follow-up questions for deeper learning.
- Choose structure by purpose: operational READMEs focus on running the project, tutorials explain mechanisms with examples, and experiment reports lead with the question, results and their explanation. Preserve experimental conditions and evidence in the report or linked evidence files.
- Keep closely related explanations together. Use headings to navigate a long topic, merge fragments that readers need together, and split only for distinct reading tasks rather than a line-count limit.
- Use `.claude/readme-style.md` for operational READMEs. Its short-format rules do not replace the explanation required in tutorials or experiment reports.
- Published documentation uses repository-relative paths or explicit placeholders. Keep real hostnames, cluster IPs and internal mirrors out of published examples. Reproduction commands must state their prerequisites.

## Compact Instructions

When compressing, preserve in priority order:

1. Architecture decisions (NEVER summarize)
2. Modified files and their key changes
3. Current verification status (pass/fail)
4. Open TODOs and rollback notes
5. Tool outputs (can delete, keep pass/fail only)
