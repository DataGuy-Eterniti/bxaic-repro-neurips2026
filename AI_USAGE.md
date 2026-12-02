# AI usage statement

AI systems were used as research tools in this project. They are not authors or contributors: no AI
contributor account, co-author trailer or AI-attributed commit exists in this repository. The human author is
responsible for the content and for checking it.

## Lor (Mirendil), an AI research agent

Lor carried out the hands-on work under the author's phase-by-phase authorization and constraints:

- read the paper (arXiv:2505.22252v2), the upstream repository and the hackathon claim record;
- built the CPU environment and wrote the compatibility patch, run scripts, aggregation, sensitivity and
  plotting scripts in this repository;
- executed every experiment reported here (35 gradient-explainer cells, the PGMExplainer benchmark and full run)
  on one CPU sandbox, and recorded logs, timings and checksums;
- drafted the reports, README, figure captions and this statement.

What Lor did not do: it did not train or fine-tune any model, did not generate, impute or adjust any scientific
value (every number comes from the authors' checkpoints and evaluation script, or is quoted from the paper), did
not tune settings to match published scores, and did not publish, push or contact anyone.

## ChatGPT (OpenAI)

ChatGPT was used for research planning, experimental design,
phase-by-phase authorization prompts, scientific interpretation,
methodological critique, resource management, repository integration
and supporting PowerShell scripts.

## Hugging Face ML Intern

ML Intern was used for preliminary paper investigation and
research workflow exploration. No paid experimental jobs were
launched during that preliminary session.

## Other coding agents

Codex, Cline and Antigravity were not used for this project.

## Verification

Results can be checked without trusting any AI system: `scripts/fetch_artifacts.sh` and `scripts/run_all.sh`
are intended to regenerate the results from the pinned upstream artifacts, and `manifests/` lists SHA-256 checksums of inputs and
outputs. Deterministic explainers (the five gradient methods) should reproduce to floating-point precision on
the same software versions; PGMExplainer is stochastic and reproduces only statistically.
