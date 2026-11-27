# NeuralForge Powered by ForgeAI

Design. Simulate. Validate. Deploy.

Phase 1 provides configuration, schemas, file storage, logging, a tool
registry, a local Ollama client, and a command-line interface. Phase 2 adds
document extraction, source-linked evidence, BGE embeddings, and hybrid
retrieval. Phase 3 adds document-aware intake, capability groundability
assessment, and a validated declarative agent blueprint. Phase 4 adds a
generic runtime for executing those definitions with retrieval-grounded
answers, validated citations, and permissioned tools. Phase 5 adds a
document-grounded evaluation laboratory and evidence-aware judge. Release
decisions and self-healing optimization are not part of these phases.

The folders under `app/` match the rest of the OceanAI assignment so later
phases can be added without moving this code:

| Work | Package | Capability |
| --- | --- | --- |
| Load source material | `app/ingestion` | Stable document IDs, text extraction, Evidence DNA |
| Find relevant passages | `app/retrieval` | BGE embeddings, FAISS, BM25, reciprocal-rank fusion |
| Record what to build | `app/schemas` | `AgentRequirement` |
| Check that the request is supportable | `app/schemas` | `GroundabilityReport` |
| Draft the agent | `app/generation` | `OllamaModelClient`, `AgentDefinition` |
| Assemble a runnable agent | `app/factory` | `AgentDefinition`, `ToolRegistry` |
| Call tools | `app/tools` | `Tool`, `ToolRegistry` |
| Run the agent | `app/runner` | generic grounded runtime, model client, permissioned registry |
| Judge real runs | `app/evaluation` | grounded case generation, execution, semantic judge, scorecard |
| Change the agent from real results | `app/optimization` | `OptimizationRecord` |
| Summarize artifacts | `app/reporting` | storage |
| Dashboard | `app/ui` | not started |

Legacy `EvaluationResult` records retain their optional, unset judgment fields.
Phase 5 scorecards are populated only by actual runtime executions and
structured judgments; failed, errored, and unexecuted cases remain distinct.

## What you need installed

- Python 3.10 or newer
- [Ollama](https://ollama.com/) running locally
- The model `qwen2.5:3b` (`ollama pull qwen2.5:3b`)
- PyMuPDF, pandas, python-docx, sentence-transformers, faiss-cpu, and rank-bm25

This project already has a virtual environment at `.venv` with
`langchain-ollama` installed. Use that environment.

## Setup

From PowerShell, in `D:\\ForgeAI`:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

`.env` is optional. If you skip it, ForgeAI uses `qwen2.5:3b` at
`http://127.0.0.1:11434`.

To point at another model you have already pulled, change one line in `.env`:

```text
FORGEAI_MODEL=qwen2.5:3b
```

## Commands

Show the configuration Python will actually use:

```powershell
python -m app config
```

Ask Ollama whether that model is installed. Ollama must be running.
This command does not generate text.

```powershell
python -m app check
```

List registered tools. Phase 1 registers none, so this prints a short notice:

```powershell
python -m app tools
```

### Document intelligence and retrieval

Inspect supported and unsupported files in an unfamiliar folder:

```powershell
python -m app inspect --input-dir "D:\data\documents"
```

Ingest PDF, CSV, DOCX, TXT, and Markdown files recursively and create a
source-linked Evidence Passport bundle:

```powershell
python -m app ingest --input-dir "D:\data\documents" --output-dir "artifacts\ingestion"
```

The bundle includes `document_manifest.json`, `evidence_passport.json`,
`ingestion_report.json`, `retrieval_config.json`, and the reusable
`ingestion_data.json`. Extraction errors, scanned/empty PDF pages, unsupported
formats, and unavailable original paths are recorded rather than replaced
with guessed text.

Build the FAISS semantic and BM25 lexical indexes (first use loads the
configured BGE model):

```powershell
python -m app index --ingestion-dir "artifacts\ingestion" --index-dir "artifacts\ingestion"
```

Search the persisted index and print source references, passage text, both
retrieval ranks, and the fusion score:

```powershell
python -m app search --index-dir "artifacts\ingestion" --query "What is the inspection interval?"
```

Re-export Evidence Passport JSON from a saved ingestion bundle:

```powershell
python -m app export --ingestion-dir "artifacts\ingestion" --output-dir "artifacts\passport"
```

Retrieval defaults can be tuned through environment variables:
`FORGEAI_EMBEDDING_MODEL` (`BAAI/bge-small-en-v1.5`),
`FORGEAI_CHUNK_SIZE` (700), `FORGEAI_CHUNK_OVERLAP` (120),
`FORGEAI_RETRIEVAL_TOP_K` (5), `FORGEAI_RETRIEVAL_RRF_K` (60),
`FORGEAI_SEMANTIC_WEIGHT` (1.0), and `FORGEAI_BM25_WEIGHT` (1.0).
CSV records are kept intact even when a row exceeds the chunk-size setting.

Retrieval ranks indicate similarity and lexical relevance only. A citation
does not establish that a passage semantically supports a factual claim;
downstream groundability and evaluation must make that assessment.

### Intake and blueprint generation

Create a declarative blueprint from a short brief and an unfamiliar document
folder. Interactive mode asks at most five relevant clarification questions:

```powershell
python -m app blueprint --brief "Build an assistant that answers maintenance questions from these notes." --input-dir "D:\data\documents" --mode interactive --output-dir "artifacts\blueprint"
```

Unattended mode never asks for input; it uses documented conservative defaults
when the brief and sources do not resolve a required field. A brief may also be
read from a UTF-8 file:

```powershell
python -m app blueprint --brief-file "D:\data\agent-brief.txt" --input-dir "D:\data\documents" --mode unattended --output-dir "artifacts\blueprint"
```

The workflow extracts documents and builds hybrid indexes before the intake
interview. It verifies source references against the Evidence Passport, then
classifies every requested capability as supported, partially supported, or
unsupported before constructing the blueprint. Unsupported capabilities stay
visible in the requirements and blueprint; they are not promoted to supported
topics. The generated system prompt requires direct evidence support, valid
citations, refusals for unsupported claims, conflict handling, scope limits,
and approved-tool use.

The output directory contains `original_brief.txt`,
`clarification_history.json`, `requirements.json`,
`groundability_matrix.json`, `blueprint_validation.json`,
`generation_log.json`, and (only when validation passes)
`agent_definition.yaml`. The `evidence\` subdirectory contains reusable
Evidence Passport artifacts and the persisted FAISS/BM25 index. A validation
failure is reported and does not produce an agent-definition file.

Inspect the machine-readable requirements and capability matrix:

```powershell
python -m app requirements --artifact-dir "artifacts\blueprint"
python -m app groundability --artifact-dir "artifacts\blueprint"
```

Export a validated agent definition to another directory:

```powershell
python -m app agent-export --artifact-dir "artifacts\blueprint" --output-dir "artifacts\agent-export"
```

Phase 3 selects only brief-justified tools from its separate registry:
`csv_lookup`, `calculator`, `current_date`, and the keyless Open-Meteo
weather API. Open-Meteo requires internet access at execution time. The
Phase 1 `tools` command remains unchanged and continues to show its empty
foundation registry; the Phase 3 tools are available through the blueprint
and generated-agent runtime registries.

### Executing generated agents

The runtime loads a complete blueprint artifact directory. It requires the
agent definition, requirements, Evidence Passport, ingestion bundle, original
source files, and persisted FAISS/BM25 index to remain available together.
Exporting only `agent_definition.yaml` is not a self-contained runnable
bundle. The runtime verifies source hashes and manifest/index consistency
before answering.

Run one question against a generated agent. This calls the configured local
Ollama model and saves its response and execution metadata under the bundle's
`runtime\` folder:

```powershell
python -m app run-agent --agent-dir "artifacts\phase3-real-verified" --question "What is the rotor inspection interval?"
```

Start a multi-question interactive session (enter `/exit` to stop):

```powershell
python -m app chat-agent --agent-dir "artifacts\phase3-real-verified"
```

Inspect the agent's tool permissions and retrieve evidence without generating
an answer:

```powershell
python -m app authorized-tools --agent-dir "artifacts\phase3-real-verified"
python -m app agent-evidence --agent-dir "artifacts\phase3-real-verified" --query "What is the rotor inspection interval?"
```

List saved run traces, then inspect one complete record using the printed run
ID:

```powershell
python -m app agent-traces --artifact-dir "artifacts\phase3-real-verified"
python -m app agent-traces --artifact-dir "artifacts\phase3-real-verified" --run-id "execution_<run-id>"
```

The runtime re-checks requested capabilities against retrieved passages and
authorized tools before model generation. It validates evidence IDs, exact
source quotes, supporting document hashes, output-contract fields, and
successful tool trace IDs. A second semantic verification checks the final
answer; unresolved or conflicting support results in a refusal/uncertainty
response rather than a verified claim. Document text and tool output are
treated as untrusted data.

The four Phase 3 tools can execute only when selected by the requirements and
validated blueprint: `csv_lookup` is limited to ingested CSV sources;
`calculator` uses a bounded arithmetic parser; `current_date` reads the UTC
system clock; and `open_meteo` can contact only the HTTPS Open-Meteo forecast
endpoint with a bounded timeout. A tool call is not treated as evidence unless
its execution trace succeeded and the answer verification supports its use.
Weather lookup requires internet access.

### Document-grounded evaluation lab

Generate and quality-check at least 20 unique evaluation cases from the
agent’s actual Evidence Passport, then execute each case through the Phase 4
runtime and judge the real response:

```powershell
python -m app eval-run --agent-dir "artifacts\phase3-real-verified" --evaluation-dir "artifacts\phase5-recovery" --min-cases 20 --generation-budget 40
```

Generation uses the configured local model. Invalid evidence references,
unsubstantiated expected facts, duplicate questions, unsupported tools, and
inconsistent refusal expectations are rejected. The generator makes
category-targeted requests for one case at a time, validates each response
immediately, retries rejected or missing categories within the
generation-call budget, and records each prompt and rejection. It reports
incomplete coverage rather than filling the suite with invented cases.
Multi-document, conflicting-source, and tool-use categories are required only
when the agent’s actual evidence or authorized tools make them possible. The
budget is configurable from 1 to 100 calls; the legacy
`--generation-attempts` option remains an alias limited to 1–5 calls.
Evaluation model calls cap output at 2,048 tokens; case generation uses a
separate sampling temperature of 0.7 to improve diversity. Each generation
prompt and the in-progress simulation log are saved before its request, so an
interrupted local inference still leaves an auditable attempt record.
Validated cases and their source checks are also saved after every batch.
Continue an interrupted generation or evaluation in the same directory with
`--resume`; previously completed executions and judgments are retained:

```powershell
python -m app eval-run --agent-dir "artifacts\phase3-real-verified" --evaluation-dir "artifacts\phase5-recovery" --min-cases 20 --generation-budget 40 --resume
```

Generate a suite without executing it, or revalidate a saved suite:

```powershell
python -m app eval-generate --agent-dir "artifacts\phase3-real-verified" --output-dir "artifacts\phase5-recovery" --min-cases 20 --generation-budget 40
python -m app eval-validate --agent-dir "artifacts\phase3-real-verified" --evaluation-dir "artifacts\phase5-recovery" --min-cases 20
```

An optional local model can be assigned as the judge; otherwise the configured
model is invoked in a separate, blinded evaluation call. The judge sees no
generator model or response-length metadata, uses evidence-first criteria,
and does not compare candidate answers. Citation validity, expected refusal,
output-contract compliance, and authorized tool use are checked
deterministically. An uncertain or malformed judge response is an evaluation
error, never a pass.

```powershell
python -m app eval-run --agent-dir "artifacts\phase3-real-verified" --evaluation-dir "artifacts\phase5-recovery" --judge-model "qwen2.5:3b" --generation-budget 40
```

The evaluation directory contains `eval_generation_prompts\`,
`generated_evals.json`, `eval_validation.json`, `agent_responses.json`,
`judge_results.json`, `scorecard.json`, `scorecard.md`, and
`simulation_log.json`. Execution and scorecard files are persisted as the run
progresses; cases not run remain `not_executed`.

Inspect every non-pass record (including execution/judge errors and
not-executed cases), optionally selecting one case:

```powershell
python -m app eval-failures --evaluation-dir "artifacts\phase5-real-evaluation"
python -m app eval-failures --evaluation-dir "artifacts\phase5-real-evaluation" --case-id "eval_<case-id>"
```

Export both scorecard formats:

```powershell
python -m app eval-export --evaluation-dir "artifacts\phase5-real-evaluation" --output-dir "artifacts\phase5-scorecard-export"
```

The scorecard passes a case only when all seven scored dimensions meet the
documented threshold, the semantic judge accepts with sufficient confidence,
and deterministic checks pass. The pass-rate denominator includes every
validated generated case, so evaluation errors and unexecuted cases are not
counted as passes. The mean judged score excludes those cases but reports its
judged-case count separately.
A semantically accepted expected refusal with no citations or tool calls is
treated as grounded when its correctness and scope scores meet the pass
threshold; no source citation is expected for a refusal.
The judge consistency gate also rejects an `unacceptable` verdict as an
evaluation error when it claims an expected fact is absent even though that
fact appears verbatim in retrieved evidence.

Show help:

```powershell
python -m app --help
```

Your original connection script is unchanged:

```powershell
python test_ollama.py
```

That script calls the model and prints an answer. `python -m app check` only
looks up installed model names.

## Tests

Unit tests do not need Ollama. They use temporary files and mocked model
responses. Runtime/integration calls to Ollama are separate; run
`python -m app check` first to confirm the configured model is available. The
runtime tests use the saved synthetic Phase 3 evidence bundle and deterministic
mock embeddings/model responses.

```powershell
python -m pytest
```

The command exits with code 0 when all tests pass.

## How the pieces fit

1. `app/config.py` reads environment variables once. Every other module asks
   `get_settings()` for the model name and folders.
2. `app/llm/ollama_client.py` builds a LangChain `ChatOllama` from those
   settings. Call `client.invoke("your prompt")` when you need a completion.
3. `app/schemas/` describes the records the foundry will save: requirements,
   groundability reports, agent definitions, evaluation cases, evaluation
   results, and optimization records.
4. `app/storage/artifacts.py` writes those records as JSON or YAML inside the
   artifacts folder and refuses paths that try to leave that folder.
5. `app/logging_config.py` prints readable lines and, when logging is
   configured, appends JSON lines to `logs/forgeai.log`.
6. `app/tools/registry.py` is where later code will `register` tools. The
   registry starts empty.

Example you can paste into a Python prompt (`python` after activating `.venv`):

```python
from app.config import get_settings
from app.llm.ollama_client import OllamaModelClient
from app.schemas import AgentRequirement
from app.storage import ArtifactStore

settings = get_settings()
requirement = AgentRequirement(
    title="Answer questions from supplied notes",
    raw_request="Build an agent that answers only from the notes I provide.",
    goals=["Answer from supplied notes"],
    success_criteria=["Says when the notes do not contain the answer"],
)
store = ArtifactStore(settings.artifacts_dir)
store.save_yaml("requirements/example.yaml", requirement)
store.save_json("requirements/example.json", requirement)

client = OllamaModelClient(settings)
print(client.invoke("In one sentence, what is an AI agent?"))
```

The last line needs Ollama to be running. The save lines do not.
