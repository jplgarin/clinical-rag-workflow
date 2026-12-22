# Architecture

This document explains how the pieces fit together and why the boundaries are
drawn where they are.

## The one rule

`core/` never imports an adapter and never names a clinical domain. Everything
domain-specific lives behind the `BaseAdapter` interface. If you can keep that
rule, adding a domain stays a matter of writing one class plus a folder of text.

## Components

| Module | Responsibility |
|--------|----------------|
| `core/schema.py` | Pydantic models that every layer speaks. The lingua franca. |
| `adapters/base.py` | The `BaseAdapter` contract: the only seam between core and a domain. |
| `core/retriever.py` | Embedding, indexing, and cosine search over text knowledge bases. |
| `core/generator.py` | Prompt assembly and the call to Claude via the Anthropic SDK. |
| `core/verifier.py` | Claim-level grounding check against the retrieved evidence. |
| `core/pipeline.py` | Orchestration. Wires the four stages and logs each hand-off. |
| `api/` | FastAPI service and the adapter registry. |

## Data flow

```mermaid
sequenceDiagram
    participant C as Caller (API/CLI)
    participant Ad as Adapter
    participant Re as Retriever
    participant Ge as Generator
    participant Ve as Verifier

    C->>Ad: format_findings(raw)
    Ad-->>C: ClinicalFindings
    C->>Re: retrieve_for_sections(sections)
    Re-->>C: {section: RetrievedChunk[]}
    C->>Ge: generate_report(context, chunks, templates)
    Ge-->>C: GeneratedReport (sections + citations)
    C->>Ve: verify_report(report)
    Ve-->>C: GeneratedReport (+ warnings, adjusted confidence)
```

Concretely, `ClinicalReportPipeline.run` does this:

1. **Format.** The adapter turns the raw vendor payload into `ClinicalFindings`.
   This is the only step that understands the input shape.
2. **Retrieve.** Each section is retrieved with two queries against the
   domain's vector stores: its title, and the names of the case's findings.
   The retriever takes hits from both in turn, so every section gets passages
   about the section and passages about this patient. An adapter can supply
   its own queries through `get_retrieval_queries`.
3. **Generate.** For every section, the generator builds a prompt from the
   findings, patient context, and retrieved evidence, then asks the LLM for a
   body with inline `[n]` citations.
4. **Verify.** Each section is split into sentence-level claims, and each
   claim is checked against what the generator was given: the retrieved
   chunks, and the findings and patient context. A claim is flagged when it is
   unrelated to all of it (by embedding similarity, or word overlap when no
   embedder is supplied), when it states a number found nowhere in the inputs,
   or when it cites a passage that does not exist. Flagged claims become
   report warnings and lower the section and overall confidence.

## Design decisions

**Retrieval is local and dependency-light.** For a few hundred chunks per
domain, a numpy matrix plus brute-force cosine is faster to reason about than a
vector database and removes an external service from the deployment. If a corpus
grows past what fits comfortably in memory, swapping in an ANN index is a
contained change inside `VectorStore`. The embedding model itself is fetched from
Hugging Face on first run (needs network access once), then cached and used
offline thereafter.

**Generation uses Claude via the Anthropic SDK.** The generator calls the
Messages API directly, which avoids the request-shape and escaping mismatches of
an OpenAI-compatible shim. Auth and model come from `ANTHROPIC_API_KEY` and
`GENERATOR_MODEL`. The `LLMClient` is injectable so tests pass a fake and never
hit the network.

**Verification is intentionally simple.** Similarity, numbers and citations
will not catch every misstatement. In particular a claim that contradicts a
passage in similar words looks grounded to it, and a number is matched against
everything the generator was given, not against the one finding it belongs to.
What it does reliably is flag claims with no grounding at all, figures that
came from nowhere, and citations of nothing. It is explainable and cheap, and
it degrades to word overlap when no embedder is supplied. Where a report
matters, run an entailment check on top of it.

**Confidence is a rough proxy.** A section's score is the mean retrieval
similarity of its passages averaged with the share of its claims that passed
verification. The similarity is mapped from cosine [-1, 1] to [0, 1], so a
passage with nothing in common with the query still scores 0.5. Read the
number as a relative signal between sections, not as a probability that the
section is right.

**Saved indices are data, not code.** `save_index` writes one `.npz` archive
with the embedding matrix and a JSON description of the chunks, and
`load_index` reads it with pickle disabled. A file from an untrusted source
cannot run anything when it is loaded.

**The schema is the contract.** Every layer depends on `core/schema.py` and
nothing reaches around it. That is what lets the API wrap the models for the
wire without the core knowing the API exists, and what keeps adapters honest.

## Failure behavior

- An unknown domain at the API returns `404`. A payload the adapter or the
  schema rejects returns `422` with the reason. A failed model request returns
  `502` and any other failure `500`, both with a fixed message: the detail goes
  to the log, with a reference the `500` response repeats.
- A missing knowledge path is logged and the domain still registers (it just
  retrieves nothing), so one misconfigured domain does not take down the service.
- A service with no domain loaded reports `degraded` on `/api/health`.
- A section with no matching prompt template falls back to a generic template
  instead of raising.
