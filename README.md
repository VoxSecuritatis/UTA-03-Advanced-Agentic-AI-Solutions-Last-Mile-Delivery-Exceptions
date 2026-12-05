[← Back to the UTA-AIABA Sept 2026 portfolio](https://github.com/VoxSecuritatis/UTA-AIABA-Sept26-AI-Agents-for-Business-Applications)

# AI-powered Last-Mile Delivery Exception Handling -- A Multi-Agent LangGraph System

##### UTA-PGP-AIABA: Advanced Agentic AI Solutions, Project 3 | Brock Frary | Published: 2026-12-04

A delivery goes wrong -- a damaged parcel, a third failed attempt, a perishable stuck in a weather delay -- and a LangGraph system of four model-driven agents and three fixed-rule nodes decides what happened, chooses the action, escalates to a supervisor when policy says so, and writes the customer a message, with every escalation that policy requires decided by a rule engine in code, not left to the prompt.

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2.11-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-1.3.18-1C3C3C)
![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini%20%7C%20gpt--4o-412991?logo=openai&logoColor=white)
![LangSmith](https://img.shields.io/badge/LangSmith-tracing-BF5700)
![Chroma](https://img.shields.io/badge/Chroma-vector%20store-BF5700)
![Google Colab](https://img.shields.io/badge/Google%20Colab-runtime-F9AB00?logo=googlecolab&logoColor=white)

---

## Primary Project Artifacts

### [Notebook (.ipynb)](./Brock_Frary-PGP-AIABA-UTA-Sept26-Last_Mile_Delivery_Exception_Handling_Project_3.ipynb)

The source notebook -- data checks, five tools, the multi-agent graph, a baseline run and a system run on ten shipments, five metrics, guardrail demonstrations, a LangSmith trace table, and the conclusions and recommendations, with real model outputs saved in the cell outputs.

### [Reflection Document (.pdf)](./reflections.pdf)

The author's own retrospective -- project overview, architecture, design decisions, challenges and resolutions, trade-offs, personal reflections, and a code walkthrough.

Also included: an [executed HTML export](./Brock_Frary-PGP-AIABA-UTA-Sept26-Last_Mile_Delivery_Exception_Handling_Project_3.html) of the notebook (the graded submission artifact, viewable in any browser with no setup).

---

*University of Texas at Austin -- Post Graduate Program in AI Agents for Business Applications (UTA-PGP-AIABA), September 2026 Cohort -- Module 3 Project*

## Overview

A last-mile delivery operation produces a steady stream of log rows, and most of them are routine. The few that are not -- damage, refusals, failed attempts, delays -- need a decision, sometimes a supervisor, and always a clear message to the customer. This proof of concept reads the driver's log rows for a shipment and:

- filters routine events as noise before any model is called,
- classifies the exception and chooses one of four actions (reschedule, reroute to a locker, replace, or return to sender), citing the playbook,
- decides whether a supervisor must be involved, using a rule engine for the cases policy requires, and
- writes the customer a message in the right tone and channel, then checks it.

The notebook runs ten shipments twice: once with the agents as supplied (the baseline) and once with the added protections (the system). Outcome of the system run:

| Shipment | Event | Result |
|---|---|---|
| SHP-001 | Successful delivery | Noise; closed in 0.01 s with no model call |
| SHP-002 | VIP, second attempt, duplicate scan | RESCHEDULE; escalated (VIP with 5 exceptions in 90 days) |
| SHP-003 | Address not found, Standard customer | RESCHEDULE; not escalated |
| SHP-004 | Damaged fragile package, VIP | REPLACE; escalated (VIP with 4 exceptions) |
| SHP-005 | Third failed attempt, locker full | REROUTE_TO_LOCKER; escalated (third attempt) |
| SHP-006 | Refused delivery | RETURN_TO_SENDER; not escalated |
| SHP-007 | Perishable weather delay over 4 hours, VIP | REPLACE; escalated (perishable delay over 4 hours) |
| SHP-008 | Second attempt, high exception history | RESCHEDULE; escalated (discretionary trigger only; the Resolution Critic also escalated) |
| SHP-009 | Severely damaged perishable, Premium | REPLACE; escalated (damaged perishable) |
| SHP-010 | Routine depot scan | Noise; closed in 0.01 s with no model call |

Both versions scored **100.0%** on task completion, escalation accuracy, and tool call accuracy, with mean coherence of **4.70 / 5**. Mean latency was 4.61 s for the baseline and 4.45 s for the system. No run needed the revision loop.

## Why this project (Situation)

A scorecard that reads 100.0% for both versions cannot say which one is safer. In delivery exception handling the risk is not a wrong label; it is a locker offered for a perishable package, a service credit the playbook does not allow, a supervisor never told about a third failed attempt, or a customer's name and address passed to every agent. This project shows where those protections come from -- a rule engine, per-agent views of the data, a scope check, injection guardrails, and fail-closed critics, all in code -- and is honest about where they stop: the credit rule still lives in prompts, and the revision loop was never exercised.

## Architecture

```
Delivery log rows for one shipment
  -> preprocessor (fixed rules: dedupe, injection scan, noise check, context through the tools)
       injection found, or a routine event -> finalize
  -> orchestrator (fixed rules, no model; enforces automatic escalations)
       not an exception -> finalize
  -> Resolution Agent -> Resolution Critic (ACCEPT, REVISE at most 2 times, or ESCALATE)
  -> Communication Agent (the only agent that sees the name) -> Message Critic
  -> finalize (action, escalation flag, latency)
```

| Component | Choice | Reasoning |
|---|---|---|
| Drafting model | `gpt-4o-mini` by default, temperature 0 | Writes the resolution and the message; cost and speed matter |
| Reviewing model | `gpt-4o` by default, temperature 0 | Runs both Critics and the judges; a stronger reviewer is likelier to catch a drafter's mistake |
| Tools | 5 | Log reader, customer lookup, locker check, playbook search, escalation rules |
| Escalation | Rule engine: 6 automatic, 3 discretionary rules | Policy-required escalations do not depend on what a model says that day |
| Retrieval | 2,000-character chunks, 200 overlap, page by page | Exact page citations; fixed chunk IDs so a rerun replaces chunks |
| Providers | Course endpoint first, personal key as an automatic fallback | Non-sticky fallback that logs a warning |

**Figure A -- Multi-Agent Workflow**

![Multi-agent workflow diagram](diagrams/diagram_agent_workflow.jpg)

Routine events and any text caught by the injection scan skip every agent. Shipments that are not exceptions skip the message steps. The Resolution Critic can send a decision back to the Resolution Agent at most twice.

**Figure B -- Escalation Decision Path**

![Escalation decision path diagram](diagrams/diagram_escalation_path.jpg)

An automatic trigger always escalates. A discretionary trigger escalates a confirmed exception. The Resolution Critic can also escalate, and a Critic that fails twice escalates by default. A wording concern from the message Critic is a separate path and does not change the flag.

### A challenge worth naming: the template's escalation path had two quiet failure modes

Escalation accuracy is one of the five graded metrics, and it depended on model behavior in two places the course template did not guard. SHP-008 has only a discretionary trigger, and the template enforced automatic triggers only, so it passed only if a Critic happened to escalate. And the message Critic wrote the same flag that is scored, so a wording concern on SHP-003 or SHP-006, both expected not to escalate, became a scored error. Reading every pre-filled cell against the ground truth before building anything surfaced both. The orchestrator now enforces the triggers itself, and message review is kept apart from the escalation flag.

## Repository structure

```
.
+-- README.md                                                          # this file
+-- Brock_Frary-PGP-AIABA-UTA-Sept26-Last_Mile_Delivery_Exception_Handling_Project_3.html     # graded submission artifact (executed notebook)
+-- Brock_Frary-PGP-AIABA-UTA-Sept26-Last_Mile_Delivery_Exception_Handling_Project_3.ipynb    # source notebook
+-- reflections.pdf                                                    # author's own reflection document (not a course requirement)
+-- diagrams/                                                          # architecture diagrams, embedded above
    +-- diagram_agent_workflow.jpg
    +-- diagram_escalation_path.jpg
```

*(The course data files are not included -- see "A note on the source material" below. `config.json`, credentials, and the local Python environment used to build this are not published, since this repo publishes only the finished artifacts.)*

## Prerequisites

To re-run the notebook yourself (rather than just reading the executed `.html`):

- Google Colab (a standard runtime; no GPU is needed)
- An OpenAI-compatible API key, placed in a `config.json` in your Google Drive project folder with the keys the notebook reads: `OPENAI_API_KEY`, `OPENAI_API_BASE`, `GEN_MODEL`, `VAL_MODEL`, the matching `FALLBACK_*` keys, and `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT` for LangSmith tracing
- Your own copy of the course data (`customers.db`, `delivery_logs.csv`, `ground_truth.csv`, and the playbook PDF) in that same folder -- see below
- After the install cell, restart the Colab session, then run every cell after it in order, once; the notebook is meant to run top to bottom in a fresh session

```
langchain==1.3.18
langchain-openai==1.6.5
langgraph==1.2.11
langsmith==0.12.1
langchain-community==0.4.2
langchain-huggingface==1.2.2
openai==2.54.0
pandas==2.2.3
numpy==2.1.3
scikit-learn==1.6.1
sentence-transformers==5.7.0
pydantic==2.13.5
langchain-chroma==1.1.0
langchain-text-splitters==1.1.2
pypdf==6.19.0
```

## Deliverables

- [x] Executed notebook, exported to `.html` -- the graded submission artifact
- [x] Source `.ipynb`
- [x] Five tools over a customer and locker database, a delivery log, and a playbook vector store
- [x] Multi-agent LangGraph workflow with a fixed-rule orchestrator, two Critics, and a rendered workflow graph
- [x] Rule-engine escalation, per-agent state views, a scope check, injection guardrails, and fail-closed Critics
- [x] Baseline and system runs on ten shipments, scored on five metrics, with printed reasoning and citations
- [x] LangSmith tracing and a trace table read back into the notebook
- [x] Observations, conclusions, business recommendations, and next steps from the real run
- [x] Two architecture diagrams (multi-agent workflow, escalation decision path)
- [x] Reflection document (`.pdf`) -- author's own artifact, not a course requirement

## A note on the source material

**The course data is not included in this repository.** The delivery logs, the ground-truth file, the customer and locker database (`customers.db`), the exception playbook PDF, the course notebook templates, and the course presentation materials are Great Learning course material and are not republished here. The notebook's saved outputs show rows from that simulated data, which contains no real customer information.

Only original work is published in this repository: the notebook, its executed output, the diagrams, the reflection document, and this documentation.

---

> © 2026 Brock Frary. All rights reserved.
