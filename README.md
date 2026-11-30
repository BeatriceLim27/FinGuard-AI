# FinGuard AI

Financial Document Intelligence & Risk Assessment Agent

**Status:** In development

## Overview

AI-assisted financial document analysis and risk assessment.

Built for financial risk, compliance and investment research workflows, with an initial focus on SGX-listed companies.

Supported document scope:
- Annual reports
- Financial statements
- SGX announcements

## Features (Planned)

- PDF ingestion and information extraction
- Retrieval-Augmented Generation (RAG)
- Financial NLP using FinBERT
- Deterministic financial ratio calculations
- Rule-based risk detection
- Evidence-backed risk assessments
- Source citations and claim verification
- Human-in-the-loop review and approval
- Report amendments and versioning
- PDF generation and email distribution
- Investigation history and audit logging

## System Workflow

1. Initialise investigation
2. Ingest and process documents
3. Retrieve and classify financial disclosures
4. Extract financial metrics
5. Calculate ratios and evaluate risk rules
6. Generate risk assessment
7. Verify claims and source evidence
8. Review, amend and approve
9. Generate and distribute approved report
10. Record investigation and audit history

## Tech Stack (Planned)

- Core: Python, Pandas, NumPy
- AI/ML: PyTorch, FinBERT, Hugging Face Transformers
- RAG: LangChain, Sentence Transformers, ChromaDB
- Agent Orchestration: LangGraph
- Application: FastAPI, Streamlit
- Storage: SQLite
- Document Processing: PyMuPDF
- Testing & Deployment: Pytest, Docker, GitHub Actions

## Demo

Coming soon.

- Browser-based interactive demo
- Bundled sample financial documents
- No API keys required for demo mode
- No manual path configuration
- Downloadable assessment reports

## Design Principles

- Deterministic financial calculations
- Traceable document evidence
- Explainable risk classification
- Human approval before report distribution
- Reproducible assessments
- Auditable investigation records

## Roadmap

- [x] Project setup
- [ ] Document ingestion pipeline
- [ ] Financial calculation engine
- [ ] Rule-based risk engine
- [ ] RAG and financial NLP
- [ ] Agent orchestration
- [ ] Evidence verification
- [ ] Human review and approval
- [ ] Report generation and distribution
- [ ] Streamlit interface
- [ ] Testing and evaluation
- [ ] Deployment

## Disclaimer

For research and decision-support purposes only.
