# Locus — notes for Claude

Locus is a geolocation helper + GeoGuessr trainer. **Read `DESIGN.md` first.** It is the source of truth for the architecture and the roadmap (§5). Experiment results go in `EXPERIMENTS.md`.

## About the user
- Third-year undergrad targeting SWE roles. Building this project to learn ML in depth.
- Wants to **build step by step and understand every part**. Don't hand over large finished chunks.

## How to work on this project
- Work one roadmap phase (or a sub-step of one) at a time. Before writing code, explain what we're about to build, why, and how it fits the three-step model (DESIGN.md §0.0).
- Define ML terms in plain language the first time they come up.
- Prefer having the user write the core ML pieces (training loops, models, fusion) with guidance. Scaffolding and boilerplate can be written directly.
- Every ML component is tagged TOOL / BASELINE / BUILD (DESIGN.md §0.2). Don't swap a BUILD component for an off-the-shelf model.
- Only free/open-source resources. Never train on Google Street View imagery (ToS). Use OSV-5M / Mapillary.
- When a phase finishes, update DESIGN.md (changelog + roadmap status) so future sessions keep the context.

## Status
- Phase 0a/0b done (see DESIGN.md §5.1). Env: `source .venv/bin/activate`. Next: **0c**, the exploration notebook (user writes it, Claude guides).
