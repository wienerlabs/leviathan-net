# CLAUDE.md

Instructions for Claude Code sessions working in this repository.

## Disk usage: Rust build artifacts

A full build of this workspace writes tens of gigabytes to `target/`. One machine measured 41 GB in the main checkout and about 60 GB in a single worktree. Every git worktree, including the ones Claude Code creates under `.claude/worktrees/`, gets its own `target/`, so the space is used again for each one.

- **Review, analysis or docs tasks:**
  - Don't run full workspace builds.
  - Use `cargo check -p <crate>` or targeted tests (`cargo test -p <crate>`) for only the crates you touched.
- **Before you end a session in a worktree, run `cargo clean` at the repository root.** The next build recreates `target/`.
- **Anchor programs** under `architectures/decentralized/*` (each has an `Anchor.toml`) have their own `target/`:
  - Clean them with `anchor clean` inside that program's directory, not `cargo clean` or `rm -rf target`.
  - `anchor clean` keeps `target/deploy/*-keypair.json`, which defines the program IDs.
  - Deleting those keypairs makes the next `anchor build` generate new program IDs.
