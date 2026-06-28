# Security: `anthropic-acp` runtime — config.yaml is a trust boundary

**Scope:** the native ACP-Claude runtime (`api_mode: acp_claude`, provider
`anthropic-acp`; ADR-002). Applies to `agent/acp_runtime.py`,
`agent/acp_client.py`, and the `~/.hermes/config.yaml` `model.*` block written by
the `_model_flow_anthropic_acp` setup wizard.

## The boundary

Two `anthropic-acp` config fields are **interpolated into the remote shell by
design** and therefore grant **remote command execution** to anyone who can
write the config:

- **`acp_remote_prefix`** — raw, *unquoted* shell run on the remote host before
  the adapter (needed for `export PATH="$HOME/.nvm/.../bin:$PATH";` so `npx`/
  `node` resolve on a non-interactive SSH PATH). It is prepended verbatim to the
  remote command string in `build_remote_command`.
- **`acp_claude_code_executable`** — the binary the adapter launches as `claude`
  (set via remote `env CLAUDE_CODE_EXECUTABLE=…`). A path here is executed on the
  remote host.

A `-`-leading **`acp_host`** is *not* a usable vector: `_build_spawn_command`
rejects it and `build_remote_command` emits `ssh … -- <host> <cmd>` (the `--`
terminator stops ssh option parsing). See `test_acp_runtime_remote.py`.

The **adapter argv** (`acp_command`/`acp_args`) and **`set_env`** values are
`shlex.quote`d, and the billing-sensitive env is scrubbed remotely
(`env -u ANTHROPIC_API_KEY …`). So the residual exposure below is *operator
configuration trust*, not an injection bug in the code.

## Consequence

`~/.hermes/config.yaml` (and `~/.hermes/.env`) is a **trust boundary** for the
`anthropic-acp` provider: write access to it ⇒ remote (and, via a crafted
`acp_command`/prefix, potentially local) command execution under the operator's
SSH identity.

## Operator guidance

- **Protect file permissions:** `chmod 600 ~/.hermes/config.yaml` (and `.env`);
  ensure the `~/.hermes` directory is not group/world-writable.
- **Never populate `acp_remote_prefix` or `acp_claude_code_executable` from a
  shared, network-synced, or version-controlled source.** Treat them like a
  shell rc file you own.
- **Set them only via the `hermes` setup wizard** (`_model_flow_anthropic_acp`)
  or by hand on a machine you control — not from automation that ingests
  untrusted input.
- The spawned `claude` CLI authenticates with its **own OAuth session** on the
  host; a stray `ANTHROPIC_API_KEY` is scrubbed by default
  (`build_remote_command` / `build_child_env`). Keeping an API key is an explicit
  opt-in (`acp_allow_api_key`) and is itself billing-sensitive.

## Code references
- `agent/acp_client.py::build_remote_command` — remote env-scrub, `shlex.quote`,
  `--` host terminator.
- `agent/acp_runtime.py::_build_spawn_command` — `acp_host` `-`-prefix refusal,
  local `ssh`-token refusal, remote routing enforcement.
- `agent/tests/test_acp_runtime_remote.py` — option-shaped host + ssh-bypass
  guard tests; POSIX `env` ordering regression.
