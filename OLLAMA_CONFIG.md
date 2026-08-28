# Ollama memory configuration (coexisting with Lightroom & Photoshop)

**Goal:** keep exactly one model in memory and release RAM when idle so Adobe
apps are not starved. This machine has **36 GB unified memory**, and Qwen3 32B
Q4_K_M is ~20 GB resident, so idle-unloading is the single most important lever.

> There is **no hard "max MB" env var** in Ollama. You cap the *effective*
> footprint with the levers below. The strongest one for coexistence is
> `OLLAMA_KEEP_ALIVE` — set it short so the 20 GB is resident only while the
> model is actively answering, then freed back to macOS for Photoshop/Lightroom.

## The settings we use

| Variable | Value | Effect |
|---|---|---|
| `OLLAMA_MAX_LOADED_MODELS` | `1` | Never hold more than one model in memory at once. |
| `OLLAMA_NUM_PARALLEL` | `1` | One request at a time → smaller KV cache, predictable RAM. |
| `OLLAMA_KEEP_ALIVE` | `30s` | Unload the model 30 s after the last request, freeing ~20 GB. Use `0` to unload immediately. |
| `OLLAMA_FLASH_ATTENTION` | `1` | Lower KV-cache memory. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Quantize the KV cache → less RAM per token of context. |

Context length also drives memory. Query with a modest context (the scripts use
Ollama's default; pass `num_ctx` down if you tighten further). Smaller `num_ctx`
= less KV cache = more headroom for Adobe apps.

## How to apply (macOS)

Ollama on macOS reads env vars from the launchd/login environment. Set them once:

```bash
launchctl setenv OLLAMA_MAX_LOADED_MODELS 1
launchctl setenv OLLAMA_NUM_PARALLEL 1
launchctl setenv OLLAMA_KEEP_ALIVE 30s
launchctl setenv OLLAMA_FLASH_ATTENTION 1
launchctl setenv OLLAMA_KV_CACHE_TYPE q8_0
# restart the server so it picks them up:
brew services restart ollama      # or: pkill ollama && ollama serve
```

Verify they took effect:

```bash
ollama ps                          # shows loaded models + when they expire
curl -s localhost:11434/api/ps     # same, as JSON
```

## How to change it later

- **Free RAM faster** for a heavy Photoshop session: lower keep-alive.
  ```bash
  launchctl setenv OLLAMA_KEEP_ALIVE 0 && brew services restart ollama
  ```
- **Keep the model warm** (faster repeat queries, more RAM used): raise it.
  ```bash
  launchctl setenv OLLAMA_KEEP_ALIVE 10m && brew services restart ollama
  ```
- **Unload right now** without changing config:
  ```bash
  curl -s localhost:11434/api/generate -d '{"model":"qwen3:32b","keep_alive":0}'
  ```
- **Make it permanent across reboots:** `launchctl setenv` is per-login-session.
  To persist, add the same `export OLLAMA_*` lines to `~/.zprofile`, or add a
  `<key>EnvironmentVariables</key>` block to the Ollama launch agent plist.

## Persisting across reboots (recommended)

Add to `~/.zprofile` so a fresh login re-applies them:

```bash
export OLLAMA_MAX_LOADED_MODELS=1
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_KEEP_ALIVE=30s
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0
```
