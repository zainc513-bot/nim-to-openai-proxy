### Announcement 
Due to personal health reasons, Jontte (original owner) will no longer be able to maintain this project. I'll try to maintain this for the time being!

### Announcement 2
I’m taking a temporary break from the proxy to focus on other projects. For people wishing to maintain this, please do PRs! I’ll check every once in a while.

### If you forked before June 7, 2026, please pull the latest version — previous versions had an auth bypass and startup DDoS vulnerability.

### Model update (December 16, 2026)
NVIDIA retired many models, including all four old fallbacks. Aliases keep their names but several now point to different models. See the table below.

Hello, this is my first ever project on Github that I am making public. This is essentially just a translation layer between the API format that NVIDIA NIM uses to the format OpenAI uses. Jontte made this originally by building on a script from a Reddit guide. Over the time of a month he iterated on it, fixed problems, added auth, more models, and removed/replaced deprecated models.
These are the current available models for usage, and the use cases for all of them. 

### Why use this proxy?

Many frontends such as JanitorAI requires an OpenAI-compatible proxy to use NVIDIA NIM. SillyTavern can connect to NIM directly, but if you use **Lorebary** for prompts, lorebooks, or plugins, this proxy is necessary — Lorebary does not support NIM natively. Various other frontends that aren’t even related to RP may also not work with NIM.

### Legality

Yes, it's legal. It's just HTTP requests routed through your own proxy. You still need a valid NVIDIA API key and are subject to their rate limits. This is no different from using any other API gateway or reverse proxy.


### Requirements

Node.js 22 (pinned in `package.json`), a NVAPI/Nim API key, a deployment platform (though if you follow the guide below none of those should be a problem).

### Model Mapping

| Alias | Backend Model | Notes | Replaces |
|---|---|---|---|
| `gpt-3.5-turbo` | `nvidia/nemotron-3.5-lightning-30b-a3b` | General chat, fast | Nemotron 3 Super |
| `gpt-4` | `nvidia/nemotron-3-ultra-550b-a55b` | Largest Nemotron; immersive RP | — |
| `gpt-3.5` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Small multimodal model | — |
| `gpt-4-turbo` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | RP and coding (early-access model) | — |
| `claude-3-opus` | `nvidia/nemotron-3-ultra-550b-a55b` | Deep RP | DiffusionGemma |
| `claude-3-sonnet` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Balanced | gpt-oss-20b |
| `gemini-pro` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Daily driver | Llama 3.1 Nemotron 70B |
| `gemini-turbo` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Fast general use | ChatQA 1.5 |
| `gpt-3.5o` | `nvidia/nemotron-3.5-lightning-30b-a3b` | Fast, lightweight tasks | — |
| `gpt-4-flash` | `z-ai/glm-5.3-flash` | Fast replies | DeepSeek V4.1 Flash |
| `gpt-4o` | `stepfun-ai/step-5-preview` | Coding | — |
| `mistral` | `nvidia/nemotron-3-ultra-550b-a55b` | No longer a Mistral model | Mistral Large 2 |
| `mistral-turbo` | `nvidia/nemotron-3.5-lightning-30b-a3b` | No longer a Mistral model | Mistral Nemo |
| `mistral-pro` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | No longer a Mistral model | Mistral 7B |
| `mistral-fast` | `nvidia/nemotron-3.5-lightning-30b-a3b` | No longer a Mistral model | Minitron 8B |
| `mistral-large` | `nvidia/nemotron-3-ultra-550b-a55b` | No longer a Mistral model | Mistral Large 4 |
| `google-light` | `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Short scenes | Gemma 4 31B |
| `google-lighter` | `poolside/laguna-xs-2.1` | Coding | — |
| `google-lightest` | `poolside/laguna-xs-2.1` | Coding and agents | Muse Glimmer |
| `glm-flash` | `z-ai/glm-5.3-flash` | Fast GLM | — |
| `m3.1` | `minimaxai/minimax-m3.1-flash` | Experimental | — |
| `kimi` | `moonshotai/kimi-k3.1-pro` | Deep reasoning; may not work yet (see below) | — |

`kimi` has a model page and API reference on NVIDIA, but it is missing from `/v1/models` and did not work when last tried here.

**Listed does not mean working.** NVIDIA's `/v1/models` (and so `/v1/models?live=true`) can list retired models and omit live ones. A retired model answers `410 Gone` or `404`. Check the model's page on [build.nvidia.com](https://build.nvidia.com) for "Free Endpoint".

### Filter Guide

Filtering has not been re-tested on the new models. Earlier experience with this proxy was that China-developed models (`gpt-4o`, `gpt-4-flash`, `glm-flash`, `m3.1`, `kimi`) filter mature content more heavily.

### Reasoning

Reasoning is off unless `ENABLE_THINKING_MODE=true` or the request sets `reasoning_effort`. GLM, MiniMax and Kimi always think, so "off" means `low`. Step and Laguna get no reasoning settings.

`SHOW_REASONING=true` returns reasoning in the `reasoning_content` field. Send the header `x-reasoning-format: inline` to get `<thinking>` tags instead.

### Fallback Chain

If your requested model fails, the proxy tries:
1. Requested model
2. `nvidia/nemotron-3.5-lightning-30b-a3b`
3. `nvidia/nemotron-3.5-super-vl-120b-a12b`
4. `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`
5. `nvidia/nemotron-3-ultra-550b-a55b`

All fallbacks are NVIDIA models. A model that fails is skipped for a while (see the variables below).

### Auth Guide
I added auth middleware that wasn't present in the code I built upon. It uses an env var in your deployment. Use any secure string of 32+ characters, or generate one by hashing your NVAPI key. I recommend using an online hash tool or command to make a hash of your NVAPI key since the key is already complex as is, and a hash makes it more secure as it cannot be realistically reversed back to the NVAPI key. The first 32 characters of the hash are enough.
You can easily generate the hash with an online SHA-256 generator or any hash tool. Then make an env variable called "CLIENT_AUTH_KEY" and enter the first 32 characters of your hash into the variable (or any custom length over 16, or a custom key). Enter the hash into the API Key field in JanitorAI/SillyTavern.

### Proxy Setup Guide

Firstly head to https://build.nvidia.com/ and login/create an account. Then click your profile icon and navigate to "API keys". There you can generate an API key, and label it whatever you want. Save it immediately — you'll need to regenerate it if lost.

You *can* use basically any service that allows cloud deployments/VMs with a static IP, but I recommend Railway, Render, Vercel (which I personally use!).
and possibly Oracle if you are comfortable with SSH and value the freedom it gives, but Railway is the easiest to setup.
You need to login to Railway with your Github. **Fork the repo before deploying. I cannot see your env vars, but forking ensures your deployment is fully isolated!** This prevents me (or anyone) from seeing your deployment in Railway's dashboard or through github. I also recommend making sure deployments aren't visible on the frontpage.
After you have made a deployment, you need to wait around 3 minutes for it to finish deploying. Then go into the "variables" tab, and create an env var with the name "NIM_API_KEY", and enter your NVAPI key into the variable. Next in your deployment go to the settings page, and there the networking section. Generate a public URL for your deployment. This is necessary to access it. Now your proxy is ready.

### Important Information
You can check the status of your proxy with the "/health" endpoint, and a list of models with "/v1/models". These endpoints intentionally do not require the auth, so clients can verify connectivity before configuring auth.
Your actual chat endpoint is in "/v1/chat/completions", and is the one you use in Janitor AI/SillyTavern or whatever platform you use.
The client never sees your NVAPI key, which is why we don't use it as the auth, since the whole point of the auth configuration is so that your NVAPI key is not stored on your client.

### Optional Environment Variables

Set these in Railway's **Variables** tab (or your host's equivalent). The app reads them at startup, so restart or redeploy after a change.

| Variable | Default | Effect |
|---|---|---|
| `SHOW_REASONING` | off | Returns model reasoning |
| `ENABLE_THINKING_MODE` | off | Turns thinking on where supported |
| `FIRST_RESPONSE_TIMEOUT_MS` | `30000` | Streaming: wait before falling back (tripled with thinking) |
| `REQUEST_TIMEOUT_MS` | `180000` | Request timeout |
| `REASONING_REQUEST_TIMEOUT_MS` | `480000` | Request timeout with thinking |
| `FAILURE_COOLDOWN_MS` | `60000` | Skip time after a timeout, network error, 404, 410 or 5xx |
| `RATE_LIMIT_COOLDOWN_MS` | `30000` | Skip time after a 429 |
| `ACCESS_DENIED_COOLDOWN_MS` | `300000` | Skip time after a 403 |
| `KEEP_WARM_INTERVAL_MS` | `45000` | Keeps the NIM connection open; `0` disables. Of little use on serverless hosts such as Vercel |
| `NIM_API_BASE` | NVIDIA's URL | Alternative NIM endpoint |
| `DISCORD_WEBHOOK_URL` | none | Alerts when a mapped model is missing from the catalog |
| `SKIP_VALIDATION` | off | Disables the startup model check |
| `DEBUG_MODE` | off | Verbose logging |

### Troubleshooting

| Problem | Likely Cause | Fix |
|---|---|---|
| "All models failed", 401 or 403 from NIM | API key invalid, expired or lacking access | Regenerate the key at build.nvidia.com |
| `410` or `404` in the logs | Model retired or not deployed | Point the alias at a model marked "Free Endpoint" |
| Very slow responses | Large model or thinking enabled | Try `gpt-3.5o` and leave thinking off |
| 403 from the proxy | Auth mismatch | Verify `CLIENT_AUTH_KEY` matches between host and client |
| "Failed to fetch (unk)" / "A network error occurred" | JanitorAI cached old proxy config after changing URL or model | **Reload the page** — changes don't apply until refresh |


## Contributing

This is a personal project I am maintaining for my own use, but I'm happy if it helps others. If you spot a bug, want to suggest a model mapping, or have a small improvement, feel free to open an issue or PR. I’ll attempt to respond to you pretty fast, I can’t promise ultra-fast responses but I’ll do my best.

### What I'm open to
- Model mapping updates (NIM deprecates things constantly)
- Bug fixes
- Small feature additions that don't complicate the core flow
- Documentation improvements

### What I'm less likely to merge
- Major architectural changes.
- Features I don't personally use (harder for me to maintain)
- Anything that adds complexity without clear benefit

## Issues

Before opening an issue, check if it's already covered in the [Troubleshooting](#troubleshooting) section. If a model stopped working, it's probably deprecated by NVIDIA — check the [NIM catalog](https://build.nvidia.com/) first.

When reporting bugs, include:
- Which model alias you were using
- Whether streaming was enabled
- The error message (or "All models failed" if that's what you got)
- Your deployment platform (Railway, Render, etc.)

## Contact
Need to reach out faster? Add me on Discord, my username is - `Skywalker_1401`. I'll respond faster on Discord than Github.

## Disclaimer

I am not a professional developer. 
