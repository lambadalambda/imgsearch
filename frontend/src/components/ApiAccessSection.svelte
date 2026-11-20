<script lang="ts">
  import { onMount } from "svelte";
  import { createApiToken, deleteApiToken, listApiTokens } from "../lib/api";
  import type { ApiToken, ApiTokenList } from "../lib/types";
  import ConfirmDialog from "./ConfirmDialog.svelte";

  // API tokens are independent of the annotation settings form: each action
  // here takes effect at once.
  let access = $state.raw<ApiTokenList | null>(null);
  let loadError = $state("");
  let name = $state("");
  let creating = $state(false);
  let actionError = $state("");
  // The full token exists only in the create response.
  let created = $state.raw<{ name: string; token: string } | null>(null);
  let copied = $state(false);
  let deleteTarget = $state.raw<ApiToken | null>(null);

  const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

  async function load() {
    try {
      access = await listApiTokens();
      loadError = "";
    } catch (err) {
      loadError = `Couldn't load API tokens: ${message(err)}`;
    }
  }
  onMount(load);

  async function create(event: SubmitEvent) {
    event.preventDefault();
    if (creating || !name.trim()) return;
    creating = true;
    actionError = "";
    try {
      const response = await createApiToken(name.trim());
      created = { name: response.name, token: response.token };
      copied = false;
      name = "";
      await load();
    } catch (err) {
      actionError = `Couldn't create the token: ${message(err)}`;
    } finally {
      creating = false;
    }
  }

  async function copy() {
    if (!created) return;
    try {
      await navigator.clipboard.writeText(created.token);
      copied = true;
    } catch {
      actionError = "Couldn't copy. Select the token and copy it manually.";
    }
  }

  async function confirmDelete() {
    const target = deleteTarget;
    deleteTarget = null;
    if (!target) return;
    actionError = "";
    try {
      await deleteApiToken(target.id);
      await load();
    } catch (err) {
      actionError = `Couldn't delete the token: ${message(err)}`;
    }
  }

  const lastToken = $derived(access !== null && access.tokens.length === 1 && !access.env_key);
  const inputClass = "w-full min-h-11 px-3 border border-line-2 rounded-control bg-surface text-ink text-[14px]";
  const button = "min-h-11 px-4 rounded-control text-[13.5px] font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-default";
</script>

<section data-api-access aria-labelledby="settings-api-title" class="rounded-card border border-line bg-surface shadow-card p-4 sm:p-5 flex flex-col gap-3">
  <div class="flex flex-wrap items-center gap-3">
    <h3 id="settings-api-title" class="m-0 text-[12px] font-semibold uppercase tracking-[0.07em] text-muted-2">API access</h3>
    {#if access}
      <span
        data-api-access-status={access.auth_required ? "required" : "open"}
        class="px-2.5 py-1 rounded-full text-[12px] font-semibold {access.auth_required ? 'bg-moss-soft text-moss' : 'bg-gold-soft text-ink-2'}"
      >
        {access.auth_required ? "Token required" : "Open"}
      </span>
    {/if}
  </div>

  {#if loadError}
    <p class="m-0 text-[13px] text-bad" role="alert">
      {loadError}
      <button type="button" class="ml-2 underline cursor-pointer" onclick={load}>Retry</button>
    </p>
  {:else if access}
    <p class="m-0 text-[13.5px] text-ink-2 max-w-[75ch]">
      {#if !access.auth_required}
        The API is open: scripts and agents that can reach this server need no token. Create a token to require one.
      {:else if access.env_key && access.tokens.length === 0}
        A startup API key is set (<code>-api-key</code> or <code>IMGSEARCH_API_KEY</code>). Scripts and agents must send it, or a token from this list.
      {:else}
        Scripts and agents must send a token{access.env_key ? " or the startup API key" : ""}. Delete all tokens to open the API again{access.env_key ? " (the startup key stays in effect)" : ""}.
      {/if}
      This web UI works without a token.
    </p>
  {/if}

  <p class="m-0 text-[13.5px] text-ink-2">
    <a data-api-docs-link href="/llms.txt" target="_blank" rel="noopener" class="text-accent underline underline-offset-2">API reference for LLM agents and scripts</a>
    <span class="text-muted">(<code>/llms.txt</code>, plain text). Give an agent this URL and, if required, a token.</span>
  </p>

  <form class="flex flex-wrap items-end gap-2" onsubmit={create}>
    <label class="flex-1 min-w-[200px] max-w-[360px] text-[12.5px] text-muted">
      Token name
      <input data-api-token-name class="{inputClass} mt-1" type="text" maxlength="100" placeholder="For example: research agent" bind:value={name} />
    </label>
    <button type="submit" data-api-token-create class="{button} bg-ink text-white" disabled={creating || !name.trim()} aria-busy={creating ? "true" : undefined}>
      {creating ? "Creating…" : "Create token"}
    </button>
  </form>

  {#if created}
    <div data-api-token-created role="status" class="rounded-control border border-moss/40 bg-moss-soft p-3 flex flex-col gap-2">
      <p class="m-0 text-[13px] text-ink">
        Token "{created.name}" created. Copy it now: it is not shown again.
      </p>
      <div class="flex flex-wrap items-center gap-2">
        <code data-api-token-value class="flex-1 min-w-0 px-2.5 py-2 rounded-lg bg-surface border border-line text-[13px] break-all select-all">{created.token}</code>
        <button type="button" data-api-token-copy class="{button} border border-line-2 bg-surface" onclick={copy}>{copied ? "Copied" : "Copy"}</button>
        <button type="button" class="{button} text-muted" onclick={() => (created = null)}>Done</button>
      </div>
      <p class="m-0 text-[12.5px] text-muted">Send it as <code>Authorization: Bearer &lt;token&gt;</code>.</p>
    </div>
  {/if}

  {#if actionError}
    <p class="m-0 text-[13px] text-bad" role="alert">{actionError}</p>
  {/if}

  {#if access && access.tokens.length > 0}
    <ul data-api-token-list class="m-0 p-0 list-none flex flex-col divide-y divide-line border border-line rounded-control">
      {#each access.tokens as token (token.id)}
        <li data-api-token={token.id} class="flex flex-wrap items-center gap-x-4 gap-y-1 px-3 py-2">
          <span class="font-semibold text-[14px] text-ink">{token.name}</span>
          <code class="text-[12.5px] text-muted">{token.hint}</code>
          <span class="text-[12.5px] text-muted">Created {token.created_at} UTC · {token.last_used_at ? `last used ${token.last_used_at} UTC` : "not used yet"}</span>
          <button type="button" class="{button} ml-auto text-bad" aria-label={`Delete token ${token.name}`} onclick={() => (deleteTarget = token)}>Delete</button>
        </li>
      {/each}
    </ul>
  {/if}
</section>

{#if deleteTarget}
  <ConfirmDialog
    title={`Delete the token "${deleteTarget.name}"?`}
    detail={deleteTarget.hint}
    note={lastToken
      ? "Clients that use this token lose access at once. This is the last token: the API will be open again."
      : "Clients that use this token lose access at once."}
    onconfirm={confirmDelete}
    oncancel={() => (deleteTarget = null)}
  />
{/if}
