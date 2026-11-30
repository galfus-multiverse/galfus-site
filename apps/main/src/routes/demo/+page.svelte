<script lang="ts">
  import { onMount } from 'svelte';
  import { createRuntime } from '@galfus/engine';
  import {
    createFetchAssetLoader,
    type GameSessionProgress,
    startGameSession,
  } from '@galfus/game-base';
  import { createBrowserTransport } from '@galfus/transport-browser';

  const CANVAS_ID = 'galfus-game-canvas';

  const CONTROLS = [
    { keys: 'W / A / S / D', action: 'Move (default: Run)' },
    { keys: 'Q', action: 'Toggle Mouse Camera + Crosshair' },
    { keys: 'Right Click (Hold) / Tab', action: 'Aim / Locked View' },
    { keys: 'Shift (Hold / Tap)', action: 'Sprint (hold or tap-toggle)' },
    { keys: 'Alt', action: 'Dodge / Roll' },
    { keys: 'X / CapsLock', action: 'Toggle Walk / Run' },
    { keys: 'Space', action: 'Jump / Ledge Mantle' },
    { keys: 'E / C', action: 'Climb Grab / Drop' },
    { keys: 'PgUp / PgDn / P', action: 'Switch Character' },
    { keys: 'G / K / M', action: 'Debug Gizmos / Foot IK / Mode' },
    { keys: 'Scroll / Arrows', action: 'Zoom & Orbit Camera' },
    { keys: 'Esc', action: 'Release Mouse Lock' },
  ] as const;

  let containerEl = $state<HTMLDivElement | null>(null);
  let canvasEl = $state<HTMLCanvasElement | null>(null);

  let status = $state<'loading' | 'running' | 'error'>('loading');
  let stageLabel = $state('Initializing WebAssembly transport...');
  let progressPercent = $state(8);
  let errorMessage = $state<string | null>(null);
  let showControls = $state(false);
  let isFullscreen = $state(false);

  let audioUnlocked = false;
  let unlockAudioFn: (() => void) | null = null;

  function handleCanvasInteraction() {
    canvasEl?.focus();
    if (!audioUnlocked && unlockAudioFn) {
      audioUnlocked = true;
      unlockAudioFn();
    }
  }

  async function toggleFullscreen() {
    if (!containerEl) return;
    try {
      if (document.fullscreenElement) {
        await document.exitFullscreen();
      } else {
        await containerEl.requestFullscreen();
      }
    } catch {
      // Ignore fullscreen rejection if blocked by browser policy
    }
  }

  onMount(() => {
    let cancelled = false;
    let session: { stop: () => void } | null = null;
    let transport: Awaited<ReturnType<typeof createBrowserTransport>> | null = null;

    const onFullscreenChange = () => {
      isFullscreen = Boolean(document.fullscreenElement);
    };
    document.addEventListener('fullscreenchange', onFullscreenChange);

    const boot = async () => {
      try {
        if (!canvasEl || !containerEl) {
          throw new Error('Game canvas element is not mounted.');
        }

        if (!window.isSecureContext) {
          throw new Error(
            'WebGPU requires a secure context (HTTPS or http://localhost). Please open this demo via http://localhost:5002/demo or HTTPS.',
          );
        }

        if (!('gpu' in navigator)) {
          throw new Error(
            'WebGPU (navigator.gpu) is not available in this browser. Please use a WebGPU-enabled browser (Chrome/Edge/Brave/Firefox Nightly) with hardware acceleration enabled.',
          );
        }

        const rect = containerEl.getBoundingClientRect();
        const width = Math.max(320, Math.round(rect.width || window.innerWidth || 1280));
        const height = Math.max(240, Math.round(rect.height || window.innerHeight || 720));
        canvasEl.width = width;
        canvasEl.height = height;

        stageLabel = 'Initializing WebAssembly & WebGPU transport...';
        progressPercent = 15;

        transport = await createBrowserTransport();
        if (cancelled) {
          transport.dispose();
          return;
        }

        const browserEngine = transport.engine as { enableAudio?: () => Promise<void> };
        unlockAudioFn = () => {
          void browserEngine.enableAudio?.().catch(() => {});
        };

        const runtime = createRuntime(transport);
        stageLabel = 'Loading neural locomotion & arena...';
        progressPercent = 35;

        session = await startGameSession(runtime, {
          assetBasePath: '/game-assets',
          assetLoader: createFetchAssetLoader(),
          canvasId: CANVAS_ID,
          windowTitle: 'Galfus Engine — Browser Demo',
          windowSize: [width, height],
          stopOnEscape: false,
          captureTab: true,
          lazyLoadRoster: true,
          onProgress: (p: GameSessionProgress) => {
            if (cancelled) return;
            stageLabel = p.stage;
            const ratio = p.total > 0 ? p.current / p.total : 1;
            progressPercent = Math.min(98, Math.round(35 + ratio * 63));
          },
        });

        if (cancelled) {
          session.stop();
          transport.dispose();
          return;
        }

        progressPercent = 100;
        status = 'running';
        canvasEl.focus();
      } catch (err) {
        if (cancelled) return;
        console.error('[GalfusDemo] Failed to initialize browser game session:', err);
        errorMessage =
          err instanceof Error
            ? err.message
            : 'Unable to initialize Galfus Engine in this browser.';
        status = 'error';
      }
    };

    void boot();

    return () => {
      cancelled = true;
      unlockAudioFn = null;
      document.removeEventListener('fullscreenchange', onFullscreenChange);
      try {
        session?.stop();
      } catch {
        // Ignore teardown errors
      }
      try {
        transport?.dispose();
      } catch {
        // Ignore teardown errors
      }
    };
  });
</script>

<svelte:head>
  <title>Galfus Engine — Live Browser Demo</title>
  <meta
    name="description"
    content="Play the Galfus Engine 3D Neural Locomotion & Parkour Arena prototype directly in your browser via WebAssembly and WebGPU."
  />
  <meta property="og:title" content="Galfus Engine — Live Browser Demo" />
  <meta
    property="og:description"
    content="Interactive 3D neural locomotion, Foot IK, and parkour demo running on @galfus/transport-browser."
  />
  <meta property="og:url" content="https://galfus.com/demo" />
</svelte:head>

<div
  bind:this={containerEl}
  class="@container relative h-dvh w-full overflow-hidden bg-[#0d111a] text-primary-12 select-none"
>
  <canvas
    bind:this={canvasEl}
    id={CANVAS_ID}
    tabindex="0"
    class="block h-full w-full outline-none"
    onpointerdown={handleCanvasInteraction}
    oncontextmenu={(e) => e.preventDefault()}
  ></canvas>

  <!-- Floating top-right action bar (keeps top-left clear for the in-engine @galfus/ui HUD) -->
  <div
    class="pointer-events-auto absolute top-4 right-4 z-20 flex items-center gap-2 rounded-xl border border-primary-6/50 bg-primary-2/80 px-2.5 py-1.5 backdrop-blur-md"
  >
    <a
      href="/"
      class="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-primary-11 transition-colors hover:bg-primary-4/60 hover:text-primary-12"
      title="Back to Home"
    >
      <span class="icon-[lucide--arrow-left] text-sm"></span>
      <span class="hidden @sm:inline">Home</span>
    </a>

    <div class="h-4 w-px bg-primary-6/50"></div>

    <button
      type="button"
      class="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-primary-11 transition-colors hover:bg-primary-4/60 hover:text-primary-12"
      onclick={() => (showControls = !showControls)}
    >
      <span class="icon-[lucide--keyboard] text-sm"></span>
      <span class="hidden @sm:inline">Controls</span>
    </button>

    <button
      type="button"
      class="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-primary-11 transition-colors hover:bg-primary-4/60 hover:text-primary-12"
      onclick={toggleFullscreen}
      aria-label={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
      title={isFullscreen ? 'Exit Fullscreen' : 'Enter Fullscreen'}
    >
      <span
        class={isFullscreen
          ? 'icon-[lucide--minimize-2] text-sm'
          : 'icon-[lucide--maximize-2] text-sm'}
      ></span>
    </button>
  </div>

  <!-- Collapsible Controls Panel -->
  {#if showControls}
    <div
      class="pointer-events-auto absolute top-16 right-4 z-30 w-80 max-w-[calc(100cqw-2rem)] rounded-2xl border border-primary-6/60 bg-primary-2/95 p-4 shadow-2xl backdrop-blur-lg"
    >
      <div class="mb-3 flex items-center justify-between">
        <h2 class="text-sm font-semibold tracking-wide text-primary-12">Controls</h2>
        <button
          type="button"
          class="rounded-md p-1 text-primary-11 transition-colors hover:bg-primary-4/60 hover:text-primary-12"
          aria-label="Close Controls"
          onclick={() => (showControls = false)}
        >
          <span class="icon-[lucide--x] text-sm"></span>
        </button>
      </div>

      <dl class="flex flex-col gap-1.5 text-xs">
        {#each CONTROLS as item (item.keys)}
          <div
            class="flex items-center justify-between gap-3 rounded-lg bg-primary-3/50 px-2.5 py-1.5"
          >
            <dt class="font-mono text-[11px] font-semibold text-primary-12">{item.keys}</dt>
            <dd class="text-right text-primary-11">{item.action}</dd>
          </div>
        {/each}
      </dl>

      <p class="mt-3 text-[11px] leading-relaxed text-primary-11/80">
        Click the viewport to focus keyboard input. Extra characters continue streaming in the
        background.
      </p>
    </div>
  {/if}

  <!-- Loading Overlay -->
  {#if status === 'loading'}
    <div
      class="absolute inset-0 z-30 flex flex-col items-center justify-center bg-[#0d111a]/92 px-6 text-center backdrop-blur-sm"
    >
      <div
        class="w-full max-w-md rounded-2xl border border-primary-6/50 bg-primary-2/85 p-6 shadow-2xl"
      >
        <div
          class="mb-2 inline-flex items-center gap-2 rounded-full border border-primary-6/60 bg-primary-3/60 px-3 py-1 text-[11px] font-medium tracking-wider text-primary-11 uppercase"
        >
          <span class="bg-emerald-400 h-2 w-2 animate-pulse rounded-full"></span>
          Galfus Engine · Browser Transport
        </div>
        <h1 class="mt-2 text-lg font-bold text-primary-12 @md:text-xl">
          Neural Locomotion + Parkour Demo
        </h1>
        <p class="mt-2 text-xs text-primary-11">{stageLabel}</p>

        <div class="mt-4 h-2 w-full overflow-hidden rounded-full bg-primary-4/60">
          <div
            class="bg-emerald-400 h-full rounded-full transition-[width] duration-300 ease-out"
            style:width={`${progressPercent}%`}
          ></div>
        </div>
        <div class="mt-1.5 text-right font-mono text-[11px] text-primary-11">
          {progressPercent}%
        </div>
      </div>
    </div>
  {/if}

  <!-- Error Overlay -->
  {#if status === 'error'}
    <div
      class="absolute inset-0 z-30 flex flex-col items-center justify-center bg-[#0d111a]/95 px-6 text-center"
    >
      <div
        class="border-red-500/40 w-full max-w-md rounded-2xl border bg-primary-2/90 p-6 shadow-2xl"
      >
        <div
          class="bg-red-500/15 text-red-400 mx-auto mb-3 flex h-10 w-10 items-center justify-center rounded-full"
        >
          <span class="icon-[lucide--alert-triangle] text-xl"></span>
        </div>
        <h1 class="text-lg font-bold text-primary-12">Could not start browser demo</h1>
        <p class="mt-2 text-xs leading-relaxed text-primary-11">
          {errorMessage ?? 'This demo requires a browser with WebAssembly and WebGPU support.'}
        </p>
        <div class="mt-5 flex items-center justify-center gap-3">
          <button
            type="button"
            class="text-white rounded-lg bg-primary-9 px-4 py-2 text-xs font-semibold transition-colors hover:bg-primary-10"
            onclick={() => window.location.reload()}
          >
            Retry
          </button>
          <a
            href="/"
            class="rounded-lg border border-primary-6 px-4 py-2 text-xs font-semibold text-primary-12 transition-colors hover:bg-primary-4/60"
          >
            Back to Home
          </a>
        </div>
      </div>
    </div>
  {/if}
</div>
