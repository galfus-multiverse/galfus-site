/**
 * Platform-agnostic asset loader interface for @galfus/game-base (zero Node/Bun dependencies).
 *
 * - Native desktop (`apps/game`): reads from disk via `node:fs/promises` or `Bun.file`.
 * - Browser demo (`apps/main`): fetches over HTTP via `fetch(url)`.
 */
export interface GameAssetLoader {
  readText(path: string): Promise<string>;
  readBinary(path: string): Promise<Uint8Array>;
}

/** Browser-safe default asset loader backed by standard Fetch API. */
export function createFetchAssetLoader(): GameAssetLoader {
  return {
    async readText(path: string): Promise<string> {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`Failed to fetch text asset (${res.status}): ${path}`);
      return res.text();
    },
    async readBinary(path: string): Promise<Uint8Array> {
      const res = await fetch(path);
      if (!res.ok) throw new Error(`Failed to fetch binary asset (${res.status}): ${path}`);
      return new Uint8Array(await res.arrayBuffer());
    },
  };
}
