import { readFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRuntime } from '@galfus/engine';
import { type GameAssetLoader, startGameSession } from '@galfus/game-base';
import { createBunTransport } from '@galfus/transport-bun';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ASSETS_DIR = resolve(__dirname, '../../../packages/game-base/assets');

const fsAssetLoader: GameAssetLoader = {
  readText: (path: string) => readFile(path, 'utf-8'),
  readBinary: async (path: string) => {
    const buf = await readFile(path);
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  },
};

async function main() {
  const transport = createBunTransport();
  const runtime = createRuntime(transport);

  console.log('\n=== Galfus Game (Native Desktop) ===');
  console.log('  [Q]                Toggle Mouse Camera + Crosshair (Mira)');
  console.log('  [Right Click]      Hold for Locked / Aim View (release = Free View)');
  console.log('  [W/A/S/D]          Move (Default: Slow Run)');
  console.log('  [Shift Hold / Tap] Hold: Sprint | Quick Tap: Sprint Toggle (auto-off on stop)');
  console.log('  [Alt]              Instant Dodge / Roll (works mid-Sprint!)');
  console.log('  [X / CapsLock]     Toggle Walk <-> Run');
  console.log('  [Space]            Jump / Running Jump / Big Jump / Ledge Mantle');
  console.log('  [E / C]            Climb Grab | Climb Drop');
  console.log('  [PgUp / PgDn / P]  Switch Character (6 normalized models)');
  console.log('  [G / K / M]        Debug Gizmos | Foot IK | Beacon/Direct');
  console.log('  [Scroll / Arrows]  Zoom & Orbit camera');
  console.log('  [Esc]              Unlock Mouse (1st) / Quit (2nd)\n');

  await startGameSession(runtime, {
    assetBasePath: ASSETS_DIR,
    assetLoader: fsAssetLoader,
    windowTitle: 'galfus-game — Neural Locomotion + Foot IK',
    windowSize: [1280, 720],
  });
}

main().catch(console.error);
