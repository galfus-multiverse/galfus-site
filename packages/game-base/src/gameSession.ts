import {
  type Camera2DComponent,
  type Model2DComponent,
  type Model3DComponent,
  quat,
} from '@galfus/engine';
import { loadGltfAsset } from '@galfus/gltf-loader';
import { createUi, UiButton, type UiStyle } from '@galfus/ui';
import { createFetchAssetLoader, type GameAssetLoader } from './assetLoader';
import { DebugGizmoOverlay } from './debug/debugGizmos';
import { type GalfusRuntime, InputManager } from './input';
import {
  ActionClipLibrary,
  clamp,
  type ControlMode,
  DEFAULT_CHARACTER_HEIGHT,
  FootIkSolver,
  HumanoidRig,
  LocomotionSystem,
  MotionNeuralModels,
} from './locomotion';
import { createParkourArena } from './world/arena';

export interface CharacterRosterEntry {
  label: string;
  /** Relative path under `assetBasePath` (e.g. `models/character.glb`). */
  relativePath: string;
}

export const DEFAULT_CHARACTER_ROSTER: readonly CharacterRosterEntry[] = [
  { label: 'Mannequin', relativePath: 'models/character.glb' },
  { label: 'Alien', relativePath: 'models/alien_base.glb' },
  { label: 'Anime Boy (VRM)', relativePath: 'models/anime_boy.glb' },
  { label: 'Anime Girl', relativePath: 'models/anime_girl.glb' },
  { label: 'Alien Cat', relativePath: 'models/alien_cat.glb' },
  { label: 'VRChat Pawp', relativePath: 'models/vrchat_pawp.glb' },
];

export interface GameSessionProgress {
  stage: string;
  current: number;
  total: number;
}

export interface GameSessionOptions {
  /** Base path or URL containing `models/` and `neural/` folders (no trailing slash). */
  assetBasePath: string;
  /** Platform asset loader (Node/Bun fs in desktop app, fetch in browser demo). */
  assetLoader?: GameAssetLoader;
  /** Optional HTML canvas element ID for browser transports (`@galfus/transport-browser`). */
  canvasId?: string;
  /** Optional window title (used by native desktop shell). */
  windowTitle?: string;
  /** Initial window / viewport size [width, height]. */
  windowSize?: [number, number];
  /** Optional custom character roster (defaults to all 6 normalized characters). */
  characters?: readonly CharacterRosterEntry[];
  /** Whether to call `runtime.start()` automatically (default true). */
  autoStart?: boolean;
  /** Whether pressing Escape when cursor is unlocked stops the runtime (default true). */
  stopOnEscape?: boolean;
  /** Whether to capture Tab key focus inside the window (useful in browser demos). */
  captureTab?: boolean;
  /**
   * When true, starts the session as soon as the first character loads and streams the
   * remaining roster characters in the background.
   */
  lazyLoadRoster?: boolean;
  /** Optional progress callback during asset initialization. */
  onProgress?: (progress: GameSessionProgress) => void;
}

const BTN_IDLE_STYLE: UiStyle = {
  backgroundColor: [0.14, 0.17, 0.25, 0.92],
  borderColor: [0.28, 0.34, 0.48, 0.9],
  borderWidth: [1, 1, 1, 1],
  borderRadius: [8, 8, 8, 8],
  color: [0.88, 0.91, 0.97, 1.0],
};

const BTN_ACTIVE_STYLE: UiStyle = {
  backgroundColor: [0.16, 0.44, 0.36, 0.98],
  borderColor: [0.35, 0.88, 0.72, 1.0],
  borderWidth: [2, 2, 2, 2],
  borderRadius: [8, 8, 8, 8],
  color: [1.0, 1.0, 1.0, 1.0],
};

function joinAsset(base: string, rel: string): string {
  const cleanBase = base.endsWith('/') ? base.slice(0, -1) : base;
  const cleanRel = rel.startsWith('/') ? rel.slice(1) : rel;
  return `${cleanBase}/${cleanRel}`;
}

/**
 * Bootstraps the complete Galfus 3D Neural Locomotion + Parkour Arena session on any
 * Galfus Engine runtime (desktop `@galfus/transport-bun` or browser web transport).
 */
export async function startGameSession(
  runtime: GalfusRuntime,
  options: GameSessionOptions,
): Promise<{ stop: () => void }> {
  const assetLoader = options.assetLoader ?? createFetchAssetLoader();
  const basePath = options.assetBasePath;
  const windowSize: [number, number] = options.windowSize ?? [1280, 720];
  const roster = options.characters ?? DEFAULT_CHARACTER_ROSTER;

  const realm3d = runtime.createRealm3D();
  const windowId = runtime.platform.window.create({
    title: options.windowTitle ?? 'galfus-game — Neural Locomotion + Foot IK',
    size: windowSize,
    resizable: true,
    canvasId: options.canvasId,
  });
  if (options.captureTab) {
    runtime.platform.window.setTabCapture(windowId, true);
  }
  const targetId = runtime.multiverse.createTarget({
    kind: { type: 'window', windowId },
  });

  // Camera
  let camYaw = 0;
  let camPitch = 0.28;
  let camDistance = 5.0;
  const camTarget: [number, number, number] = [0, 1.0, 0];

  const computeOrbitPosition = (): [number, number, number] => {
    const horiz = Math.cos(camPitch) * camDistance;
    return [
      camTarget[0] + Math.sin(camYaw) * horiz,
      camTarget[1] + Math.sin(camPitch) * camDistance,
      camTarget[2] + Math.cos(camYaw) * horiz,
    ];
  };

  const camera = realm3d.createCamera(
    { fovY: 50, near: 0.1, far: 150, cameraSlot: 1 },
    { position: computeOrbitPosition() },
  );
  realm3d.setCameraLookAt(camera, { target: camTarget, up: [0, 1, 0] });

  // Sun + Fill lights
  const sunQuat = quat.create();
  const sunYawQ = quat.create();
  const sunPitchQ = quat.create();
  quat.setAxisAngle(sunYawQ, [0, 1, 0], Math.PI * 0.25);
  quat.setAxisAngle(sunPitchQ, [1, 0, 0], -0.92);
  quat.multiply(sunQuat, sunYawQ, sunPitchQ);
  const sunOffset: [number, number, number] = [18, 30, 18];

  const sunLightEntity = realm3d.createLight(
    { kind: 'directional', color: [1.0, 0.96, 0.9], intensity: 2.8, range: 95, castShadow: true },
    { position: sunOffset, rotation: [sunQuat[0], sunQuat[1], sunQuat[2], sunQuat[3]] },
  );
  const sunLightModel = realm3d.world.getComponent<Model3DComponent>(sunLightEntity, 'Model3D');

  realm3d.createLight(
    { kind: 'point', color: [0.45, 0.65, 1.0], intensity: 2.0, range: 25, castShadow: false },
    { position: [-6, 4, -6] },
  );

  // Arena floor, parkour platforms, staircase, ramps, climb wall & vertical ladders
  const arena = createParkourArena(realm3d);
  const { getGroundHeight } = arena;

  let stopped = false;
  const lazyLoadRoster = options.lazyLoadRoster ?? false;
  const totalInitialSteps = 1 + (lazyLoadRoster ? 1 : roster.length);
  const reportProgress = (stage: string, current: number) => {
    options.onProgress?.({ stage, current, total: totalInitialSteps });
  };

  // Load Trained Neural Network (PhaseNet) and Action Clips via platform-agnostic GameAssetLoader
  reportProgress('Loading neural locomotion weights...', 0);
  const [neuralModels, actionClips] = await Promise.all([
    MotionNeuralModels.load(
      joinAsset(basePath, 'neural/motion-nn.json'),
      joinAsset(basePath, 'neural/motion-nn.bin'),
      assetLoader,
    ),
    ActionClipLibrary.load(
      joinAsset(basePath, 'neural/action-clips.json'),
      joinAsset(basePath, 'neural/action-clips.bin'),
      assetLoader,
    ),
  ]);
  reportProgress('Neural locomotion weights loaded', 1);
  console.log(
    `Loaded Phase-Conditioned Neural Network (${neuralModels.manifest.architecture}, ${neuralModels.manifest.numJoints} canonical joints) + ${actionClips.manifest.clips.length} action clips.`,
  );

  const charRigs: Array<{ label: string; rig: HumanoidRig }> = [];
  const loadCharacterEntry = async (entry: CharacterRosterEntry, isFirst: boolean) => {
    const fullPath = joinAsset(basePath, entry.relativePath);
    try {
      const bytes = await assetLoader.readBinary(fullPath);
      if (stopped) return false;
      const factory = await loadGltfAsset(realm3d, bytes);
      if (stopped) return false;
      const inst = factory.instantiate({
        transform: {
          position: [0, 0, 0],
          rotation: [0, 0, 0, 1],
          scale: isFirst ? [1, 1, 1] : [0, 0, 0],
        },
      });
      const ap = realm3d.world.getComponent<{ stop(): void } & { readonly type: string }>(
        inst.rootEntityId,
        'AnimationPlayer3D',
      );
      ap?.stop();
      const rig = await HumanoidRig.fromGlb(
        realm3d,
        inst,
        bytes,
        neuralModels.manifest.jointNames,
        neuralModels.manifest.hipsJointIndex,
        neuralModels.manifest.sourceRig,
        assetLoader,
        fullPath,
      );
      rig.setTargetHeight(DEFAULT_CHARACTER_HEIGHT);
      rig.setVisible(isFirst);
      charRigs.push({ label: entry.label, rig });
      return true;
    } catch (err) {
      console.warn(`[CharacterLoader] Skipping ${entry.label} (${fullPath}):`, err);
      return false;
    }
  };

  let nextRosterIndex = 0;
  for (let i = 0; i < roster.length; i++) {
    const entry = roster[i]!;
    const isFirst = charRigs.length === 0;
    reportProgress(`Loading character: ${entry.label}...`, 1 + i);
    const loaded = await loadCharacterEntry(entry, isFirst);
    nextRosterIndex = i + 1;
    if (lazyLoadRoster && loaded) {
      break;
    }
  }
  reportProgress('Ready', totalInitialSteps);
  if (charRigs.length === 0) {
    throw new Error('No valid normalized characters could be loaded.');
  }

  let activeCharIdx = 0;
  const footIk = new FootIkSolver(charRigs[0]!.rig);
  const debugGizmos = new DebugGizmoOverlay(realm3d, arena);

  runtime.multiverse.createInvocation({
    realmId: realm3d.realmId,
    targetId,
    cameraSlot: 1,
    zIndex: 0,
    clearColor: [0.05, 0.07, 0.11, 1.0],
  });

  // HUD overlay (@galfus/ui) + center Crosshair (mira) in Realm2D
  const realm2d = runtime.createRealm2D();
  // Full ambient lighting so the 2D HUD and crosshair render at true sRGB colors without dark attenuation
  realm2d.setShadowConfig({ ambient: 1.0 });
  const cam2d = realm2d.createCamera(
    { cameraSlot: 1, orthoScale: windowSize[1] },
    { position: [0, 0] },
  );
  runtime.multiverse.createInvocation({
    realmId: realm2d.realmId,
    targetId,
    cameraSlot: 1,
    zIndex: 10,
  });

  const crossMat = realm2d.createMaterial({ baseColor: [0.95, 0.98, 1.0, 0.9] });
  const crossDotMat = realm2d.createMaterial({ baseColor: [0.25, 0.95, 0.82, 0.95] });
  const crossParts = [
    {
      eid: realm2d.createSprite(
        { materialId: crossDotMat, dimensions: [4, 4] },
        { position: [0, 0], scale: [0, 0], zLayer: 50 },
      ),
      dx: 0,
      dy: 0,
    },
    {
      eid: realm2d.createSprite(
        { materialId: crossMat, dimensions: [10, 2] },
        { position: [-10, 0], scale: [0, 0], zLayer: 50 },
      ),
      dx: -1,
      dy: 0,
    },
    {
      eid: realm2d.createSprite(
        { materialId: crossMat, dimensions: [10, 2] },
        { position: [10, 0], scale: [0, 0], zLayer: 50 },
      ),
      dx: 1,
      dy: 0,
    },
    {
      eid: realm2d.createSprite(
        { materialId: crossMat, dimensions: [2, 10] },
        { position: [0, -10], scale: [0, 0], zLayer: 50 },
      ),
      dx: 0,
      dy: -1,
    },
    {
      eid: realm2d.createSprite(
        { materialId: crossMat, dimensions: [2, 10] },
        { position: [0, 10], scale: [0, 0], zLayer: 50 },
      ),
      dx: 0,
      dy: 1,
    },
  ].map((p) => ({
    ...p,
    model: realm2d.world.getComponent<Model2DComponent>(p.eid, 'Model2D'),
  }));

  const input = new InputManager(runtime);
  let mouseCameraEnabled = false;
  let rmbHeld = false;
  let latestGaitTag: 'WALK' | 'RUN' | 'SPRINT' = 'RUN';

  const updateCrosshairVisual = () => {
    const gap = rmbHeld ? 8 : 13;
    for (const p of crossParts) {
      if (!p.model) continue;
      if (!mouseCameraEnabled) {
        p.model.setScale(0, 0);
      } else {
        p.model.setPosition(p.dx * gap, p.dy * gap);
        p.model.setScale(1, 1);
      }
    }
  };

  const panelW = 304;
  const panelH = 374;
  const computePanelPos = (w: number, h: number): [number, number] => [
    -w / 2 + panelW / 2 + 20,
    h / 2 - panelH / 2 - 20,
  ];

  const ui = createUi(runtime);
  const rootCtx = ui.createComponentRoot(realm2d, {
    width: panelW,
    height: panelH,
    windowId,
    transform: { position: computePanelPos(windowSize[0], windowSize[1]) },
    panel: {
      backgroundColor: [0.07, 0.09, 0.15, 0.88],
      borderColor: [0.3, 0.34, 0.56, 0.92],
      borderWidth: [1, 1, 1, 1],
      borderRadius: [12, 12, 12, 12],
    },
    layout: { direction: 'column', padding: [14, 14, 14, 14], gap: [7, 7] },
  });

  rootCtx.root.addText('NEURAL LOCOMOTION + FOOT IK', 13, { color: [0.74, 0.66, 1.0, 1.0] });
  const clipText = rootCtx.root.addText('[PFNN] Phase 0 deg | 0.0 m/s', 12, {
    color: [0.92, 0.95, 1.0, 1.0],
  });
  const infoText = rootCtx.root.addText('Infer: 0.00ms | L: ON  R: ON', 11, {
    color: [0.68, 0.82, 0.96, 1.0],
  });

  let controlMode: ControlMode = 'beacon';
  let strafeMode = false;
  const btnWidth = { type: 'exact' as const, value: panelW - 28 };

  const toggleMouseCamera = (next?: boolean) => {
    mouseCameraEnabled = next ?? !mouseCameraEnabled;
    input.resetPointerDelta();
    if (mouseCameraEnabled) {
      runtime.platform.window.setCursorGrab(windowId, 'locked');
      runtime.platform.window.setCursorVisible(windowId, false);
    } else {
      rmbHeld = false;
      runtime.platform.window.setCursorGrab(windowId, 'none');
      runtime.platform.window.setCursorVisible(windowId, true);
      runtime.platform.window.setCursorIcon(windowId, 'default');
    }
    updateCrosshairVisual();
    syncButtons();
  };

  const mouseCamBtn = new UiButton(rootCtx.root, {
    label: 'Mouse Cam + Mira: OFF (Q)',
    style: BTN_IDLE_STYLE,
    layout: { width: btnWidth, minHeight: 30 },
    onActivate: () => toggleMouseCamera(),
  });

  const ikBtn = new UiButton(rootCtx.root, {
    label: 'Foot IK (twoBone): ON (K)',
    style: BTN_ACTIVE_STYLE,
    layout: { width: btnWidth, minHeight: 30 },
    onActivate: () => {
      footIk.enabled = !footIk.enabled;
      syncButtons();
    },
  });

  const modeBtn = new UiButton(rootCtx.root, {
    label: 'Mode: Beacon Chase (M)',
    style: BTN_ACTIVE_STYLE,
    layout: { width: btnWidth, minHeight: 30 },
    onActivate: () => {
      controlMode = controlMode === 'beacon' ? 'direct' : 'beacon';
      syncButtons();
    },
  });

  const viewBtn = new UiButton(rootCtx.root, {
    label: 'View: Free (RMB / Tab)',
    style: BTN_IDLE_STYLE,
    layout: { width: btnWidth, minHeight: 30 },
    onActivate: () => {
      strafeMode = !strafeMode;
      syncButtons();
    },
  });

  const gizmoBtn = new UiButton(rootCtx.root, {
    label: 'Debug Gizmos: OFF (G)',
    style: BTN_IDLE_STYLE,
    layout: { width: btnWidth, minHeight: 30 },
    onActivate: () => {
      debugGizmos.enabled = !debugGizmos.enabled;
      syncButtons();
    },
  });

  const switchCharacter = (delta = 1) => {
    charRigs[activeCharIdx]!.rig.setVisible(false);
    activeCharIdx = (activeCharIdx + delta + charRigs.length) % charRigs.length;
    const next = charRigs[activeCharIdx]!;
    next.rig.setVisible(true);
    neuralMatcher.bindRig(next.rig);
    syncButtons();
  };

  const charBtn = new UiButton(rootCtx.root, {
    label: `Char 1/${charRigs.length}: ${charRigs[0]!.label} (PgUp/PgDn)`,
    style: BTN_ACTIVE_STYLE,
    layout: { width: btnWidth, minHeight: 30 },
    onActivate: () => switchCharacter(1),
  });

  rootCtx.root.addText(
    `${input.getPrimaryLabel('sprint')}: Sprint | ${input.getPrimaryLabel('dodge')}: Dodge | ${input.getPrimaryLabel('walkToggle')}: Walk | ${input.getPrimaryLabel('jump')}: Jump | ${input.getPrimaryLabel('climbInteract')}: Climb`,
    10,
    { color: [0.62, 0.68, 0.8, 0.95] },
  );

  const syncButtons = () => {
    const effectiveStrafe = rmbHeld || strafeMode;
    mouseCamBtn.setLabel(
      mouseCameraEnabled ? 'Mouse Cam + Mira: ON (Q)' : 'Mouse Cam + Mira: OFF (Q)',
    );
    mouseCamBtn.setStyle(mouseCameraEnabled ? BTN_ACTIVE_STYLE : BTN_IDLE_STYLE);
    ikBtn.setLabel(footIk.enabled ? 'Foot IK (twoBone): ON (K)' : 'Foot IK (twoBone): OFF (K)');
    ikBtn.setStyle(footIk.enabled ? BTN_ACTIVE_STYLE : BTN_IDLE_STYLE);
    modeBtn.setLabel(controlMode === 'beacon' ? 'Mode: Beacon Chase (M)' : 'Mode: Direct WASD (M)');
    modeBtn.setStyle(controlMode === 'beacon' ? BTN_ACTIVE_STYLE : BTN_IDLE_STYLE);
    viewBtn.setLabel(effectiveStrafe ? 'View: Locked / Aim (RMB)' : 'View: Free (RMB / Tab)');
    viewBtn.setStyle(effectiveStrafe ? BTN_ACTIVE_STYLE : BTN_IDLE_STYLE);
    gizmoBtn.setLabel(debugGizmos.enabled ? 'Debug Gizmos: ON (G)' : 'Debug Gizmos: OFF (G)');
    gizmoBtn.setStyle(debugGizmos.enabled ? BTN_ACTIVE_STYLE : BTN_IDLE_STYLE);
    charBtn.setLabel(
      `Char ${activeCharIdx + 1}/${charRigs.length}: ${charRigs[activeCharIdx]!.label} (PgUp/PgDn)`,
    );
    rootCtx.flush();
  };
  rootCtx.flush();

  const uiModel = realm2d.world.getComponent<Model2DComponent>(rootCtx.handle.entityId, 'Model2D');
  const cam2dComp = realm2d.world.getComponent<Camera2DComponent>(cam2d.entityId, 'Camera2D');
  runtime.on('window', (ev) => {
    if (ev.type === 'resized') {
      if (cam2dComp) {
        cam2dComp.desc.orthoScale = ev.height;
        cam2dComp.isDirty = true;
      }
      if (uiModel) {
        const [x, y] = computePanelPos(ev.width, ev.height);
        uiModel.setPosition(x, y);
      }
    }
  });

  const neuralMatcher = new LocomotionSystem(
    charRigs[0]!.rig,
    neuralModels,
    footIk,
    (snap) => {
      const stateTag = snap.climbState
        ? snap.climbState
        : snap.airState === 'grounded'
          ? 'PFNN'
          : snap.airState.toUpperCase();
      clipText.setText(`[${stateTag}] ${latestGaitTag} | ${snap.speed.toFixed(1)} m/s`);
      infoText.setText(
        `Infer: ${snap.inferenceMs.toFixed(2)}ms | L:${snap.leftContact ? 'ON' : '--'} R:${snap.rightContact ? 'ON' : '--'}`,
      );
      rootCtx.flush();
    },
    actionClips,
    arena,
  );

  neuralMatcher.setBeaconPosition(0, -3.5);

  const cameraModel = realm3d.world.getComponent<Model3DComponent>(camera.entityId, 'Model3D');

  realm3d.world.addSystem('update', (_world, { dt }) => {
    const f = input.sampleFrame(dt);

    if (f.pauseOrBackPressed) {
      if (mouseCameraEnabled) {
        toggleMouseCamera(false);
      } else if (options.stopOnEscape !== false) {
        runtime.stop();
      }
    }
    if (f.mouseCamTogglePressed) toggleMouseCamera();
    if (f.toggleFootIkPressed) {
      footIk.enabled = !footIk.enabled;
      syncButtons();
    }
    if (f.toggleControlModePressed) {
      controlMode = controlMode === 'beacon' ? 'direct' : 'beacon';
      syncButtons();
    }
    if (f.aimLockTogglePressed) {
      strafeMode = !strafeMode;
      syncButtons();
    }
    if (f.toggleDebugGizmosPressed) {
      debugGizmos.enabled = !debugGizmos.enabled;
      syncButtons();
    }
    if (f.prevCharacterPressed) switchCharacter(-1);
    if (f.nextCharacterPressed) switchCharacter(1);
    if (f.aimLockHeld !== rmbHeld) {
      rmbHeld = f.aimLockHeld;
      updateCrosshairVisual();
      syncButtons();
    }

    if (mouseCameraEnabled && (f.mouseDeltaX !== 0 || f.mouseDeltaY !== 0)) {
      camYaw -= f.mouseDeltaX * 0.0045;
      camPitch = clamp(camPitch + f.mouseDeltaY * 0.0038, 0.08, 1.15);
    }
    if (f.scrollDelta !== 0) {
      camDistance = clamp(camDistance - f.scrollDelta * 0.45, 2.2, 11.0);
    }
    if (f.camOrbitX !== 0) camYaw += f.camOrbitX * 2.0 * dt;
    if (f.camOrbitY !== 0) camPitch = clamp(camPitch + f.camOrbitY * 1.2 * dt, 0.08, 1.15);
    if (f.camZoom !== 0) camDistance = clamp(camDistance + f.camZoom * 3.0 * dt, 2.2, 11.0);

    const fwdX = -Math.sin(camYaw);
    const fwdZ = -Math.cos(camYaw);
    const rightX = Math.cos(camYaw);
    const rightZ = -Math.sin(camYaw);

    const moveX = fwdX * f.moveForward + rightX * f.moveRight;
    const moveZ = fwdZ * f.moveForward + rightZ * f.moveRight;

    latestGaitTag = f.isSprinting ? 'SPRINT' : f.isWalking ? 'WALK' : 'RUN';
    const effectiveStrafeMode = rmbHeld || strafeMode;

    neuralMatcher.update(dt, {
      moveX,
      moveZ,
      cameraForwardYaw: Math.atan2(fwdX, fwdZ),
      run: f.isRunning,
      sprint: f.isSprinting,
      strafeMode: effectiveStrafeMode,
      controlMode,
      jumpPressed: f.jumpPressed,
      dodgePressed: f.dodgePressed,
      interactPressed: f.interactPressed,
      dropPressed: f.dropPressed,
      climbUp: f.moveForward,
      climbRight: f.moveRight,
    });
    if (neuralMatcher.consumedDodge) input.consumeDodgeBuffer();
    if (neuralMatcher.consumedJump) input.consumeJumpBuffer();

    const [cx, cy, cz] = neuralMatcher.position;
    const [bx, , bz] = neuralMatcher.beaconPosition;
    debugGizmos.update(
      footIk,
      cx,
      cy,
      cz,
      neuralMatcher.yaw,
      bx,
      bz,
      neuralMatcher.trajectoryWorld,
      getGroundHeight,
    );

    if (sunLightModel) {
      const shadowCenterX = cx + fwdX * 8;
      const shadowCenterZ = cz + fwdZ * 8;
      sunLightModel.setPosition(
        Math.round(shadowCenterX * 2) / 2 + sunOffset[0],
        sunOffset[1] + cy,
        Math.round(shadowCenterZ * 2) / 2 + sunOffset[2],
      );
    }

    const alpha = Math.min(1, 8 * dt);
    camTarget[0] += (cx - camTarget[0]) * alpha;
    camTarget[1] += (cy + 1.05 - camTarget[1]) * alpha;
    camTarget[2] += (cz - camTarget[2]) * alpha;
    if (cameraModel) {
      const pos = computeOrbitPosition();
      cameraModel.setPosition(pos[0], pos[1], pos[2]);
      realm3d.setCameraLookAt(camera, {
        target: [camTarget[0], camTarget[1], camTarget[2]],
        up: [0, 1, 0],
      });
    }
  });

  if (options.autoStart !== false) {
    runtime.start();
  }

  if (lazyLoadRoster && nextRosterIndex < roster.length) {
    void (async () => {
      for (let i = nextRosterIndex; i < roster.length; i++) {
        if (stopped) return;
        const loaded = await loadCharacterEntry(roster[i]!, false);
        if (stopped) return;
        if (loaded) {
          syncButtons();
        }
      }
    })();
  }

  return {
    stop: () => {
      if (stopped) return;
      stopped = true;
      if (mouseCameraEnabled) {
        try {
          runtime.platform.window.setCursorGrab(windowId, 'none');
          runtime.platform.window.setCursorVisible(windowId, true);
        } catch {
          // Ignore if transport is already tearing down
        }
      }
      runtime.stop();
    },
  };
}
