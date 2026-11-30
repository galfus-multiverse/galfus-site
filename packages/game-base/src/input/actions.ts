export type ControlAction =
  | 'moveForward'
  | 'moveBackward'
  | 'moveLeft'
  | 'moveRight'
  | 'sprint'
  | 'dodge'
  | 'walkToggle'
  | 'jump'
  | 'climbInteract'
  | 'climbDrop'
  | 'aimLockHold'
  | 'aimLockToggle'
  | 'mouseCamToggle'
  | 'camOrbitLeft'
  | 'camOrbitRight'
  | 'camOrbitUp'
  | 'camOrbitDown'
  | 'camZoomIn'
  | 'camZoomOut'
  | 'toggleFootIk'
  | 'toggleControlMode'
  | 'toggleDebugGizmos'
  | 'prevCharacter'
  | 'nextCharacter'
  | 'pauseOrBack';

export type MouseButtonName = 'left' | 'right' | 'middle';
export type InputBinding = `key:${string}` | `mouse:${MouseButtonName}`;

export interface ControlActionMeta {
  label: string;
  category: 'movement' | 'mobility' | 'climb' | 'camera' | 'system';
}

export const CONTROL_ACTION_META: Record<ControlAction, ControlActionMeta> = {
  moveForward: { label: 'Move Forward', category: 'movement' },
  moveBackward: { label: 'Move Backward', category: 'movement' },
  moveLeft: { label: 'Move Left', category: 'movement' },
  moveRight: { label: 'Move Right', category: 'movement' },
  sprint: { label: 'Sprint (Hold or Tap Toggle)', category: 'mobility' },
  dodge: { label: 'Dodge / Roll (Instant)', category: 'mobility' },
  walkToggle: { label: 'Toggle Walk', category: 'mobility' },
  jump: { label: 'Jump / Mantle', category: 'mobility' },
  climbInteract: { label: 'Climb Grab', category: 'climb' },
  climbDrop: { label: 'Climb Drop', category: 'climb' },
  aimLockHold: { label: 'Aim / Lock View (Hold)', category: 'camera' },
  aimLockToggle: { label: 'Aim / Lock View (Toggle)', category: 'camera' },
  mouseCamToggle: { label: 'Mouse Camera + Crosshair', category: 'camera' },
  camOrbitLeft: { label: 'Orbit Camera Left', category: 'camera' },
  camOrbitRight: { label: 'Orbit Camera Right', category: 'camera' },
  camOrbitUp: { label: 'Orbit Camera Up', category: 'camera' },
  camOrbitDown: { label: 'Orbit Camera Down', category: 'camera' },
  camZoomIn: { label: 'Camera Zoom In', category: 'camera' },
  camZoomOut: { label: 'Camera Zoom Out', category: 'camera' },
  toggleFootIk: { label: 'Toggle Foot IK', category: 'system' },
  toggleControlMode: { label: 'Toggle Control Mode', category: 'system' },
  toggleDebugGizmos: { label: 'Toggle Debug Gizmos', category: 'system' },
  prevCharacter: { label: 'Previous Character', category: 'system' },
  nextCharacter: { label: 'Next Character', category: 'system' },
  pauseOrBack: { label: 'Release Cursor / Quit', category: 'system' },
};

/**
 * Default named control table bound into InputManager's Maps.
 * Any action can be rebound at runtime via `input.rebind(action, bindings)`.
 */
export const DEFAULT_CONTROL_BINDINGS: ReadonlyArray<readonly [ControlAction, readonly InputBinding[]]> = [
  ['moveForward', ['key:w']],
  ['moveBackward', ['key:s']],
  ['moveLeft', ['key:a']],
  ['moveRight', ['key:d']],
  ['sprint', ['key:shift', 'key:shiftleft', 'key:shiftright']],
  ['dodge', ['key:alt', 'key:altleft', 'key:altright']],
  ['walkToggle', ['key:x', 'key:capslock']],
  ['jump', ['key:space', 'key: ']],
  ['climbInteract', ['key:e']],
  ['climbDrop', ['key:c', 'key:control', 'key:controlleft']],
  ['aimLockHold', ['mouse:right']],
  ['aimLockToggle', ['key:tab']],
  ['mouseCamToggle', ['key:q']],
  ['camOrbitLeft', ['key:arrowleft']],
  ['camOrbitRight', ['key:arrowright']],
  ['camOrbitUp', ['key:arrowup']],
  ['camOrbitDown', ['key:arrowdown']],
  ['camZoomIn', ['key:=', 'key:+']],
  ['camZoomOut', ['key:-']],
  ['toggleFootIk', ['key:k']],
  ['toggleControlMode', ['key:m']],
  ['toggleDebugGizmos', ['key:g']],
  ['prevCharacter', ['key:pageup']],
  ['nextCharacter', ['key:pagedown', 'key:p']],
  ['pauseOrBack', ['key:escape']],
];

/** Normalizes a Galfus keyboard key name into an InputBinding token. */
export function keyToBinding(key: string): InputBinding {
  return `key:${key.toLowerCase()}`;
}

/** Normalizes a Galfus pointer button identifier into an InputBinding token. */
export function pointerButtonToBinding(button: unknown): InputBinding | null {
  const s = String(button).toLowerCase();
  if (s.includes('secondary') || s.includes('right')) return 'mouse:right';
  if (s.includes('middle') || s.includes('auxiliary')) return 'mouse:middle';
  if (s.includes('primary') || s.includes('left')) return 'mouse:left';
  return null;
}

/** Formats an InputBinding into a short human-readable keycap label for HUD display. */
export function formatBindingLabel(binding: InputBinding): string {
  if (binding.startsWith('mouse:')) {
    const btn = binding.slice(6);
    if (btn === 'right') return 'RMB';
    if (btn === 'left') return 'LMB';
    return 'MMB';
  }
  const key = binding.slice(4);
  if (key === ' ' || key === 'space') return 'Space';
  if (key === 'shift' || key === 'shiftleft' || key === 'shiftright') return 'Shift';
  if (key === 'alt' || key === 'altleft' || key === 'altright') return 'Alt';
  if (key === 'control' || key === 'controlleft' || key === 'controlright') return 'Ctrl';
  if (key === 'capslock') return 'Caps';
  if (key === 'pageup') return 'PgUp';
  if (key === 'pagedown') return 'PgDn';
  if (key === 'escape') return 'Esc';
  if (key === 'tab') return 'Tab';
  return key.length === 1 ? key.toUpperCase() : key;
}
