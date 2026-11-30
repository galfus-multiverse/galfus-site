import { type createRuntime, getKey } from '@galfus/engine';
import {
  type ControlAction,
  DEFAULT_CONTROL_BINDINGS,
  formatBindingLabel,
  type InputBinding,
  keyToBinding,
  pointerButtonToBinding,
} from './actions';

export type GalfusRuntime = ReturnType<typeof createRuntime>;

export interface InputManagerConfig {
  /** Tap duration (seconds) below which releasing `sprint` keeps Sprint toggled ON until movement stops. */
  sprintTapThreshold?: number;
  /** Idle duration (seconds) with no directional input before toggled Sprint auto-cancels. */
  sprintIdleCancelSeconds?: number;
  /** Input buffer window (seconds) for Dodge so rapid presses before landing/recovery register cleanly. */
  dodgeBufferSeconds?: number;
  /** Input buffer window (seconds) for Jump so presses right before touchdown register cleanly. */
  jumpBufferSeconds?: number;
}

export interface InputFrame {
  // Directional movement axes (-1..1)
  moveForward: number;
  moveRight: number;

  // Gait state
  isWalking: boolean;
  isRunning: boolean;
  isSprinting: boolean;

  // Buffered / one-shot gameplay actions
  dodgePressed: boolean;
  jumpPressed: boolean;
  interactPressed: boolean;
  dropPressed: boolean;

  // Aim / camera state & deltas
  aimLockHeld: boolean;
  aimLockTogglePressed: boolean;
  mouseCamTogglePressed: boolean;
  camOrbitX: number;
  camOrbitY: number;
  camZoom: number;
  mouseDeltaX: number;
  mouseDeltaY: number;
  scrollDelta: number;

  // System / HUD one-shot triggers
  toggleFootIkPressed: boolean;
  toggleControlModePressed: boolean;
  toggleDebugGizmosPressed: boolean;
  prevCharacterPressed: boolean;
  nextCharacterPressed: boolean;
  pauseOrBackPressed: boolean;
}

const clampVal = (v: number, lo: number, hi: number) => (v < lo ? lo : v > hi ? hi : v);

/**
 * Decoupled, Map-driven Input Manager (zero per-frame GC allocations).
 *
 * Maps physical keyboard/mouse events onto named `ControlAction`s, provides runtime rebinding,
 * implements Tap-to-Dodge / Hold-to-Sprint on `dodgeSprint`, dedicated `walkToggle`,
 * and short input buffering for Dodge and Jump.
 */
export class InputManager {
  private readonly _actionToBindings = new Map<ControlAction, Set<InputBinding>>();
  private readonly _bindingToActions = new Map<InputBinding, Set<ControlAction>>();

  // Active physical bindings & per-action held counts (handles multiple keys bound to one action cleanly)
  private readonly _heldBindings = new Set<InputBinding>();
  private readonly _actionHoldCount = new Map<ControlAction, number>();
  private readonly _justPressed = new Set<ControlAction>();

  // Configurable gesture & buffer timings
  private readonly _sprintTapThreshold: number;
  private readonly _sprintIdleCancelSeconds: number;
  private readonly _dodgeBufferWindow: number;
  private readonly _jumpBufferWindow: number;

  // Gesture state (Hybrid Sprint: Hold OR Tap-Toggle + auto-cancel on idle; Instant on-press Dodge)
  private _walkToggled = false;
  private _sprintToggled = false;
  private _sprintDown = false;
  private _sprintHoldTime = 0;
  private _sprintWasToggledOnPress = false;
  private _idleMoveTimer = 0;
  private _dodgeBuffer = 0;
  private _jumpBuffer = 0;

  // Accumulated pointer deltas (flushed every sampleFrame)
  private _lastPointerX: number | null = null;
  private _lastPointerY: number | null = null;
  private _accumMouseDx = 0;
  private _accumMouseDy = 0;
  private _accumScroll = 0;

  // Reused per-frame output snapshot (zero GC allocations)
  private readonly _frame: InputFrame = {
    moveForward: 0,
    moveRight: 0,
    isWalking: false,
    isRunning: true,
    isSprinting: false,
    dodgePressed: false,
    jumpPressed: false,
    interactPressed: false,
    dropPressed: false,
    aimLockHeld: false,
    aimLockTogglePressed: false,
    mouseCamTogglePressed: false,
    camOrbitX: 0,
    camOrbitY: 0,
    camZoom: 0,
    mouseDeltaX: 0,
    mouseDeltaY: 0,
    scrollDelta: 0,
    toggleFootIkPressed: false,
    toggleControlModePressed: false,
    toggleDebugGizmosPressed: false,
    prevCharacterPressed: false,
    nextCharacterPressed: false,
    pauseOrBackPressed: false,
  };

  constructor(runtime: GalfusRuntime, config: InputManagerConfig = {}) {
    this._sprintTapThreshold = config.sprintTapThreshold ?? 0.22;
    this._sprintIdleCancelSeconds = config.sprintIdleCancelSeconds ?? 0.2;
    this._dodgeBufferWindow = config.dodgeBufferSeconds ?? 0.14;
    this._jumpBufferWindow = config.jumpBufferSeconds ?? 0.12;

    this.resetDefaults();
    this.attachRuntime(runtime);
  }

  /** Restores all bindings to DEFAULT_CONTROL_BINDINGS. */
  resetDefaults(): void {
    this._actionToBindings.clear();
    this._bindingToActions.clear();
    for (const [action, bindings] of DEFAULT_CONTROL_BINDINGS) {
      this.bind(action, bindings);
    }
  }

  /** Adds one or more physical bindings to a named action. */
  bind(action: ControlAction, bindings: readonly InputBinding[]): void {
    let set = this._actionToBindings.get(action);
    if (!set) {
      set = new Set<InputBinding>();
      this._actionToBindings.set(action, set);
    }
    for (const b of bindings) {
      set.add(b);
      let rev = this._bindingToActions.get(b);
      if (!rev) {
        rev = new Set<ControlAction>();
        this._bindingToActions.set(b, rev);
      }
      rev.add(action);
    }
  }

  /** Replaces all bindings for a named action at runtime. */
  rebind(action: ControlAction, bindings: readonly InputBinding[]): void {
    this.unbind(action);
    this.bind(action, bindings);
  }

  /** Removes all bindings for a named action. */
  unbind(action: ControlAction): void {
    const existing = this._actionToBindings.get(action);
    if (!existing) return;
    for (const b of existing) {
      const rev = this._bindingToActions.get(b);
      if (rev) {
        rev.delete(action);
        if (rev.size === 0) this._bindingToActions.delete(b);
      }
    }
    this._actionToBindings.delete(action);
  }

  /** Returns all physical bindings currently assigned to an action. */
  getBindings(action: ControlAction): InputBinding[] {
    const set = this._actionToBindings.get(action);
    return set ? Array.from(set) : [];
  }

  /** Returns a short human-readable primary key label (e.g. 'Shift', 'Alt', 'Space') for HUD hints. */
  getPrimaryLabel(action: ControlAction): string {
    const set = this._actionToBindings.get(action);
    if (!set || set.size === 0) return '?';
    const first = set.values().next().value as InputBinding;
    return formatBindingLabel(first);
  }

  /** Checks whether a named action is currently held down. */
  isActionDown(action: ControlAction): boolean {
    return (this._actionHoldCount.get(action) ?? 0) > 0;
  }

  /** Clears the Dodge input buffer once LocomotionSystem accepts a dodge. */
  consumeDodgeBuffer(): void {
    this._dodgeBuffer = 0;
  }

  /** Clears the Jump input buffer once LocomotionSystem accepts a jump/mantle. */
  consumeJumpBuffer(): void {
    this._jumpBuffer = 0;
  }

  /** Resets accumulated pointer tracking (call when toggling cursor lock). */
  resetPointerDelta(): void {
    this._lastPointerX = null;
    this._lastPointerY = null;
    this._accumMouseDx = 0;
    this._accumMouseDy = 0;
  }

  private attachRuntime(runtime: GalfusRuntime): void {
    runtime.on('keyboard', (ev) => {
      if (ev.type !== 'input') return;
      const binding = keyToBinding(getKey(ev));
      if (ev.state === 'pressed') {
        this.handleBindingPress(binding);
      } else if (ev.state === 'released') {
        this.handleBindingRelease(binding);
      }
    });

    runtime.on('pointer', (ev) => {
      if (ev.type === 'move') {
        let dx = ev.delta[0];
        let dy = ev.delta[1];
        if (dx === 0 && dy === 0 && this._lastPointerX !== null && this._lastPointerY !== null) {
          dx = ev.position[0] - this._lastPointerX;
          dy = ev.position[1] - this._lastPointerY;
        }
        this._lastPointerX = ev.position[0];
        this._lastPointerY = ev.position[1];
        if (dx !== 0 || dy !== 0) {
          this._accumMouseDx += clampVal(dx, -120, 120);
          this._accumMouseDy += clampVal(dy, -120, 120);
        }
      } else if (ev.type === 'button') {
        const binding = pointerButtonToBinding(ev.button);
        if (!binding) return;
        if (ev.state === 'pressed') {
          this.handleBindingPress(binding);
        } else if (ev.state === 'released') {
          this.handleBindingRelease(binding);
        }
      } else if (ev.type === 'scroll') {
        const dy = 'lines' in ev.delta ? ev.delta.lines[1] : ev.delta.pixels[1] * 0.02;
        this._accumScroll += dy;
      }
    });
  }

  private handleBindingPress(binding: InputBinding): void {
    if (this._heldBindings.has(binding)) return;
    this._heldBindings.add(binding);

    const actions = this._bindingToActions.get(binding);
    if (!actions) return;

    for (const action of actions) {
      const prev = this._actionHoldCount.get(action) ?? 0;
      this._actionHoldCount.set(action, prev + 1);
      if (prev === 0) {
        this.onActionPressed(action);
      }
    }
  }

  private handleBindingRelease(binding: InputBinding): void {
    if (!this._heldBindings.has(binding)) return;
    this._heldBindings.delete(binding);

    const actions = this._bindingToActions.get(binding);
    if (!actions) return;

    for (const action of actions) {
      const prev = this._actionHoldCount.get(action) ?? 0;
      const next = Math.max(0, prev - 1);
      this._actionHoldCount.set(action, next);
      if (prev > 0 && next === 0) {
        this.onActionReleased(action);
      }
    }
  }

  private onActionPressed(action: ControlAction): void {
    this._justPressed.add(action);

    if (action === 'sprint') {
      this._sprintDown = true;
      this._sprintHoldTime = 0;
      this._sprintWasToggledOnPress = this._sprintToggled;
      this._walkToggled = false;
    } else if (action === 'dodge') {
      // Instant on-press Dodge/Roll (0ms latency, works seamlessly even mid-Sprint!)
      this._dodgeBuffer = this._dodgeBufferWindow;
    } else if (action === 'walkToggle') {
      this._walkToggled = !this._walkToggled;
      if (this._walkToggled) this._sprintToggled = false;
    } else if (action === 'jump') {
      this._jumpBuffer = this._jumpBufferWindow;
    }
  }

  private onActionReleased(action: ControlAction): void {
    if (action === 'sprint' && this._sprintDown) {
      // Hybrid Sprint: quick tap toggles continuous Sprint ON/OFF; holding sprints while held and stops on release
      if (this._sprintHoldTime < this._sprintTapThreshold) {
        this._sprintToggled = !this._sprintWasToggledOnPress;
      } else {
        this._sprintToggled = false;
      }
      this._sprintDown = false;
      this._sprintHoldTime = 0;
    }
  }

  /**
   * Advances hold/buffer timers and returns the current frame's InputFrame snapshot.
   * Call once per fixed/update tick before LocomotionSystem.update().
   */
  sampleFrame(dt: number): Readonly<InputFrame> {
    const moveForward = (this.isActionDown('moveForward') ? 1 : 0) - (this.isActionDown('moveBackward') ? 1 : 0);
    const moveRight = (this.isActionDown('moveRight') ? 1 : 0) - (this.isActionDown('moveLeft') ? 1 : 0);
    const hasMove = moveForward !== 0 || moveRight !== 0;

    if (this._sprintDown) {
      this._sprintHoldTime += dt;
      this._walkToggled = false;
    }

    // Auto-cancel toggled Sprint once the player stops moving for a brief moment
    if (this._sprintToggled && !this._sprintDown) {
      if (hasMove) {
        this._idleMoveTimer = 0;
      } else {
        this._idleMoveTimer += dt;
        if (this._idleMoveTimer >= this._sprintIdleCancelSeconds) {
          this._sprintToggled = false;
          this._idleMoveTimer = 0;
        }
      }
    } else {
      this._idleMoveTimer = 0;
    }

    const isSprinting = this._sprintDown || this._sprintToggled;
    const isWalking = !isSprinting && this._walkToggled;
    const isRunning = !isSprinting && !isWalking;

    const f = this._frame;
    f.moveForward = moveForward;
    f.moveRight = moveRight;

    f.isWalking = isWalking;
    f.isRunning = isRunning;
    f.isSprinting = isSprinting;

    f.dodgePressed = this._dodgeBuffer > 0;
    f.jumpPressed = this._jumpBuffer > 0;
    f.interactPressed = this._justPressed.has('climbInteract');
    f.dropPressed = this._justPressed.has('climbDrop');

    f.aimLockHeld = this.isActionDown('aimLockHold');
    f.aimLockTogglePressed = this._justPressed.has('aimLockToggle');
    f.mouseCamTogglePressed = this._justPressed.has('mouseCamToggle');

    f.camOrbitX = (this.isActionDown('camOrbitRight') ? 1 : 0) - (this.isActionDown('camOrbitLeft') ? 1 : 0);
    f.camOrbitY = (this.isActionDown('camOrbitUp') ? 1 : 0) - (this.isActionDown('camOrbitDown') ? 1 : 0);
    f.camZoom = (this.isActionDown('camZoomOut') ? 1 : 0) - (this.isActionDown('camZoomIn') ? 1 : 0);

    f.mouseDeltaX = this._accumMouseDx;
    f.mouseDeltaY = this._accumMouseDy;
    f.scrollDelta = this._accumScroll;

    f.toggleFootIkPressed = this._justPressed.has('toggleFootIk');
    f.toggleControlModePressed = this._justPressed.has('toggleControlMode');
    f.toggleDebugGizmosPressed = this._justPressed.has('toggleDebugGizmos');
    f.prevCharacterPressed = this._justPressed.has('prevCharacter');
    f.nextCharacterPressed = this._justPressed.has('nextCharacter');
    f.pauseOrBackPressed = this._justPressed.has('pauseOrBack');

    // Decay buffers & clear per-frame accumulators
    if (this._dodgeBuffer > 0) this._dodgeBuffer = Math.max(0, this._dodgeBuffer - dt);
    if (this._jumpBuffer > 0) this._jumpBuffer = Math.max(0, this._jumpBuffer - dt);
    this._justPressed.clear();
    this._accumMouseDx = 0;
    this._accumMouseDy = 0;
    this._accumScroll = 0;

    return f;
  }
}
