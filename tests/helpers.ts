import type { CommandName, Commands } from "../src/ipc/contract";
import { setTransportForTesting } from "../src/ipc/client";
import {
  createMockBackend,
  type MockBackend,
  type MockBackendOptions,
} from "../src/ipc/mock/backend";
import { exportStore } from "../src/stores/exportStore";
import { bootstrapApp } from "../src/stores/index";
import { libraryStore } from "../src/stores/libraryStore";
import { modelsStore, resetModelDownloadTracking } from "../src/stores/modelsStore";
import { resetPlaybackRuntime } from "../src/stores/playbackStore";
import { sessionStore } from "../src/stores/sessionStore";
import { settingsStore } from "../src/stores/settingsStore";
import { resetSplitTracking } from "../src/stores/splitOutcome";
import { uiStore } from "../src/stores/uiStore";

export interface TestApp {
  backend: MockBackend;
  /** Every notice text shown since the start. */
  notices: string[];
  stop: () => void;
}

/** Starts the stores against a fresh mock backend, as opening the app does. */
export async function startApp(options: MockBackendOptions = {}): Promise<TestApp> {
  libraryStore.reset();
  sessionStore.reset();
  resetPlaybackRuntime();
  resetModelDownloadTracking();
  modelsStore.reset();
  settingsStore.reset();
  resetSplitTracking();
  exportStore.reset();
  uiStore.reset();

  const backend = createMockBackend({ timeScale: 0.02, ...options });
  setTransportForTesting(backend);

  const notices: string[] = [];
  let lastNoticeId = 0;
  const unsubscribe = uiStore.subscribe(() => {
    const { notice } = uiStore.getState();
    if (notice && notice.id !== lastNoticeId) {
      lastNoticeId = notice.id;
      notices.push(notice.text);
    }
  });
  const unlisten = await bootstrapApp();

  return {
    backend,
    notices,
    stop: () => {
      unsubscribe();
      unlisten();
      backend.dispose();
      setTransportForTesting(null);
    },
  };
}

/** Lets one command answer differently, with the rest going to the mock as usual. */
export function overrideCommand<K extends CommandName>(
  backend: MockBackend,
  command: K,
  answer: (
    args: Commands[K]["args"],
    original: () => Promise<Commands[K]["result"]>,
  ) => Promise<Commands[K]["result"]>,
): void {
  const invoke = backend.invoke.bind(backend);
  setTransportForTesting({
    ...backend,
    invoke: (async (cmd: CommandName, args: never) => {
      if (cmd === command) {
        return answer(args as Commands[K]["args"], () => invoke(command, args));
      }
      return invoke(cmd, args);
    }) as MockBackend["invoke"],
  });
}

export function wait(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

/** Waits until `condition` holds, and fails the test if it takes too long. */
export async function waitFor(condition: () => boolean, what: string): Promise<void> {
  const deadline = Date.now() + 3000;
  while (!condition()) {
    if (Date.now() > deadline) throw new Error(`Waited too long for: ${what}`);
    await wait(2);
  }
}
