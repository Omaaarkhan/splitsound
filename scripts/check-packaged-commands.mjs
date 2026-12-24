#!/usr/bin/env node
// Checks that a packaged app still contains the commands of its inline plugins.
//
//   node scripts/check-packaged-commands.mjs [path to the compiled app]
//
// `removeUnusedCommands` in tauri.conf.json leaves out every command that no
// capability allows. It only does so in packaged builds, and an inline plugin
// without its `#![plugin(...)]` attribute loses all of its commands there
// while every test and development build goes on working. The buttons that need
// them then do nothing. Each command has a message of its own, so a missing
// message means a missing command.

import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const COMMANDS = [
  { command: "plugin:dialog|open", text: "Couldn't open the file picker." },
  {
    command: "plugin:drag|start_drag",
    text: "Only stems prepared by SplitSound can be dragged out.",
  },
];

function defaultApp() {
  const name = process.platform === "win32" ? "splitsound-desktop.exe" : "splitsound-desktop";
  return path.join(root, "target", "release", name);
}

const app = process.argv[2] ?? defaultApp();
if (!existsSync(app)) {
  console.error(`There is no compiled app at ${app}.`);
  process.exit(1);
}

const contents = readFileSync(app);
const missing = COMMANDS.filter(({ text }) => !contents.includes(text));
for (const { command } of missing) {
  console.error(`${command} is missing from ${app}.`);
}
if (missing.length > 0) process.exit(1);
console.log(`All ${COMMANDS.length} plugin commands are in ${app}.`);
