#!/usr/bin/env node
// Fails if @tauri-apps/api and the tauri crate are locked to different
// major.minor versions. The Tauri CLI refuses to build installers then, and
// pull requests do not build installers, so only the release would notice.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

function readProjectFile(name) {
  return readFileSync(fileURLToPath(new URL(`../${name}`, import.meta.url)), "utf8");
}

function majorMinor(version) {
  const [major, minor] = version.split(".");
  return `${major}.${minor}`;
}

const lock = JSON.parse(readProjectFile("package-lock.json"));
const apiVersion = lock.packages?.["node_modules/@tauri-apps/api"]?.version;
const crateVersion = readProjectFile("Cargo.lock").match(/^name = "tauri"\r?\nversion = "([^"]+)"/m)?.[1];

if (!apiVersion || !crateVersion) {
  console.error("Could not find both @tauri-apps/api in package-lock.json and tauri in Cargo.lock.");
  process.exit(1);
}
if (majorMinor(apiVersion) !== majorMinor(crateVersion)) {
  console.error(
    `@tauri-apps/api is ${apiVersion} but the tauri crate is ${crateVersion}. ` +
      "Move them to the same major.minor version together.",
  );
  process.exit(1);
}
console.log(`Tauri versions match: @tauri-apps/api ${apiVersion}, tauri crate ${crateVersion}.`);
