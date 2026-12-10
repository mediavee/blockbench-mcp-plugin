import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { chmod, cp, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { engineSources, locateEngineDir, prepareRenderRuntime } from "./runtime";

/** A stand-in npm that logs its command and "installs" the package the runtime checks for. */
async function fakeNpm(dir: string): Promise<string> {
  if (process.platform === "win32") {
    const path = join(dir, "npm.cmd");
    const probe = "node_modules\\@rendergl\\headless-three-webgpu";
    await Bun.write(path, `@echo off\r\necho %1>>calls.txt\r\nmkdir ${probe} 2>nul\r\necho {}>${probe}\\package.json\r\n`);
    return path;
  }
  const path = join(dir, "npm");
  const probe = "node_modules/@rendergl/headless-three-webgpu";
  await Bun.write(path, `#!/bin/sh\necho "$1" >> calls.txt\nmkdir -p ${probe}\necho {} > ${probe}/package.json\n`);
  await chmod(path, 0o755);
  return path;
}

/** Copies engine sources plus the local repo modules they import into `work`. */
async function stageEngineFixture(work: string): Promise<string> {
  const shipped = locateEngineDir();
  const repoRoot = resolve(shipped, "..", "..", "..");
  const engineDir = join(work, "headless", "render", "engine");
  await cp(shipped, engineDir, { recursive: true });
  await Bun.write(join(work, "headless", "package.json"), await Bun.file(join(shipped, "..", "..", "package.json")).text());
  for (const rel of ["headless/document/molang-eval.ts", "lib/png-codec.ts"]) {
    const dest = join(work, rel);
    await mkdir(dirname(dest), { recursive: true });
    await Bun.write(dest, await Bun.file(join(repoRoot, rel)).text());
  }
  return engineDir;
}

describe("render runtime", () => {
  let work = "";

  beforeEach(async () => {
    work = await mkdtemp(join(tmpdir(), "bb-headless-runtime-"));
  });

  afterEach(async () => {
    await rm(work, { recursive: true, force: true });
  });

  test("engineSources tracks external local dependencies like png-codec.ts", async () => {
    const sources = await engineSources(locateEngineDir());
    expect(sources.some((path) => path.endsWith("png-codec.ts"))).toBe(true);
  });

  test("a lockfile beside the manifest is copied and installed with npm ci; changing external deps rebuilds", async () => {
    const engineDir = await stageEngineFixture(work);
    const home = join(work, "home");
    const npm = await fakeNpm(work);
    const prepare = () => prepareRenderRuntime({ home, engineDir, npm });
    const calls = async () => (await Bun.file(join(home, "calls.txt")).text()).split(/\r?\n/).map((line) => line.trim()).filter(Boolean);

    const cli = await prepare();
    expect(await Bun.file(cli).exists()).toBe(true);
    expect(await calls()).toEqual(["install"]);
    const firstStamp = (await Bun.file(join(home, ".build")).text()).trim();

    // Modifying an external dependency imported by engine/* must invalidate the build stamp without reinstalling npm packages.
    const codecPath = join(work, "lib", "png-codec.ts");
    await Bun.write(codecPath, `${await Bun.file(codecPath).text()}\n// cache-bust\n`);
    await prepare();
    const secondStamp = (await Bun.file(join(home, ".build")).text()).trim();
    expect(secondStamp).not.toBe(firstStamp);
    expect(await calls()).toEqual(["install"]);

    const lock = JSON.stringify({ name: "blockbench-mcp-headless-render", lockfileVersion: 3, packages: {} });
    await Bun.write(join(work, "headless", "package-lock.json"), lock);
    await prepare();
    await prepare();
    expect(await Bun.file(join(home, "package-lock.json")).text()).toBe(lock);
    expect(await calls()).toEqual(["install", "ci"]);
  }, 60_000);
});
