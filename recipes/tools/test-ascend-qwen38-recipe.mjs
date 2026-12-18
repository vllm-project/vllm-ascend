// The Qwen3.8-27B Ascend page must present one preset per checkpoint and the
// tutorial's qwen3_5_mtp method for BF16. The hardware-wide Python-frontend
// preset used to apply to the W8A8/W8A8C8 variants too, although those declare
// supported_frontends: [python] and rendered the same command, and the BF16
// lane selected the core `mtp` mode whose generic config says "method":"mtp".
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { test } from "node:test";

const { values } = parseArgs({ options: { renderer: { type: "string" } } });
assert.ok(values.renderer, "Pass --renderer PATH.");
const renderer = path.resolve(values.renderer);
const require = createRequire(path.join(renderer, "package.json"));
const yaml = require("js-yaml");
const overlayMerge = await import(pathToFileURL(path.join(renderer, "src/lib/overlay-merge.js")).href);
const recipes = await import(pathToFileURL(path.join(renderer, "src/lib/recipe-presets.js")).href);
const rendering = await import(pathToFileURL(path.join(renderer, "src/lib/recipe-render.js")).href);
const read = (file) => yaml.load(fs.readFileSync(file, "utf8"));
const recipesDir = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const taxonomy = read(path.join(renderer, "taxonomy.yaml"));
const strategies = Object.fromEntries(["strategies", "kv_store"].flatMap((dir) =>
  fs.readdirSync(path.join(renderer, dir)).filter((file) => file.endsWith(".yaml")).map((file) => {
    const strategy = read(path.join(renderer, dir, file));
    return [strategy.name, strategy];
  })));

// Only the shared feature surface and the core variants the overlay extends.
const core = {
  meta: { hardware: { b200: "verified" } },
  model: { model_id: "Qwen/Qwen3.8-27B", default_frontend: "rust" },
  features: {
    tool_calling: { args: ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"] },
    reasoning: { args: ["--reasoning-parser", "qwen3"] },
    spec_decoding: {
      default_mode: "mtp",
      modes: {
        mtp: { variants: ["default", "fp8"], args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'] },
        qwen3_5_mtp: {
          variants: ["ascend_w8a8", "fp8"],
          args: ["--speculative-config", '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}'],
        },
        dflash: { variants: ["default"], args: ["--speculative-config", '{"method":"dflash","num_speculative_tokens":7}'] },
        dspark: { variants: ["default"], args: ["--speculative-config", '{"method":"dspark","num_speculative_tokens":8}'] },
      },
    },
    text_only: { args: ["--language-model-only"] },
    encoder_parallel: { args: ["--mm-encoder-tp-mode", "data"] },
    long_context: { args: ["--max-model-len", "1000000"] },
  },
  opt_in_features: ["spec_decoding", "text_only", "long_context"],
  variants: {
    default: { precision: "bf16", vram_minimum_gb: 67 },
    fp8: { model_id: "Qwen/Qwen3.8-27B-FP8", precision: "fp8", vram_minimum_gb: 38, supported_hardware: ["h100"] },
  },
  compatible_strategies: ["single_node_tp", "pd_cluster"],
};

const overlay = read(path.join(recipesDir, "overlays/Qwen/Qwen3.8-27B.yaml"));
const { recipe, errors } = overlayMerge.applyOverlay(core, overlay,
  { ctx: overlayMerge.resolveScope({ brands: ["Huawei"] }, taxonomy), source: "vllm-ascend" });
assert.deepEqual(errors, []);

const presetKeys = (hwId, variant) => recipes.matchingPresets(recipe, hwId, "single_node_tp", variant)
  .map((preset) => preset.key);

test("preset scopes pass the renderer's preset validation", () => {
  assert.deepEqual(recipes.validatePresets(recipe, taxonomy, Object.keys(strategies), [],
    strategies.pd_cluster?.connectors || {}), []);
});

test("A2 offers one preset per checkpoint, not one per variant and preset", () => {
  const pairs = ["default", "ascend_w8a8", "ascend_w8a8c8"]
    .flatMap((variant) => presetKeys("ascend_910b", variant).map((key) => `${variant}:${key}`));
  assert.deepEqual(pairs.sort(), [
    "ascend_w8a8:ascend_910b_short",
    "ascend_w8a8c8:ascend_a2_w8a8c8",
    "default:ascend_910b_python",
  ].sort());
});

test("W8A8 and W8A8C8 no longer re-offer the Python-frontend preset", () => {
  for (const variant of ["ascend_w8a8", "ascend_w8a8c8"]) {
    assert.ok(!presetKeys("ascend_910b", variant).includes("ascend_910b_python"), variant);
  }
  assert.ok(!presetKeys("ascend_910c", "ascend_w8a8c8").includes("ascend_910c_python"));
  assert.equal(recipes.resolvePresetKey(recipe, "ascend_910b", "single_node_tp", null, "ascend_w8a8"), "baseline");
});

test("the Python-frontend preset still applies where it changes the frontend", () => {
  for (const [hwId, variant] of [["ascend_910b", "default"], ["ascend_910c", "default"],
    ["ascend_950pr", "default"], ["ascend_950pr_8x", "default"], ["ascend_950dt", "default"]]) {
    assert.ok(presetKeys(hwId, variant).includes(`${hwId}_python`), `${hwId} ${variant}`);
  }
  assert.ok(presetKeys("ascend_950pr", "fp8").includes("ascend_950pr_python"));
});

test("BF16 Spec Decoding emits the tutorial's qwen3_5_mtp method on every Ascend profile", () => {
  for (const hwId of ["ascend_910b", "ascend_910c", "ascend_950pr", "ascend_950pr_8x", "ascend_950dt"]) {
    const features = [...rendering.defaultFeaturesFor(recipe, hwId, "default"), "spec_decoding"];
    const result = rendering.renderCommand(recipe, "default", "single_node_tp", hwId, 1, features,
      strategies, taxonomy, null, null, undefined, undefined, true, { linked: new Set(["features"]) });
    assert.ok(result, `${hwId} renders`);
    const i = result.argv.indexOf("--speculative-config");
    assert.ok(i >= 0, `${hwId} carries --speculative-config`);
    assert.equal(JSON.parse(result.argv[i + 1]).method, "qwen3_5_mtp", hwId);
  }
});
