// The Qwen3.8-Flash-Next Ascend page must keep its A2 PD preset on the
// documented path (Ascend Router + MooncakeConnectorV2) and must tell readers
// which builder rows the Ascend guide does and does not cover. The Variant,
// Frontend, KV Offload, Nodes and Advanced rows are builder-wide controls:
// an overlay cannot hide or disable them, so the page states their scope.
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
  model: { model_id: "Qwen/Qwen3.8-Flash-Next", default_frontend: "rust" },
  features: {
    tool_calling: { args: ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml"] },
    reasoning: { args: ["--reasoning-parser", "qwen3"] },
    spec_decoding: { args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'] },
  },
  opt_in_features: ["spec_decoding"],
  variants: {
    default: { precision: "nvfp4", vram_minimum_gb: 130 },
    fp8: { precision: "fp8", vram_minimum_gb: 250 },
    bf16: { precision: "bf16", vram_minimum_gb: 423 },
  },
  compatible_strategies: ["single_node_tp", "single_node_tep", "single_node_dep", "pd_cluster"],
};

const overlay = read(path.join(recipesDir, "overlays/Qwen/Qwen3.8-Flash-Next.yaml"));
const { recipe, errors } = overlayMerge.applyOverlay(core, overlay,
  { ctx: overlayMerge.resolveScope({ brands: ["Huawei"] }, taxonomy), source: "vllm-ascend" });
assert.deepEqual(errors, []);

const render = (variant, strategy, hwId, nodeCount, pdNodes) => rendering.renderCommand(
  recipe, variant, strategy, hwId, nodeCount,
  rendering.defaultFeaturesFor(recipe, hwId, variant),
  strategies, taxonomy, pdNodes, null, undefined, undefined, true, {});

test("preset scopes pass the renderer's preset validation", () => {
  assert.deepEqual(recipes.validatePresets(recipe, taxonomy, Object.keys(strategies), [],
    strategies.pd_cluster?.connectors || {}), []);
});

test("A2 W4A8 PD renders Ascend Router with MooncakeConnectorV2", () => {
  const result = render("ascend_w4a8", "pd_cluster", "ascend_910b", 2, { prefill: 1, decode: 1 });
  assert.ok(result, "A2 W4A8 PD renders");
  assert.equal(result.preset, "ascend_a2_w4a8_pd");
  assert.equal(result.pd_router, "ascend");
  assert.equal(result.pd_connector, "mooncake_ascend");
  for (const role of ["prefill", "decode"]) {
    const i = result[role].argv.indexOf("--kv-transfer-config");
    assert.ok(i >= 0, `${role} carries --kv-transfer-config`);
    const config = JSON.parse(result[role].argv[i + 1]);
    assert.equal(config.kv_connector, "MooncakeConnectorV2", role);
    assert.ok(!result[role].argv.includes("NixlConnector"), `${role} does not select NIXL`);
  }
});

test("the generated commands and variants keep their Ascend scope", () => {
  const result = render("ascend_w4a8", "pd_cluster", "ascend_910b", 2, { prefill: 1, decode: 1 });
  assert.equal(result.prefill.tp, 4);
  assert.equal(result.prefill.pp, 2);
  assert.equal(result.decode.tp, 2);
  assert.equal(result.decode.dpSize, 4);
  assert.deepEqual(recipe.variants.ascend_w4a8.supported_hardware, ["ascend_910b", "ascend_910c"]);
  assert.deepEqual(recipe.variants.ascend_a5_w4a8_mxfp.supported_hardware, ["ascend_950dt"]);
});

test("the Ascend guide states the builder rows it does not cover", () => {
  const guide = String(recipe.guide || "");
  assert.match(guide, /### What the page selects on Ascend/);
  assert.match(guide, /Variant row lists every checkpoint in the core recipe/);
  assert.match(guide, /selects Ascend Router with `MooncakeConnectorV2`/);
  assert.match(guide, /does not cover that combination on Ascend/);
  assert.match(guide, /KV Offload[\s\S]*not validated on Ascend/);
  assert.match(guide, /Advanced[\s\S]*not validated on Ascend/);
});
