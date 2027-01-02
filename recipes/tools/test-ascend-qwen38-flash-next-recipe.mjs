import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath, pathToFileURL, URLSearchParams } from "node:url";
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

// Only the shared feature surface and the core variants the overlay extends.
const core = {
  meta: { hardware: { b200: "verified" } },
  model: { model_id: "Qwen/Qwen3.8-Flash-Next", default_frontend: "rust" },
  features: {
    tool_calling: { args: ["--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder"] },
    reasoning: { args: ["--reasoning-parser", "qwen3"] },
    spec_decoding: { args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'] },
  },
  variants: {
    default: { precision: "nvfp4", vram_minimum_gb: 130 },
    fp8: { precision: "fp8", vram_minimum_gb: 250 },
    bf16: { precision: "bf16", vram_minimum_gb: 423 },
  },
  compatible_strategies: ["single_node_tp", "single_node_tep", "single_node_dep"],
};

const strategies = Object.fromEntries([...core.compatible_strategies, "pd_cluster"].map((id) => {
  const file = path.join(renderer, "strategies", `${id}.yaml`);
  const strategy = read(file);
  assert.equal(strategy?.name, id, `Expected strategy ${id} in ${file}`);
  return [id, strategy];
}));

const overlay = read(path.join(recipesDir, "overlays/Qwen/Qwen3.8-Flash-Next.yaml"));
const { recipe, errors } = overlayMerge.applyOverlay(core, overlay,
  { ctx: overlayMerge.resolveScope({ brands: ["Huawei"] }, taxonomy), source: "vllm-ascend" });
assert.deepEqual(errors, []);

test("Ascend presets pass renderer validation", () => {
  assert.deepEqual(recipes.validatePresets(recipe, taxonomy, Object.keys(strategies), [],
    strategies.pd_cluster?.connectors || {}), []);
});

// Check the documented defaults in both strategies without requiring
// alternative checkpoints that may no longer be available.
for (const [hardware, variant, single, tp, preset] of [
  ["ascend_910b", "ascend_w4a8", "a2_single_node", 8, "ascend_a2_w4a8_pd"],
  ["ascend_910c", "ascend_w4a8c8", "a3_single_node", 8, "ascend_910c_pd"],
  ["ascend_950dt", "ascend_a5_w4a8c8_mxfp", "a5_single_node", 4, "ascend_950dt_pd"],
]) {
  test(`${hardware} single-node defaults to ${variant} at TP${tp}`, () => {
    const query = new URLSearchParams({ hardware, strategy: "single_node_tp" });
    const { selection, rendering: result } = rendering.resolveSelection(recipe, query, strategies, taxonomy);
    assert.ok(recipe.variants[variant].supported_hardware.includes(hardware));
    assert.equal(selection.hardware, hardware);
    assert.equal(selection.variant, variant);
    assert.equal(selection.frontend, "python");
    assert.equal(result.preset, single);
    const i = result.argv.indexOf("--tensor-parallel-size");
    assert.ok(i >= 0);
    assert.equal(result.argv[i + 1], String(tp));
  });

  test(`${hardware} PD defaults to ${variant} with Ascend Router and MooncakeConnectorV2`, () => {
    const query = new URLSearchParams({ hardware, strategy: "pd_cluster" });
    const { selection, rendering: result } = rendering.resolveSelection(recipe, query, strategies, taxonomy);
    assert.equal(selection.hardware, hardware);
    assert.equal(selection.variant, variant);
    assert.equal(selection.frontend, "python");
    assert.equal(selection.kv_offload, null);
    assert.deepEqual(selection.advanced, []);
    assert.equal(result.preset, preset);
    assert.equal(result.pd_router, "ascend");
    assert.equal(result.pd_connector, "mooncake_ascend");
    for (const role of ["prefill", "decode"]) {
      assert.equal(selection.pd[role].nodes, 1);
      const argv = result[role].argv;
      const i = argv.indexOf("--kv-transfer-config");
      assert.ok(i >= 0, `${role} carries --kv-transfer-config`);
      assert.equal(JSON.parse(argv[i + 1]).kv_connector, "MooncakeConnectorV2", role);
    }
    if (hardware === "ascend_910b") {
      assert.equal(result.prefill.tp, 4);
      assert.equal(result.prefill.pp, 2);
      assert.equal(result.decode.tp, 2);
      assert.equal(result.decode.dpSize, 4);
    }
  });
}

test("the Ascend guide distinguishes shared controls from the A2 preset", () => {
  const guide = recipe.guide.replace(/\s+/g, " ");
  assert.match(guide, /Variant.*NVFP4, FP8 and BF16/);
  assert.match(guide, /W4A8 on A2, W4A8C8 on A3 and W4A8C8-MXFP on 950DT/);
  assert.match(guide, /Frontend.*Python/);
  assert.match(guide, /A2 W4A8.*Nodes.*one per pool/);
  assert.match(guide, /Ascend Router.*PD Router.*Mooncake \(Ascend\).*PD Connector.*MooncakeConnectorV2/);
  assert.match(guide, /does not cover vLLM Router with NIXL/);
  assert.match(guide, /KV Offload.*Off and Advanced empty/);
});
