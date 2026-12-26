// W8A8 and W8A8C8 already require Python. On A2 the frontend preset
// should only select BF16, where it changes the frontend.
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL, URLSearchParams } from "node:url";
import { parseArgs } from "node:util";
import { test } from "node:test";

const { values } = parseArgs({ options: { renderer: { type: "string" } } });
assert.ok(values.renderer, "Pass --renderer PATH.");
const renderer = path.resolve(values.renderer);
const require = createRequire(path.join(renderer, "package.json"));
const yaml = require("js-yaml");
const { applyOverlay, resolveScope } = await import(pathToFileURL(path.join(renderer, "src/lib/overlay-merge.js")).href);
const { matchingPresets } = await import(pathToFileURL(path.join(renderer, "src/lib/recipe-presets.js")).href);
const { resolveSelection } = await import(pathToFileURL(path.join(renderer, "src/lib/recipe-render.js")).href);
const read = (file) => yaml.load(fs.readFileSync(file, "utf8"));
const taxonomy = read(path.join(renderer, "taxonomy.yaml"));
const strategies = Object.fromEntries(["single_node_tp", "pd_cluster"].map((id) =>
  [id, read(path.join(renderer, "strategies", `${id}.yaml`))]));

// Supply the core variants and mode extended by the overlay. Read all
// A2 checkpoints, hardware defaults and presets from the actual recipe.
const core = {
  meta: { hardware: { b200: "verified" } },
  model: { model_id: "Qwen/Qwen3.8-27B", default_frontend: "rust" },
  variants: {
    default: { precision: "bf16", vram_minimum_gb: 67 },
    fp8: { precision: "fp8", vram_minimum_gb: 38, supported_hardware: ["h100"] },
  },
  features: {
    spec_decoding: {
      modes: {
        qwen3_5_mtp: { variants: ["ascend_w8a8", "fp8"], args: ["--speculative-config", '{"method":"qwen3_5_mtp"}'] },
      },
    },
  },
  compatible_strategies: Object.keys(strategies),
};
const overlay = read(new URL("../overlays/Qwen/Qwen3.8-27B.yaml", import.meta.url));
const { recipe, errors } = applyOverlay(core, overlay,
  { ctx: resolveScope({ brands: ["Huawei"] }, taxonomy), source: "vllm-ascend" });
assert.deepEqual(errors, []);

const hardware = "ascend_910b";
const preset = "ascend_910b_python";
const select = (params) => resolveSelection(recipe,
  new URLSearchParams({ hardware, strategy: "single_node_tp", ...params }), strategies, taxonomy).selection;

test("the A2 Python frontend preset selects BF16 and leaves explicit quantized checkpoints intact", () => {
  const linked = select({ preset });
  assert.equal(linked.variant, "default");
  assert.equal(linked.preset, preset);
  assert.equal(linked.frontend, "python");
  for (const variant of ["ascend_w8a8", "ascend_w8a8c8"]) {
    for (const strategy of Object.keys(strategies)) {
      const matches = matchingPresets(recipe, hardware, strategy, variant);
      assert.ok(!matches.some(({ key }) => key === preset), `${strategy} ${variant}`);
    }
    const explicit = select({ preset, variant });
    assert.equal(explicit.variant, variant);
    assert.equal(explicit.frontend, "python");
  }
});

test("A2 defaults to W8A8 Baseline for single-node serving and the measured preset for disaggregation", () => {
  const single = select({});
  assert.equal(single.variant, "ascend_w8a8");
  assert.equal(single.preset, null);
  const int8 = select({ variant: "ascend_w8a8c8" });
  assert.equal(int8.variant, "ascend_w8a8c8");
  assert.equal(int8.preset, null);
  assert.equal(int8.frontend, "python");
  assert.equal(select({ strategy: "pd_cluster" }).preset, "pd_measured");
});
