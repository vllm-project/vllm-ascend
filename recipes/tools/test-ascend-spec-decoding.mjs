// Qwen3.6-27B once selected MTP on A2 while the overlay blocked its only
// eligible mode. The builder showed it as enabled but emitted no config.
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
const overlayMerge = await import(pathToFileURL(path.join(renderer, "src/lib/overlay-merge.js")).href);
const { resolveSelection } = await import(pathToFileURL(path.join(renderer, "src/lib/recipe-render.js")).href);
const read = (file) => yaml.load(fs.readFileSync(file, "utf8"));
const taxonomy = read(path.join(renderer, "taxonomy.yaml"));
const strategies = { single_node_tp: read(path.join(renderer, "strategies/single_node_tp.yaml")) };

// Preserve the core's opt-in and eager defaults so missing Ascend overrides
// are observable. The actual checkpoints and presets come from the overlay.
const core = {
  meta: { hardware: { b200: "verified" } },
  model: { model_id: "Qwen/Qwen3.6-27B", default_frontend: "rust" },
  features: {
    spec_decoding: {
      default_mode: "mtp",
      modes: {
        mtp: { variants: ["default"], args: ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'] },
        qwen3_5_mtp: {
          variants: ["ascend_w8a8", "ascend_w8a8_mxfp8"],
          args: ["--speculative-config", '{"method":"qwen3_5_mtp","num_speculative_tokens":3,"enforce_eager":true}'],
        },
      },
    },
  },
  opt_in_features: ["spec_decoding"],
  variants: { default: { precision: "bf16", vram_minimum_gb: 65, supported_hardware: ["b200"] } },
  compatible_strategies: ["single_node_tp"],
};
const overlay = read(new URL("../overlays/Qwen/Qwen3.6-27B.yaml", import.meta.url));
const { recipe, errors } = overlayMerge.applyOverlay(core, overlay,
  { ctx: overlayMerge.resolveScope({ brands: ["Huawei"] }, taxonomy), source: "vllm-ascend" });
assert.deepEqual(errors, []);

for (const [preset, dp] of [[undefined, "1"], ["ascend_910b_tp2dp4", "4"]]) {
  for (const [state, features] of [["default", undefined], ["off", ""], ["on", "spec_decoding"]]) {
    test(`Qwen3.6-27B A2 TP2+DP${dp}, Spec Decoding ${state}`, () => {
      const query = new URLSearchParams({ hardware: "ascend_910b", strategy: "single_node_tp" });
      if (preset) query.set("preset", preset);
      if (features !== undefined) query.set("features", features);
      const { selection, rendering } = resolveSelection(recipe, query, strategies, taxonomy);
      assert.equal(selection.preset, preset ?? "ascend_910b_python");
      assert.equal(selection.variant, "ascend_w8a8");
      assert.equal(selection.frontend, "python");
      const enabled = state !== "off";
      assert.equal(selection.features.includes("spec_decoding"), enabled);
      const { argv } = rendering;
      const argsFor = (flag) => argv.flatMap((arg, i) => arg === flag ? [argv[i + 1]] : []);
      const configs = argsFor("--speculative-config").map((value) => JSON.parse(value));
      assert.deepEqual(configs, enabled ? [{ method: "qwen3_5_mtp", num_speculative_tokens: 3 }] : []);
      assert.deepEqual(argsFor("--tensor-parallel-size"), ["2"]);
      assert.deepEqual(argsFor("--data-parallel-size"), [dp]);
      assert.deepEqual(argsFor("--max-model-len"), ["133120"]);
    });
  }
}
