// Render both MiniMax-M3.1-Flash A2 presets on CPU. A variant or preset that
// repeats a feature flag can leave it in the command after the user turns
// the feature off, even when the default command shows the flag only once.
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
const rendering = await import(pathToFileURL(path.join(renderer, "src/lib/recipe-render.js")).href);
const read = (file) => yaml.load(fs.readFileSync(file, "utf8"));
const recipes = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const taxonomy = read(path.join(renderer, "taxonomy.yaml"));
const strategies = {
  multi_node_dep: read(path.join(renderer, "strategies/multi_node_dep.yaml")),
  pd_cluster: read(path.join(renderer, "strategies/pd_cluster.yaml")),
};

// The core recipe only has to describe the shared feature surface the overlay
// extends; the A2 checkpoint itself comes from the overlay.
const core = {
  meta: { hardware: { b200: "verified" } },
  model: { model_id: "MiniMaxAI/MiniMax-M3.1-Flash", architecture: "moe" },
  features: {
    tool_calling: { args: ["--tool-call-parser", "minimax_m3", "--enable-auto-tool-choice"] },
    reasoning: { args: ["--reasoning-parser", "minimax_m3"] },
    spec_decoding: { args: ["--speculative-config", '{"method":"dspark","num_speculative_tokens":7}'] },
    text_only: { args: ["--language-model-only"] },
  },
  opt_in_features: ["text_only"],
  variants: { default: { precision: "nvfp4", vram_minimum_gb: 285, supported_hardware: ["b200"] } },
  compatible_strategies: ["multi_node_dep", "multi_node_tep", "pd_cluster"],
};
const overlay = read(path.join(recipes, "overlays/MiniMaxAI/MiniMax-M3.1-Flash.yaml"));
const { recipe, errors } = overlayMerge.applyOverlay(core, overlay,
  { ctx: overlayMerge.resolveScope({ brands: ["Huawei"] }, taxonomy), source: "vllm-ascend" });
assert.deepEqual(errors, []);

const hw = "ascend_910b";
const variant = "ascend_w4a8_a2";
const defaultFeatures = rendering.defaultFeaturesFor(recipe, hw, variant);
const TOOL_AND_REASONING_FLAGS = ["--tool-call-parser", "--enable-auto-tool-choice", "--reasoning-parser"];
const DSPARK = { method: "dspark", num_speculative_tokens: 7, enforce_eager: true };

function render(features, strategy = "multi_node_dep") {
  const pools = strategy === "pd_cluster" ? { prefill: 2, decode: 4 } : null;
  return rendering.renderCommand(recipe, variant, strategy, hw, 2, features,
    strategies, taxonomy, pools, null, undefined, undefined, true, {});
}
const count = (argv, flag) => argv.filter((value) => value === flag).length;

function assertSpec(argv, expected) {
  const specIndex = argv.indexOf("--speculative-config");
  assert.notEqual(specIndex, -1, "--speculative-config is present in the A2 default command");
  assert.equal(argv.lastIndexOf("--speculative-config"), specIndex, "--speculative-config appears once");
  assert.deepEqual(JSON.parse(argv[specIndex + 1]), expected);
}

test("both A2 co-located hosts carry each default feature flag once", () => {
  const result = render(defaultFeatures);
  for (const argv of [result.head_argv, result.worker_argv]) {
    for (const flag of TOOL_AND_REASONING_FLAGS) assert.equal(count(argv, flag), 1, `${flag} appears once`);
    assertSpec(argv, DSPARK);
  }
});

test("turning an A2 feature off removes the flags only that feature owns", () => {
  const cases = [
    ["tool_calling", ["--tool-call-parser", "--enable-auto-tool-choice"]],
    ["reasoning", ["--reasoning-parser"]],
    ["spec_decoding", ["--speculative-config"]],
  ];
  const flags = [...TOOL_AND_REASONING_FLAGS, "--speculative-config"];
  for (const [feature, owned] of cases) {
    const argv = render(defaultFeatures.filter((f) => f !== feature)).head_argv;
    for (const flag of flags) {
      assert.equal(count(argv, flag), owned.includes(flag) ? 0 : 1, `${flag} with ${feature} off`);
    }
  }
});

test("the A2 PD preset adds BF16 draft KV only when DSpark is enabled", () => {
  for (const enabled of [true, false]) {
    const features = enabled ? defaultFeatures : defaultFeatures.filter((f) => f !== "spec_decoding");
    const result = render(features, "pd_cluster");
    for (const role of [result.prefill, result.decode]) {
      for (const { argv } of role.node_commands) {
        if (enabled) assertSpec(argv, { ...DSPARK, kv_cache_dtype: "bfloat16" });
        else assert.equal(count(argv, "--speculative-config"), 0);
      }
    }
  }
});
