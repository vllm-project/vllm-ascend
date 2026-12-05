"""Prepare a temporary SIT config from the official Recipe renderer."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import yaml

RECIPE_SITE = "https://recipes.vllm.ai"
RENDER_TIMEOUT_SECONDS = 20
SIT_SERVICE_FLAGS = {"--host", "--port", "--served-model-name"}


def recipe_url(recipe: dict) -> str:
    model = quote(recipe["hf_id"], safe="/")
    query = urlencode({"hardware": recipe["hardware"], "variant": recipe["variant"], "frontend": "python", "nodes": 1})
    return f"{RECIPE_SITE}/{model}.json?{query}"


def sit_server_args(args: list[str]) -> list[str]:
    # SIT manages the listening port and queries the server with its checkpoint name.
    result = []
    remaining = iter(args)
    for arg in remaining:
        flag, equals, _ = arg.partition("=")
        if flag.replace("_", "-") in SIT_SERVICE_FLAGS:
            if not equals:
                next(remaining, None)
        else:
            result.append(arg)
    return [*result, "--port", "$SERVER_PORT"]


def apply_render(config: dict, render: dict) -> dict:
    recipe = config["recipe"]
    selection = render["selection"]
    if (
        selection.get("adjusted")
        or selection.get("pd")
        or selection.get("hardware") != recipe["hardware"]
        or selection.get("variant") != recipe["variant"]
        or render.get("deploy_type") != "single_node"
        or render.get("node_count") != 1
    ):
        raise ValueError("Recipe selection differs from the requested single-node configuration")

    argv = render["argv"]
    env = render["env"]
    if (
        not isinstance(argv, list)
        or len(argv) < 3
        or argv[:2] != ["vllm", "serve"]
        or not all(isinstance(arg, str) for arg in argv)
        or not isinstance(env, dict)
        or not all(isinstance(value, str) for value in env.values())
    ):
        raise ValueError("Recipe response must contain a vllm serve argv and string environment")

    # A hosted render can change independently of this checkout. Only run the
    # reviewed argv and environment on the self-hosted Nightly runner.
    launch = json.dumps({"argv": argv, "env": env}, sort_keys=True, separators=(",", ":"))
    digest = sha256(launch.encode()).hexdigest()
    if digest != recipe["launch_sha256"]:
        raise ValueError(f"Recipe launch digest changed to {digest}")

    cases = []
    for case in config["test_cases"]:
        if case.get("service_mode", "openai") != "openai" or case["model"] != argv[2]:
            raise ValueError("Recipe checkpoint or service mode does not match the SIT case")
        cases.append({**case, "envs": {**env, **case["envs"]}, "server_cmd": sit_server_args(argv[3:])})
    if not cases:
        raise ValueError("Recipe config has no SIT test cases")
    return {**config, "test_cases": cases}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        url = recipe_url(config["recipe"])
        print(f"Rendering Nightly Recipe from {url}", flush=True)
        with urlopen(url, timeout=RENDER_TIMEOUT_SECONDS) as response:
            render = json.load(response)
        effective = apply_render(config, render)
        args.output.write_text(yaml.safe_dump(effective, sort_keys=False), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as error:
        print(f"Recipe preparation failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
