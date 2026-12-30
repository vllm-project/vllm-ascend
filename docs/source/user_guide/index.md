# User Guide

The vLLM Ascend user guide covers deployment with MindIE Motor and Volcano Kthena, the support matrix for models and features, configuration options, Runtime Guard anomaly detection, and release notes for production environments.

## Deployment Guide

- **[Using MindIE Motor](deployment_guide/using_mindie_motor.md)** — Deploy with MindIE Motor
- **[Using Volcano Kthena](deployment_guide/using_volcano_kthena.md)** — Deploy with Volcano Kthena

## Support Matrix

- **[Supported Models](support_matrix/supported_models.md)** — Models supported by vLLM Ascend
- **[Supported Features](support_matrix/supported_features.md)** — Features supported on Ascend NPU
- **[Feature Matrix](support_matrix/feature_matrix.md)** — Feature compatibility across hardware versions

## Configuration

- **[Unified Output Directory](configuration/unified_output_directory.md)** — Configure paths for logs, caches, and diagnostic outputs
- **[Environment Variables](configuration/env_vars.md)** — Configure vLLM Ascend via environment variables
- **[Additional Configuration](configuration/additional_config.md)** — Additional configuration options
- **[Runtime Configuration](configuration/runtime_config.md)** — Runtime Guard JSON configuration reference
- **[MS Service Metric](configuration/ms_service_metric.md)** — Enable metrics and add vLLM Ascend metric points
- **[Score Encoder Cache Manager](configuration/encoder_cache_manager.md)** — Configure score-based encoder caching for online and offline inference

## Feature Guide

- **[Runtime Guard](feature_guide/runtime_guard.md)** — Online anomaly detect / report / optional KV dump

Explore other guides for graph mode, CPU binding, quantization, sleep mode, structured output, LoRA, expert parallelism load balancing, and more.

## Release Notes

- **[Release Notes](release_notes.md)** — Latest release information
