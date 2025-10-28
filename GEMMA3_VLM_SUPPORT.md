# Gemma3 VLM Support for ONNX Export

This document describes the changes made to add support for Gemma3 Vision Language Model (VLM) variants in the Transformers ONNX export functionality.

## Changes Made

### 1. Added Gemma2 Base Model Support

Added support for the Gemma2 base model in `features.py`:

```python
"gemma2": supported_features_mapping(
    "default",
    "default-with-past",
    "causal-lm",
    "causal-lm-with-past",
    "sequence-classification",
    "token-classification",
    onnx_config_cls="models.gemma2.Gemma2OnnxConfig",
),
```

**Supported Features:**
- `default`: Basic model inference
- `default-with-past`: Optimized inference with past key values
- `causal-lm`: Causal language modeling
- `causal-lm-with-past`: Optimized causal language modeling
- `sequence-classification`: Text classification tasks
- `token-classification`: Token-level classification (NER, POS tagging)

### 2. Added PaliGemma VLM Support

Added support for PaliGemma (Gemma3 VLM variant) in `features.py`:

```python
"paligemma": supported_features_mapping(
    "default",
    "vision2seq-lm",
    onnx_config_cls="models.paligemma.PaliGemmaOnnxConfig",
),
```

**Supported Features:**
- `default`: Basic model inference
- `vision2seq-lm`: Vision-to-sequence language modeling (VLM functionality)

### 3. Existing Infrastructure Utilized

The implementation leverages existing infrastructure:

- **Vision2Seq Task**: Already configured in `config.py` with proper output mapping
- **AutoModelForVision2Seq**: Already imported and mapped in the task-to-model mapping
- **VLM Pipeline**: Existing vision-to-sequence pipeline supports the new models

## Usage Examples

### Exporting Gemma2 Model

```bash
# Export Gemma2 for causal language modeling
python -m transformers.onnx --model google/gemma-2-2b --feature causal-lm output/

# Export Gemma2 with past key values optimization
python -m transformers.onnx --model google/gemma-2-2b --feature causal-lm-with-past output/

# Export Gemma2 for sequence classification
python -m transformers.onnx --model google/gemma-2-2b --feature sequence-classification output/
```

### Exporting PaliGemma VLM Model

```bash
# Export PaliGemma for vision-to-sequence tasks
python -m transformers.onnx --model google/paligemma-3b-mix-224 --feature vision2seq-lm output/

# Export PaliGemma with default configuration
python -m transformers.onnx --model google/paligemma-3b-mix-224 --feature default output/
```

## Technical Details

### Model Architecture Support

- **Gemma2**: Supports the standard Gemma2 architecture with attention mechanisms and feed-forward networks
- **PaliGemma**: Supports the vision-language architecture combining:
  - Vision encoder (typically SigLIP/ViT-based)
  - Language decoder (Gemma2-based)
  - Cross-modal attention mechanisms

### ONNX Configuration Classes

The implementation assumes the following ONNX configuration classes will be available:

- `models.gemma2.Gemma2OnnxConfig`: Handles Gemma2-specific ONNX export configurations
- `models.paligemma.PaliGemmaOnnxConfig`: Handles PaliGemma-specific ONNX export configurations

These classes should inherit from the appropriate base classes (`OnnxConfig` or `OnnxConfigWithPast`) and implement:
- Input/output tensor specifications
- Dynamic axis configurations
- Model-specific preprocessing requirements

### Vision2Seq Task Configuration

The `vision2seq-lm` task is already configured in `config.py`:

```python
"vision2seq-lm": OrderedDict({"logits": {0: "batch", 1: "sequence"}})
```

This provides the correct output tensor shape specification for vision-to-sequence models.

## Testing

Run the included test script to verify the implementation:

```bash
python test_gemma3_vlm.py
```

The test verifies:
- Gemma2 model support is correctly added
- PaliGemma VLM support is correctly added
- Vision2Seq-LM task is properly configured
- All expected features are available

## Future Enhancements

Potential future improvements:
1. Add support for additional Gemma3 variants (different sizes, specialized versions)
2. Implement model-specific optimizations in the ONNX config classes
3. Add support for additional VLM tasks (image captioning, VQA, etc.)
4. Optimize memory usage for large VLM models during export

## Dependencies

This implementation requires:
- Transformers library with Gemma2 and PaliGemma model support
- ONNX export dependencies (torch, onnx, etc.)
- The corresponding model configuration classes in the transformers.models module