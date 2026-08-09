# Algorithm Plugins

Place Python files here to add custom algorithms.

## Contract

1. Subclass `BaseAlgorithm`
2. Decorate with `@register_algorithm`
3. Set `source = "plugin"` (optional; loader also tags explicit lists)

Or export:

```python
PLUGIN_ALGORITHMS = [MyAlgorithm]
```

## Reload

- Restart API server, or
- `POST /api/plugins/reload`

## Optional deep learning deps

```bash
pip install pytesseract onnxruntime
```

Provide ONNX weights via detection `model_path`, or wrap models in a plugin.
