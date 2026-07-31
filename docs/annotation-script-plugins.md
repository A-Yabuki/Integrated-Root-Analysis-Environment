# Annotation script plugins

Use **Scripts → Register Python script…** to add a local Python file. Selecting a registered script always displays a confirmation because scripts run with the current user's permissions.

Each execution receives one command-line argument: the path to `request.json`. The request contains the following values:

| Key | Description |
| --- | --- |
| `image_path` | Source image path. |
| `label_path` | Label image path for the current entry. |
| `current_mask_path` | Read-only-by-convention NumPy `.npy` mask file. |
| `output_mask_path` | Optional destination for a replacement NumPy `.npy` mask. |
| `output_result_path` | Optional JSON result path. Write `{"message": "..."}` to display a status message. |
| `classes` | Project class definitions. |

When an output mask is supplied, the tool verifies its shape and rejects class values not configured in the project. Scripts run in a separate process and are stopped after 60 seconds. See `examples/annotation_script_example.py` for a minimal implementation.
