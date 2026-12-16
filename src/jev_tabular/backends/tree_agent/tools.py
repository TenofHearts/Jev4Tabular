"""The host only dispatches named tools. Arguments travel over stdin."""

import json

STRING = {"type": "string"}
INTEGER = {"type": "integer"}
OBJECT = {"type": "object"}
HANDLE = {"handle": STRING}
TRAIN = {
    "family": {
        "type": "string",
        "enum": ["dt", "rf", "et", "gb", "hgb", "lightgbm", "xgboost", "catboost"],
    },
    "params": OBJECT,
    "preprocessing": {"type": "string", "enum": ["auto", "median", "ordinal"]},
}


def schemas(allow_python):
    tools = []

    def add(name, description, props=None, required=()):
        tools.append(
            {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": props or {},
                    "required": list(required),
                    "additionalProperties": False,
                },
                "strict": False,
            }
        )

    add(
        "inspect_dataset",
        "Summarize training data. Use next_offset to page through features.",
        {"offset": INTEGER},
    )
    add(
        "train_tree_model",
        "Fit and save with seeded K-fold CV. Ordinal categoricals. auto imputes where needed, median always imputes, ordinal keeps NaNs.",
        TRAIN,
        ["family"],
    )
    add(
        "tune_tree_model",
        "Optuna CV. Returns the top 10 trials and n_trials_completed. space maps parameter names to arrays of choices.",
        {**TRAIN, "space": OBJECT, "n_trials": INTEGER, "timeout_seconds": {"type": "number"}},
        ["family"],
    )
    add(
        "evaluate_cv",
        "Refit saved recipe by handle or use a zero-argument factory module:function in /work. The module name model is reserved.",
        {**HANDLE, **({"factory": STRING} if allow_python else {})},
    )
    add(
        "export_to_editable_tree",
        "Convert fitted tree model to new editable handle.",
        HANDLE,
        ["handle"],
    )
    add(
        "inspect_trees",
        "Editable summary, zero-based tree dump, or training row paths.",
        {**HANDLE, "tree": INTEGER, "row": INTEGER},
        ["handle"],
    )
    add(
        "edit_tree_weights",
        "New handle. Each edit uses op, tree and node indices. set_leaf_values(value,mode=set/add/scale), set_split(feature,threshold,default_left,split_type=numeric_le/categorical_in,categories), prune_node(value), set_tree_weights(tree_weights,order,base_score,temperature), add_custom_tree(nodes,weight). Node-specific edits cannot use cv.",
        {**HANDLE, "edits": {"type": "array", "items": OBJECT}, "cv": {"type": "boolean"}},
        ["handle", "edits"],
    )
    add(
        "build_ensemble",
        "Blend with CV. rank weights models by per-row class rank agreement. Node edits use fitted members without CV or stacking.",
        {
            "handles": {"type": "array", "items": STRING},
            "weights": {"type": "array", "items": {"type": "number"}},
            "method": {"type": "string", "enum": ["average", "logit", "rank", "stack"]},
        },
        ["handles"],
    )
    add(
        "list_models",
        "List model summaries. Pass next_offset as offset for more.",
        {"offset": INTEGER},
    )
    if allow_python:
        add(
            "run_python",
            "Execute Python in /work with X,y,meta. Print results. Files persist. Package jev_tree_tools is available.",
            {"code": STRING},
            ["code"],
        )
    add(
        "submit_model",
        "Verify and finish. Supply a handle or omit to submit your own /work/submission.",
        {**HANDLE, "notes": STRING},
    )
    return tools


def dispatch(box, tools, name, arguments, timeout):
    schema = next((t for t in tools if t["name"] == name), None)
    try:
        args = json.loads(arguments)
        if (
            not schema
            or not isinstance(args, dict)
            or args.keys() - schema["parameters"]["properties"].keys()
        ):
            raise ValueError("Unknown tool or arguments")
    except (ValueError, TypeError) as exc:
        return False, str(exc)
    return box.tool(name, args, timeout)
