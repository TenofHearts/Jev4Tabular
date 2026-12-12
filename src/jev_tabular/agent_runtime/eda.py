import json


def inspect_dataset(X, y, meta, offset=0):
    if not 0 <= offset < X.shape[1]:
        raise ValueError("offset must be a valid column index")
    limit = meta.get("max_tool_output_chars", 12000)
    page = X.iloc[:, offset : offset + 20]
    target = y.value_counts().to_dict() if meta["classes"] else y.describe().to_dict()
    while True:
        end = offset + page.shape[1]
        result = {
            "shape": X.shape,
            "next_offset": end if end < X.shape[1] else None,
            "target": target,
            "features": {
                c: {
                    "dtype": str(page[c].dtype),
                    "missing_pct": round(100 * page[c].isna().mean(), 2),
                    "unique": page[c].nunique(),
                }
                for c in page
            },
            "sample": json.loads(page.head(3).to_json(orient="records")),
            "summary": json.loads(page.describe().to_json()),
        }
        if len(json.dumps(result, default=str)) <= limit:
            return result
        if page.shape[1] == 1:
            raise ValueError("Column summary exceeds max_tool_output_chars")
        page = page.iloc[:, : page.shape[1] // 2]
