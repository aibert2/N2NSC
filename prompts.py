from __future__ import annotations


def _trim(text: str, max_chars: int) -> str:
    text = str(text)
    return text[:max_chars] + ("..." if len(text) > max_chars else "")


def _neighbor_lines(items: list[dict], title: str, max_items: int = 2) -> list[str]:
    lines = []
    for i, item in enumerate(items[:max_items], 1):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        sim = item.get("similarity")
        if sim is None:
            lines.append(f"- {title} {i}: {text}")
        else:
            lines.append(f"- {title} {i} (attribute cosine = {float(sim):.3f}): {text}")
    return lines


def build_prompt(record: dict, max_text_chars: int = 800) -> str:
    text = _trim(record.get("node_text", ""), max_text_chars)
    degree = int(record.get("degree", 0))
    avg_cos = float(record.get("avg_cos_sim", 1.0))
    feat_dev = float(record.get("feat_dev", 0.0))
    similar = record.get("similar_neighbors", []) or []
    dissimilar = record.get("dissimilar_neighbors", []) or []

    neighborhood_lines = []
    neighborhood_lines.extend(_neighbor_lines(similar, "Similar neighbor"))
    neighborhood_lines.extend(_neighbor_lines(dissimilar, "Contrasting neighbor"))
    neighborhood_lines.append(f"- Neighbor attribute alignment: {avg_cos:.3f}.")
    neighborhood_lines.append(f"- Neighborhood feature deviation: {feat_dev:.3f}.")

    return (
        f"Node text:\n{text}\n\n"
        f"Node graph profile:\n- Node degree: {degree}.\n\n"
        f"Neighborhood semantic evidence:\n" + "\n".join(neighborhood_lines) + "\n\n"
        f"Is this node anomalous? Answer with anomaly or normal:"
    )
