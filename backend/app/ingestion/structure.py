"""Heuristic structure and source-grounded links; never semantic support claims."""
import re

REFERENCE = re.compile(
    r"\b(table|bảng|figure|fig\.|hình|chart|plot|biểu\s+đồ)\s*(\d+)",
    re.I,
)


def build_structure(document_id, elements, page_count):
    ordered = sorted(elements, key=lambda e: (e["page"], e["bbox"]["y0"], e["bbox"]["x0"]))
    sections, relations, stack = [], [], []

    def link(source, target, kind):
        for a, b in ((source, target), (target, source)):
            ids = a.setdefault("related_evidence_ids", [])
            if b["element_id"] not in ids:
                ids.append(b["element_id"])
        relations.append({"relation_id": f"r{len(relations)}",
                          "source_id": source["element_id"], "target_id": target["element_id"],
                          "type": kind, "provenance": ["structure:heuristic"]})

    for element in ordered:
        if element["type"] == "heading" or not sections:
            heading = element["type"] == "heading"
            match = re.match(r"^(\d+(?:\.\d+)*)\.?\s", element["content"]) if heading else None
            level = len(match[1].split(".")) if match else 1
            while stack and stack[-1]["level"] >= level:
                stack.pop()["end_page"] = element["page"]
            section = {"section_id": f"{document_id}:section:{len(sections)}",
                       "title": element["content"] if heading else "Preamble",
                       "level": level, "start_page": element["page"], "end_page": page_count,
                       "parent_section_id": stack[-1]["section_id"] if stack else None,
                       "child_section_ids": [], "element_ids": [],
                       "provenance": ["structure:heading" if heading else "structure:preamble"]}
            if stack:
                stack[-1]["child_section_ids"].append(section["section_id"])
            sections.append(section)
            stack.append(section)
        section = stack[-1]
        element["section_id"] = section["section_id"]
        element["parent_id"] = section["section_id"]
        section["element_ids"].append(element["element_id"])

    targets = {}
    for caption in ordered:
        if caption["type"] != "caption":
            continue
        match = REFERENCE.search(caption["content"])
        if not match:
            continue
        label = match[1].lower()
        kind = "table" if label in {"table", "bảng"} else "figure"
        candidates = [e for e in ordered if e["type"] == kind and e["page"] == caption["page"]
                      and min(e["bbox"]["x1"], caption["bbox"]["x1"])
                      > max(e["bbox"]["x0"], caption["bbox"]["x0"])]
        def gap(e):
            return max(0, e["bbox"]["y0"] - caption["bbox"]["y1"],
                       caption["bbox"]["y0"] - e["bbox"]["y1"])
        candidates = sorted(candidates, key=gap)
        if candidates and gap(candidates[0]) <= 100:
            target = candidates[0]
            target["caption"] = caption["content"]
            if label in {"chart", "plot", "biểu đồ"}:
                target["type"] = "chart"
            link(caption, target, "caption_of")
            targets.setdefault((kind, match[2]), []).append(target)

    for element in ordered:
        if element["type"] not in {"text", "paragraph"}:
            continue
        for match in REFERENCE.finditer(element["content"]):
            kind = "table" if match[1].lower() in {"table", "bảng"} else "figure"
            choices = targets.get((kind, match[2]), [])
            # Repeated labels across sections are ambiguous; do not guess.
            if len(choices) == 1:
                link(element, choices[0], "references")
    return sections, relations
