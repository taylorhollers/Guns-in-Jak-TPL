"""Import existing skeletal animation clips between compatible local GLB rigs.
No animation assets are bundled. Existing target clips and mesh are preserved.
Python 3 standard library only. Outputs a new file, never overwrites.
"""
import argparse
import copy
import json
import struct
from pathlib import Path


def read_glb(path):
    data = Path(path).read_bytes()
    magic, version, full_size = struct.unpack_from("<4sII", data)
    if magic != b"glTF" or version != 2 or full_size != len(data):
        raise ValueError(f"Not a valid GLB 2 file: {path}")
    chunks = {}
    offset = 12
    while offset < len(data):
        length, kind = struct.unpack_from("<I4s", data, offset)
        offset += 8
        chunks[kind] = data[offset:offset + length]
        offset += length
    document = json.loads(chunks[b"JSON"])
    if len(document.get("buffers", [])) != 1 or "uri" in document["buffers"][0]:
        raise ValueError("Only single embedded-buffer GLBs are supported.")
    return document, chunks.get(b"BIN\0", b"")


def write_glb(path, doc, binary):
    doc["buffers"][0]["byteLength"] = len(binary)
    raw = json.dumps(doc, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    body = (struct.pack("<I4s", len(raw), b"JSON") + raw +
            struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    with Path(path).open("xb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)


def joints(doc):
    if len(doc.get("skins", [])) != 1:
        raise ValueError("Exactly one skin is required per file.")
    result = {}
    for i in doc["skins"][0]["joints"]:
        name = doc["nodes"][i]["name"]
        if name in result:
            raise ValueError(f"Ambiguous joint: {name}")
        result[name] = i
    return result


def parents(doc):
    return {child: i for i, node in enumerate(doc["nodes"])
            for child in node.get("children", [])}


def merge(source, source_bin, target, target_bin, prefix):
    sm, tm = joints(source), joints(target)
    sp, tp = parents(source), parents(target)
    shared = sm.keys() & tm.keys()
    def parent_name(doc, mapping, i):
        while i in mapping:
            i = mapping[i]
            if i in doc["skins"][0]["joints"]:
                return doc["nodes"][i].get("name")
        return None
    differing = [name for name in shared if
                 parent_name(source, sp, sm[name]) != parent_name(target, tp, tm[name])]
    if differing:
        raise ValueError(f"Parent mismatch: {sorted(differing)}")
    rest_differences = []
    defaults = {"translation": [0,0,0], "rotation": [0,0,0,1], "scale": [1,1,1]}
    for name in shared:
        a, b = source["nodes"][sm[name]], target["nodes"][tm[name]]
        if any(a.get(k, v) != b.get(k, v) for k, v in defaults.items()) or a.get("matrix") != b.get("matrix"):
            rest_differences.append(name)
    print(f"Shared joints: {len(shared)}; target-only: {sorted(tm.keys()-sm.keys())}")
    print(f"Rest transform differences (exact comparison): {len(rest_differences)}")
    if rest_differences:
        print("Warning: direct channel mapping is not full retargeting; verify playback.")
    out = copy.deepcopy(target)
    binary = bytearray(target_bin[:target["buffers"][0]["byteLength"]])
    views = out.setdefault("bufferViews", [])
    accessors = out.setdefault("accessors", [])
    animations = out.setdefault("animations", [])
    view_map, accessor_map = {}, {}

    def add_view(data):
        binary.extend(b"\0" * (-len(binary) % 4))
        index = len(views)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)})
        binary.extend(data)
        return index

    def view(i):
        if i not in view_map:
            v = copy.deepcopy(source["bufferViews"][i])
            if v["buffer"] != 0 or v.get("extensions"):
                raise ValueError("Unsupported compressed/external bufferView.")
            start, length = v.get("byteOffset", 0), v["byteLength"]
            data = source_bin[start:start + length]
            if len(data) != length:
                raise ValueError("Truncated animation bufferView.")
            idx = add_view(data)
            v.update(views[idx])
            views[idx] = v
            view_map[i] = idx
        return view_map[i]

    def accessor(i):
        if i not in accessor_map:
            a = copy.deepcopy(source["accessors"][i])
            if a.get("extensions"):
                raise ValueError("Unsupported accessor extension.")
            if "bufferView" in a:
                a["bufferView"] = view(a["bufferView"])
            if "sparse" in a:
                for part in ("indices", "values"):
                    item = a["sparse"][part]
                    item["bufferView"] = view(item["bufferView"])
            accessor_map[i] = len(accessors)
            accessors.append(a)
        return accessor_map[i]

    def constant_accessor(values, typ):
        idx = len(accessors)
        accessors.append({"bufferView": add_view(struct.pack("<" + "f"*len(values), *values)),
                          "componentType": 5126, "count": 1, "type": typ,
                          **({"min": list(values), "max": list(values)} if typ == "SCALAR" else {})})
        return idx

    existing = {a.get("name") for a in animations}
    added = skipped = 0
    source_joint_by_index = {i: name for name, i in sm.items()}
    for anim in source.get("animations", []):
        name = anim.get("name", "")
        if not name.startswith(prefix) or name in existing:
            continue
        clip = {"name": name, "channels": [], "samplers": []}
        for channel in anim["channels"]:
            path = channel["target"]["path"]
            if path == "weights":
                skipped += 1
                continue
            if path not in defaults:
                raise ValueError(f"Unsupported channel path: {path}")
            src_index = channel["target"]["node"]
            joint_name = source_joint_by_index.get(src_index)
            if joint_name is None or joint_name not in tm:
                raise ValueError(f"Unmapped skeletal channel in {name}: node {src_index}")
            samp = copy.deepcopy(anim["samplers"][channel["sampler"]])
            samp["input"] = accessor(samp["input"])
            samp["output"] = accessor(samp["output"])
            clip["channels"].append({"sampler": len(clip["samplers"]),
                                     "target": {"node": tm[joint_name], "path": path}})
            clip["samplers"].append(samp)
        # Keep target-only joints at their local rest TRS instead of assigning
        # unrelated source channels or changing the target skeleton.
        present = {
            (c["target"]["node"], c["target"]["path"])
            for c in clip["channels"]
        }
        reference = target["animations"][0]
        reference_channels = {
            (c["target"]["node"], c["target"]["path"]):
            reference["samplers"][c["sampler"]]
            for c in reference["channels"]
        }

        for joint_name, node_idx in tm.items():
            for path, default in defaults.items():
                key = (node_idx, path)
                if key in present:
                    continue

                vals = target["nodes"][node_idx].get(path, default)
                sampler = reference_channels.get(key)

                if sampler:
                    a = target["accessors"][sampler["output"]]
                    if a["componentType"] != 5126 or "sparse" in a:
                        raise ValueError("Unsupported reference accessor")
                    v = target["bufferViews"][a["bufferView"]]
                    count = 4 if path == "rotation" else 3
                    offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
                    if sampler.get("interpolation") == "CUBICSPLINE":
                        offset += v.get("byteStride", count * 4)
                    vals = struct.unpack_from("<" + "f" * count, target_bin, offset)

                time = constant_accessor([0.0], "SCALAR")
                output = constant_accessor(
                    vals, "VEC4" if path == "rotation" else "VEC3"
                )
                clip["channels"].append({
                    "sampler": len(clip["samplers"]),
                    "target": {"node": node_idx, "path": path}
                })
                clip["samplers"].append({
                    "input": time, "output": output,
                    "interpolation": "LINEAR"
                })
        if clip["channels"]:
            animations.append(clip)
            existing.add(name)
            added += 1
            print(f"Added {name}: {len(clip['channels'])} channels")
    if not added:
        raise ValueError("No new matching clips found; no output created.")
    print(f"Added: {added}; skipped weight channels: {skipped}; total clips: {len(animations)}")
    return out, binary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("target")
    p.add_argument("output")
    p.add_argument("--prefix", required=True, help="Only select clips with this name prefix")
    args = p.parse_args()
    if Path(args.output).exists():
        p.error("Output already exists; choose a new filename.")
    s, sb = read_glb(args.source)
    t, tb = read_glb(args.target)
    out, buf = merge(s, sb, t, tb, args.prefix)
    write_glb(args.output, out, buf)
    print(f"Created {args.output}; inputs unchanged.")


if __name__ == "__main__":
    main()
