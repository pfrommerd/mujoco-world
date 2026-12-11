"""Scrape and convert NVIDIA SimReady assets into MuJoCo-ready meshes.

    uv run --no-project --with usd-core --with trimesh --with coacd --with pillow \\
        --with scipy --with networkx --with fast-simplification python -I content/indoor/tools/simready.py [--limit N] [--classes bowl,plate,...]
    uv run --package mujoco-world python content/indoor/tools/index_assets.py

Steps (offline; the TSX sandbox never touches the network):

1. Read the public SimReady index (``asset_info.json``) and keep assets whose semantic
   class maps to a benchmark object category or static furniture class.
2. Download each asset's USD layers and base-colour texture.
3. Convert USD to MJCF-ready files: meshes are flattened with their world transforms,
   converted to metres and z up, recentred so the origin is the bottom centre, and
   written as ``visual.obj`` with UVs; the diffuse texture becomes ``texture.png``.
4. Collision: a convex decomposition (CoACD when installed, otherwise one convex hull
   per connected part), written as ``collision_<i>.obj``. Concave props (bowls, bins,
   baskets) need the decomposition to contain things.
5. Write ``record.json`` (class, category, tags, extent, files, mass, source, licence) per
   asset; ``index_assets.py`` turns the records into ``data/simready.ts``.

Converted files go to ``content/indoor/assets/simready/<name>/`` (gitignored, like every
fetched asset). SimReady content is provided by NVIDIA under the NVIDIA Omniverse
licence; see https://docs.omniverse.nvidia.com/simready/ for terms.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BUCKET = "https://omniverse-content-production.s3.us-west-2.amazonaws.com"
ROOT_PREFIX = "Assets/simready_content"
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "assets" / "simready"
LICENSE = "NVIDIA Omniverse License (SimReady content)"

# SimReady class -> (benchmark category, tags). Furniture classes skin procedural
# fixtures (fixtures/furniture.tsx); prop classes are objects (objects/catalog.ts).
CLASSES: dict[str, tuple[str, list[str]]] = {
    "bowl": ("bowl", ["dish", "container", "kitchenware"]), "plate": ("plate", ["dish", "kitchenware"]),
    "spoon": ("spoon", ["utensil", "kitchenware"]), "fork": ("fork", ["utensil", "kitchenware"]),
    "spatula": ("spatula", ["utensil", "kitchenware"]), "cutting board": ("cutting_board", ["kitchenware"]),
    "bottle": ("bottle", ["bottle"]), "jug": ("pitcher", ["container", "kitchenware"]), "vase": ("vase", ["decor"]),
    "orange": ("orange", ["food", "fruit"]), "lemon": ("lemon", ["food", "fruit"]), "lime": ("lime", ["food", "fruit"]),
    "avocado": ("avocado", ["food", "vegetable"]), "onion": ("onion", ["food", "vegetable"]),
    "pomegranate": ("pomegranate", ["food", "fruit"]), "lychee": ("lychee", ["food", "fruit"]), "pumpkin": ("pumpkin", ["food", "vegetable"]),
    "pencil/pen holder": ("pen_cup", ["container", "office"]), "pail": ("basket", ["container"]), "bucket": ("basket", ["container"]),
    "cardboard box": ("package", ["box"]), "container": ("storage_bin", ["container"]), "flower box": ("plant", ["decor"]),
    # Static furniture.
    "table": ("table", ["furniture"]), "dining table": ("dining table", ["furniture"]), "coffee table": ("coffee table", ["furniture"]),
    "end table": ("end table", ["furniture"]), "chair": ("chair", ["furniture"]), "couch": ("couch", ["furniture"]),
    "Loveseat": ("Loveseat", ["furniture"]), "armchair": ("armchair", ["furniture"]), "bench": ("bench", ["furniture"]),
    "footstool": ("footstool", ["furniture"]), "ottoman": ("ottoman", ["furniture"]), "bar stool": ("bar stool", ["furniture"]),
    "desk": ("desk", ["furniture"]), "shelf": ("shelf", ["furniture"]), "cabinet": ("cabinet", ["furniture"]),
}
# Classes whose assets come in very large numbers (warehouse shelving, crates) are capped.
CAP = {"shelf": 12, "container": 12, "cardboard box": 12, "cabinet": 8}


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def list_prefix(prefix: str) -> list[str]:
    keys, token = [], None
    while True:
        url = f"{BUCKET}/?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.request.quote(token)}" if token else "")
        tree = ElementTree.fromstring(fetch(url))
        ns = {"s3": tree.tag.split("}")[0].strip("{")}
        keys += [k.text for k in tree.findall("s3:Contents/s3:Key", ns)]
        if tree.findtext("s3:IsTruncated", namespaces=ns) != "true":
            return keys
        token = tree.findtext("s3:NextContinuationToken", namespaces=ns)


def select(index: list[dict], classes: set[str] | None, limit: int | None) -> list[dict]:
    chosen, per = [], {}
    for a in index:
        cls = a.get("Labels", {}).get("Class")
        if cls not in CLASSES or (classes and cls not in classes):
            continue
        # Residential and kitchen props only for generic classes like "shelf".
        tags = set(a.get("Tags", []))
        if cls in ("shelf", "cabinet", "container", "cardboard box", "table", "chair") and not tags & {"residential", "furniture", "kitchenware"}:
            continue
        if per.get(cls, 0) >= CAP.get(cls, 1000):
            continue
        per[cls] = per.get(cls, 0) + 1
        chosen.append(a)
    return chosen[:limit] if limit else chosen


def download(asset: dict, raw: Path) -> Path:
    rel = asset["Relative Path"].lstrip("/")
    folder = rel.rsplit("/", 1)[0]
    dest = raw / asset["Simple Name"]
    for key in list_prefix(f"{ROOT_PREFIX}/{folder}/"):
        name = key[len(f"{ROOT_PREFIX}/{folder}/"):]
        if not name or name.endswith("/") or ".thumbs" in name:
            continue
        # Layers, and colour textures (normal/roughness maps are not used by MuJoCo).
        if not (name.endswith(".usd") or name.endswith(".usda") or (name.startswith("textures/") and any(t in name.lower() for t in ("albedo", "basecolor", "base_color", "diffuse", "color")))):
            continue
        path = dest / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(fetch(f"{BUCKET}/{ROOT_PREFIX}/{folder}/{name}"))
    return dest / rel.rsplit("/", 1)[1]


FACE_BUDGET = 30_000


def write_visual(path: Path, v: np.ndarray, f: np.ndarray, uvs: list) -> bool:
    """Write an OBJ with shared vertices (position + UV), decimated above FACE_BUDGET.

    Returns whether UVs were kept (decimation drops them; the asset then uses its
    average texture colour)."""
    import trimesh

    corners = v[f.reshape(-1)]
    uv = np.asarray(uvs, dtype=np.float64) if len(uvs) == len(corners) else None
    key = np.round(np.c_[corners, uv] if uv is not None else corners, 5)
    unique, inverse = np.unique(key, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    verts = unique[:, :3]
    uv_out = unique[:, 3:5] if uv is not None else None
    if len(faces) > FACE_BUDGET:
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        try:
            mesh = mesh.simplify_quadric_decimation(face_count=FACE_BUDGET)
        except Exception:  # noqa: BLE001 - no decimation backend: keep the merged mesh
            pass
        verts, faces, uv_out = np.asarray(mesh.vertices), np.asarray(mesh.faces), None
    with path.open("w") as stream:
        for p in verts:
            stream.write(f"v {p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
        if uv_out is not None:
            for t in uv_out:
                stream.write(f"vt {t[0]:.5f} {t[1]:.5f}\n")
            for a, b, c in faces + 1:
                stream.write(f"f {a}/{a} {b}/{b} {c}/{c}\n")
        else:
            for a, b, c in faces + 1:
                stream.write(f"f {a} {b} {c}\n")
    return uv_out is not None


def convert(usd_path: Path, asset: dict, out: Path, visual_only: bool = False) -> dict | None:
    from pxr import Gf, Usd, UsdGeom, UsdShade
    import trimesh

    stage = Usd.Stage.Open(str(usd_path))
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 0.01
    up = UsdGeom.GetStageUpAxis(stage)
    cache = UsdGeom.XformCache()
    verts, faces, uvs, texture = [], [], [], None
    offset = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or "Tagging" in str(prim.GetPath()):
            continue
        if UsdGeom.Imageable(prim).ComputePurpose() not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=np.float64)
        counts = list(mesh.GetFaceVertexCountsAttr().Get() or [])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get() or [])
        if not len(points) or not counts:
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        world = np.c_[points, np.ones(len(points))] @ m
        world = world[:, :3] * mpu
        st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
        st_values = np.asarray(st.Get(), dtype=np.float64) if st and st.HasValue() else None
        st_indices = st.GetIndices() if st and st.IsIndexed() else None
        interp = st.GetInterpolation() if st else None
        # Triangulate (fan) and give each corner its own vertex so UVs can be face-varying.
        cursor = 0
        for n in counts:
            corners = list(range(cursor, cursor + n))
            for k in range(1, n - 1):
                tri = [corners[0], corners[k], corners[k + 1]]
                for c in tri:
                    verts.append(world[indices[c]])
                    if st_values is not None:
                        if interp == UsdGeom.Tokens.faceVarying:
                            i = st_indices[c] if st_indices is not None else c
                        else:
                            i = st_indices[indices[c]] if st_indices is not None else indices[c]
                        uvs.append(st_values[i] if i < len(st_values) else (0.0, 0.0))
                faces.append([offset, offset + 1, offset + 2])
                offset += 3
            cursor += n
        if texture is None:
            material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
            if material:
                for shader_prim in Usd.PrimRange(material.GetPrim()):
                    for attr in shader_prim.GetAttributes():
                        value = attr.Get()
                        if hasattr(value, "resolvedPath") and value.resolvedPath and any(t in attr.GetName().lower() for t in ("diffuse", "albedo", "basecolor", "base_color")):
                            texture = Path(value.resolvedPath)
                            break
                    if texture:
                        break
    if not verts:
        return None
    v = np.asarray(verts)
    if up == UsdGeom.Tokens.y:
        v = v[:, [0, 2, 1]] * np.array([1, -1, 1])  # y-up to z-up
    lo, hi = v.min(0), v.max(0)
    v -= np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    extent = (hi - lo).tolist()
    if max(extent) < 0.01 or max(extent) > 4:
        return None
    out.mkdir(parents=True, exist_ok=True)
    f = np.asarray(faces)
    textured = write_visual(out / "visual.obj", v, f, uvs)
    rgba = [0.7, 0.7, 0.7, 1.0]
    tex_name = None
    if texture and texture.exists():
        from PIL import Image

        image = Image.open(texture).convert("RGB")
        image.thumbnail((1024, 1024))
        image.save(out / "texture.png")
        tex_name = "texture.png" if textured else None
        rgba = [round(float(x) / 255, 3) for x in np.asarray(image).reshape(-1, 3).mean(0)] + [1.0]
    # Collision: merge duplicate corners, then decompose (or keep the existing parts).
    previous = out / "record.json"
    if visual_only and previous.exists():
        old = json.loads(previous.read_text())
        collision = [c.rsplit("/", 1)[1] for c in old["collision"]]
        parts = [trimesh.load(out / c, force="mesh") for c in collision]
    else:
        tm = trimesh.Trimesh(vertices=v, faces=f, process=True)
        parts = decompose(tm)
        collision = []
        for i, part in enumerate(parts[:24]):
            name = f"collision_{i}.obj"
            part.export(out / name)
            collision.append(name)
    category, tags = CLASSES[asset["Labels"]["Class"]]
    volume = float(sum(p.volume for p in parts)) if parts else float(np.prod(extent))
    record = {
        "name": asset["Simple Name"], "class": asset["Labels"]["Class"], "category": category,
        "tags": sorted(set(tags + [t for t in asset.get("Tags", []) if not t.startswith("Q")])),
        "extent": [round(x, 4) for x in extent],
        "visual": f"@indoor/assets/simready/{asset['Simple Name']}/visual.obj",
        "texture": f"@indoor/assets/simready/{asset['Simple Name']}/{tex_name}" if tex_name else None,
        "rgba": rgba,
        "collision": [f"@indoor/assets/simready/{asset['Simple Name']}/{c}" for c in collision],
        "mass": round(max(0.02, min(80.0, volume * (300 if "furniture" in tags else 600))), 3),
        "source": f"{BUCKET}/{ROOT_PREFIX}{asset['Relative Path']}", "license": LICENSE,
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    return record


def _coacd_child(vertices, faces, out):
    import coacd

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(vertices, faces), threshold=0.08, max_convex_hull=16, preprocess_resolution=40)
    np.savez(out, *[np.asarray(p[0]) for p in parts], *[np.asarray(p[1]) for p in parts], count=len(parts))


def decompose(tm):
    """CoACD in a child process (it aborts on some degenerate meshes); per-part hulls otherwise."""
    import multiprocessing
    import tempfile

    import trimesh

    try:
        import coacd  # noqa: F401

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "parts.npz"
            child = multiprocessing.get_context("spawn").Process(target=_coacd_child, args=(tm.vertices, tm.faces, str(out)))
            child.start()
            child.join(600)
            if child.is_alive():
                child.kill()
            if child.exitcode == 0 and out.exists():
                data = np.load(out)
                n = int(data["count"])
                arrays = [data[f"arr_{i}"] for i in range(2 * n)]
                return [trimesh.Trimesh(vertices=arrays[i], faces=arrays[n + i]).convex_hull for i in range(n)]
    except ImportError:
        pass
    pieces = tm.split(only_watertight=False) or [tm]
    pieces = sorted(pieces, key=lambda p: -p.area)[:24]
    return [p.convex_hull for p in pieces if len(p.vertices) >= 4]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--classes", default="")
    parser.add_argument("--raw", default=str(HERE.parent / "assets" / "simready_raw"))
    # USD stage loading and CoACD are not reliably thread-safe; raise with care.
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="convert again even when a record exists")
    parser.add_argument("--visual-only", action="store_true", help="rewrite visual meshes, keeping existing collision parts")
    args = parser.parse_args()
    index = json.loads(fetch(f"{BUCKET}/{ROOT_PREFIX}/asset_info.json"))
    chosen = select(index, set(c for c in args.classes.split(",") if c) or None, args.limit)
    print(f"{len(chosen)} SimReady assets selected", file=sys.stderr)
    raw = Path(args.raw)

    def one(asset):
        if (OUT / asset["Simple Name"] / "record.json").exists() and not (args.force or args.visual_only):
            return asset["Simple Name"], "cached"
        try:
            usd = download(asset, raw)
            record = convert(usd, asset, OUT / asset["Simple Name"], visual_only=args.visual_only)
            return asset["Simple Name"], "ok" if record else "skipped"
        except Exception as error:  # noqa: BLE001
            return asset["Simple Name"], f"failed: {str(error)[:200]}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, status in pool.map(one, chosen):
            print(f"{status:8s} {name}", file=sys.stderr)


if __name__ == "__main__":
    main()
