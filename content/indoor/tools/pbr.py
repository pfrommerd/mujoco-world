"""Fetch CC0 PBR texture sets and HDRI skyboxes, then index them for the TSX pipeline.

    uv run --no-project --with pillow --with numpy python -I content/indoor/tools/pbr.py [--resolution 1k] [--family wood,tile] [--skybox-only]

Two offline caches under ``content/indoor/assets/`` (gitignored, like every fetched asset):

1. **PBR map sets** (Poly Haven, CC0). Each curated Poly Haven asset contributes its
   diffuse, roughness, metallic (when present) and OpenGL normal maps as PNGs in
   ``assets/pbr/<asset>/``. ``look/materials.tsx`` wires them into layered materials
   (`<layer role="rgb|roughness|metallic|normal" .../>`) for the big surfaces, which the
   PBR renderer consumes and the legacy renderer ignores beyond the rgb map.
2. **Skybox cube maps**. Each curated Poly Haven HDRI's tonemapped JPG (an equirectangular
   LDR image) is downscaled, converted to six cube faces and written as a single 1x6 grid
   PNG (``gridsize="1 6" gridlayout="RLUDFB"``) in ``assets/skyboxes/``. The renderer uses
   skybox textures as the background seen through windows and any open side.

Finally ``data/pbr.ts`` and ``data/skyboxes.ts`` are regenerated from what is installed on
disk, so worlds only reference files that exist. Re-run after fetching more assets.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

API = "https://api.polyhaven.com"
# The API rejects urllib's default user agent; identify the tool instead.
HEADERS = {"User-Agent": "mujoco-world-content-tools/1.0 (https://github.com/pfrommerd/mujoco-world)"}
HERE = Path(__file__).resolve().parent
ASSETS = HERE.parent / "assets"
PBR_DIR = ASSETS / "pbr"
SKY_DIR = ASSETS / "skyboxes"

# Curated Poly Haven assets per material family (see look/materials.tsx `Family`).
# Chosen for interior plausibility: neutral colours, sane scale, indoor surface use.
FAMILIES: dict[str, list[str]] = {
    "wood": ["wood_floor", "oak_wood_planks", "plank_flooring_02", "herringbone_parquet", "oak_veneer_01"],
    "laminate": ["laminate_floor", "laminate_floor_02"],
    "painted": ["painted_plaster_wall", "white_plaster_02", "grey_plaster_02", "worn_plaster_wall"],
    "plaster": ["plastered_wall", "patterned_plaster_wall", "white_rough_plaster"],
    "tile": ["interior_tiles", "terrazzo_tiles", "square_tiles_02", "marble_tiles", "long_white_tiles"],
    "stone": ["marble_01", "granite_tile", "slab_tiles", "stone_tiles_02", "mixed_stone_tiles"],
    "concrete": ["concrete_floor", "brushed_concrete", "concrete_floor_worn_001", "concrete_floor_painted"],
    "brick": ["brick_wall_001", "brick_wall_02", "brown_brick_02", "brick_floor_02"],
    "metal": ["metal_plate", "rusty_metal", "box_profile_metal_sheet"],
    "fabric": ["denim_fabric", "fabric_pattern_05", "fabric_leather_01"],
    "rubber": ["rubber_tiles"],
    "carpet": ["dirty_carpet"],
}
# Poly Haven map key -> texture role understood by the material layers.
MAP_ROLES = {"Diffuse": "rgb", "Rough": "roughness", "Metal": "metallic", "nor_gl": "normal"}

# Curated HDRIs for the skybox: open skies for windows plus a couple of interior/studio
# plates for rooms without a sky view. Tonemapped JPGs keep the fetch dependency-free.
SKYBOXES: dict[str, str] = {
    "kloofendal_48d_partly_cloudy_puresky": "partly cloudy day",
    "industrial_sunset_puresky": "sunset",
    "satara_night": "night",
    "photo_studio_01": "studio interior",
    "artist_workshop": "workshop interior",
    "hospital_room": "clinic interior",
}


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read()


def get_json(path: str) -> dict:
    return json.loads(fetch(f"{API}{path}"))


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(path, "PNG")


def fetch_pbr_set(asset: str, resolution: str) -> dict | None:
    """Download one Poly Haven texture set's maps; returns {role: relative file}."""
    try:
        files = get_json(f"/files/{asset}")
    except Exception as error:  # noqa: BLE001 - report and skip unknown assets
        print(f"  skip {asset}: {error}", file=sys.stderr)
        return None
    roles = {}
    for key, role in MAP_ROLES.items():
        # Pattern-blend sets (e.g. fabric_pattern_05) ship colour variants (col_01..) instead
        # of a single Diffuse; the first variant stands in for the albedo map.
        source = files.get(key)
        if role == "rgb" and not source:
            source = files.get("col_01")
        entry = (source or {}).get(resolution) or {}
        url = (entry.get("png") or entry.get("jpg") or {}).get("url")
        if not url:
            continue
        target = PBR_DIR / asset / f"{role}.png"
        try:
            save_png(Image.open(io.BytesIO(fetch(url))), target)
        except Exception as error:  # noqa: BLE001
            print(f"  skip {asset}/{role}: {error}", file=sys.stderr)
            continue
        roles[role] = f"@indoor/assets/pbr/{asset}/{role}.png"
    return roles or None


def equirect_to_faces(equirect: Image.Image, face: int) -> Image.Image:
    """Six cube faces from an equirectangular image, OpenGL cube-map face order R L U D F B.

    Faces are laid out left to right in one row (gridlayout `RLUDFB`), which is what the
    MJCF skybox grid expects.
    """
    width, height = equirect.size
    pixels = np.asarray(equirect, dtype=np.float32) / 255.0
    # Normalised device coords per face pixel, then the view direction each texel sees.
    axis = np.linspace(-1.0, 1.0, face, dtype=np.float32)
    s, t = np.meshgrid(axis, axis)
    directions = {
        "R": (np.ones_like(s), -t, -s),
        "L": (-np.ones_like(s), -t, s),
        "U": (s, np.ones_like(s), t),
        "D": (s, -np.ones_like(s), -t),
        "F": (s, -t, np.ones_like(s)),
        "B": (-s, -t, -np.ones_like(s)),
    }
    grid = Image.new("RGB", (face * 6, face))
    for index, symbol in enumerate("RLUDFB"):
        dx, dy, dz = directions[symbol]
        length = np.sqrt(dx * dx + dy * dy + dz * dz)
        lon = np.arctan2(dz, dx)
        lat = np.arcsin(np.clip(dy / length, -1.0, 1.0))
        u = (lon / (2 * np.pi) + 0.5) * width
        v = (0.5 - lat / np.pi) * height
        x0 = np.floor(u).astype(np.int64) % width
        y0 = np.clip(np.floor(v).astype(np.int64), 0, height - 1)
        grid.paste(Image.fromarray((pixels[y0, x0] * 255).astype(np.uint8)), (index * face, 0))
    return grid


def fetch_skybox(asset: str, resolution: int = 512) -> str | None:
    try:
        files = get_json(f"/files/{asset}")
        url = files["tonemapped"]["url"]
    except Exception as error:  # noqa: BLE001
        print(f"  skip skybox {asset}: {error}", file=sys.stderr)
        return None
    try:
        source = Image.open(io.BytesIO(fetch(url)))
        source = source.resize((resolution * 2 * 2, resolution * 2), Image.LANCZOS)
        faces = equirect_to_faces(source, resolution)
        target = SKY_DIR / f"{asset}.png"
        save_png(faces, target)
    except Exception as error:  # noqa: BLE001
        print(f"  skip skybox {asset}: {error}", file=sys.stderr)
        return None
    return f"@indoor/assets/skyboxes/{asset}.png"


def write_index() -> None:
    """Regenerate data/pbr.ts and data/skyboxes.ts from what is on disk."""
    data_dir = HERE.parent / "data"
    pbr: dict[str, list[dict]] = {}
    for family, assets in FAMILIES.items():
        for asset in assets:
            folder = PBR_DIR / asset
            maps = {role: f"@indoor/assets/pbr/{asset}/{role}.png"
                    for role in ("rgb", "roughness", "metallic", "normal")
                    if (folder / f"{role}.png").exists()}
            # Albedo is required: materials.tsx selects sets by rgb and tints from it.
            if "rgb" in maps:
                pbr.setdefault(family, []).append({"name": asset, **maps})
    skyboxes = [{"name": asset, "file": f"@indoor/assets/skyboxes/{asset}.png", "mood": mood}
                for asset, mood in SKYBOXES.items() if (SKY_DIR / f"{asset}.png").exists()]
    (data_dir / "pbr.ts").write_text(
        "// Generated by tools/pbr.py; do not edit.\n"
        "// CC0 PBR map sets per material family (Poly Haven), as installed on disk.\n"
        "// Roles map to MJCF material layers: rgb, roughness, metallic, normal.\n"
        f"export default {json.dumps(pbr, indent=2)};\n"
    )
    (data_dir / "skyboxes.ts").write_text(
        "// Generated by tools/pbr.py; do not edit.\n"
        "// Skybox cube maps (1x6 grid, gridlayout RLUDFB) converted from Poly Haven HDRIs.\n"
        f"export default {json.dumps(skyboxes, indent=2)};\n"
    )
    print(f"indexed {sum(len(v) for v in pbr.values())} PBR sets, {len(skyboxes)} skyboxes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", default="1k", choices=["512", "1k", "2k"])
    parser.add_argument("--family", help="comma-separated families to fetch")
    parser.add_argument("--skybox-only", action="store_true")
    parser.add_argument("--no-index", action="store_true")
    args = parser.parse_args()
    families = FAMILIES
    if args.family:
        wanted = args.family.split(",")
        unknown = [w for w in wanted if w not in FAMILIES]
        if unknown:
            parser.error(f"unknown families {unknown}; choose from {', '.join(FAMILIES)}")
        families = {w: FAMILIES[w] for w in wanted}
    if not args.skybox_only:
        jobs = [asset for assets in families.values() for asset in assets]
        print(f"fetching {len(jobs)} PBR sets at {args.resolution}")
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda asset: fetch_pbr_set(asset, args.resolution), jobs))
        for asset, roles in zip(jobs, results):
            if roles:
                print(f"  {asset}: {', '.join(sorted(roles))}")
    if args.family is None or args.skybox_only:
        print(f"fetching {len(SKYBOXES)} skyboxes")
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(fetch_skybox, SKYBOXES))
        for asset, file in zip(SKYBOXES, results):
            if file:
                print(f"  {asset}")
    if not args.no_index:
        write_index()


if __name__ == "__main__":
    main()
