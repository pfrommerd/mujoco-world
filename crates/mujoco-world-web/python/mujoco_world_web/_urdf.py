"""Read the local meshes referenced by a URDF and give them portable paths."""

from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree


def bundle(path: Path, project_root: Path | None = None) -> tuple[bytes, dict[str, bytes]]:
    xml = path.read_bytes()
    try:
        root = ElementTree.fromstring(xml)
    except ElementTree.ParseError as error:
        raise ValueError(f"{path}: {error}") from error
    if root.tag != "robot":
        raise ValueError(f"{path}: expected a <robot> document")
    extension = root.find("mujoco")
    if extension is None:
        extension = ElementTree.SubElement(root, "mujoco")
    compiler = extension.find("compiler")
    if compiler is None:
        compiler = ElementTree.SubElement(extension, "compiler")
    mesh_dir = compiler.get("meshdir", compiler.get("assetdir", "")).replace("\\", "/")
    strip_path = compiler.get("strippath", "true") == "true"
    discard_visual = compiler.get("discardvisual", "true") == "true"

    assets: dict[str, bytes] = {}
    for link in root.findall("link"):
        for geom in link:
            if geom.tag != "collision" and (geom.tag != "visual" or discard_visual):
                continue
            mesh = geom.find("./geometry/mesh")
            if mesh is None:
                continue
            name = mesh.get("filename")
            if not name:
                raise ValueError(f"{path}: URDF mesh needs a filename")
            filename = name.replace("\\", "/")
            if strip_path:
                filename = filename.rsplit("/", 1)[-1]
            source = (path.parent / mesh_dir / filename).resolve(strict=True)
            if project_root is not None and not source.is_relative_to(project_root):
                raise ValueError(f"URDF mesh {name!r} is outside the project root")
            if not source.is_file():
                raise ValueError(f"URDF mesh {name!r} must be a regular file")
            data = source.read_bytes()
            portable = f"assets/{sha256(data).hexdigest()}{source.suffix.lower()}"
            assets[portable] = data
            mesh.set("filename", portable)

    compiler.set("strippath", "false")
    compiler.attrib.pop("meshdir", None)
    compiler.attrib.pop("assetdir", None)
    return ElementTree.tostring(root, encoding="utf-8"), assets
