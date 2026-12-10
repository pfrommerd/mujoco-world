// A mutable element tree (the subset of Python's xml.etree.ElementTree that the
// RoboCasa builders use), loaded from content and turned back into MJCF elements.
import {load, tree} from "mjcf";

export class Element {
  constructor(tag, attrib = {}, children = [], file = "", line = 0) {
    this.tag = tag;
    this.attrib = {};
    for (const [k, v] of Object.entries(attrib)) if (v !== undefined && v !== null) this.attrib[k] = str(v);
    this.children = children;
    this.file = file;
    this.line = line;
  }

  get(key, fallback = null) {
    return key in this.attrib ? this.attrib[key] : fallback;
  }

  set(key, value) {
    this.attrib[key] = str(value);
  }

  pop(key) {
    const value = this.get(key);
    delete this.attrib[key];
    return value;
  }

  update(values) {
    for (const [k, v] of Object.entries(values)) this.set(k, v);
  }

  append(child) {
    this.children.push(child);
    return child;
  }

  insert(index, child) {
    this.children.splice(index, 0, child);
  }

  remove(child) {
    const i = this.children.indexOf(child);
    if (i < 0) throw new Error(`<${child.tag}> is not a child of <${this.tag}>`);
    this.children.splice(i, 1);
  }

  // Preorder over this element and its descendants, optionally of one tag.
  iter(tag = null) {
    const out = [];
    (function visit(e) {
      if (tag === null || e.tag === tag) out.push(e);
      for (const c of e.children) visit(c);
    })(this);
    return out;
  }

  find(path) {
    return this.findall(path)[0] ?? null;
  }

  // ElementTree paths: steps separated by "/", "." (self), "*" (any), "" from
  // "//" (all descendants), each optionally filtered by [@attr] or [@attr='v'].
  findall(path) {
    let steps = path.split("/");
    let current = [this];
    if (steps[0] !== ".") steps = [".", ...steps];
    for (let i = 1; i < steps.length; i++) {
      const step = steps[i];
      if (step === "") {
        // "//": the next step matches any descendant.
        const next = steps[++i];
        current = unique(current.flatMap(e => e.iter().slice(1).filter(d => matches(d, next))));
      } else if (step === ".") {
        continue;
      } else {
        current = current.flatMap(e => e.children.filter(c => matches(c, step)));
      }
    }
    return current;
  }

  clone() {
    return new Element(this.tag, {...this.attrib}, this.children.map(c => c.clone()), this.file, this.line);
  }

  toTree() {
    return {tag: this.tag, attributes: {...this.attrib}, children: this.children.map(c => c.toTree()),
            file: this.file, line: this.line};
  }
}

function unique(list) {
  return [...new Set(list)];
}

function matches(e, step) {
  const m = /^([\w*-]+)(?:\[@([\w-]+)(?:=(?:"([^"]*)"|'([^']*)'))?\])?$/.exec(step);
  if (!m) throw new Error(`Unsupported element path step ${JSON.stringify(step)}`);
  const [, tag, attr, v1, v2] = m;
  if (tag !== "*" && e.tag !== tag) return false;
  if (attr === undefined) return true;
  const value = v1 ?? v2;
  return value === undefined ? attr in e.attrib : e.attrib[attr] === value;
}

// Python's str() of a scalar or " ".join of a list, as robosuite's array_to_string.
export function str(value) {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(str).join(" ");
  if (typeof value === "number") return Number.isInteger(value) && !Object.is(value, -0) ? String(value) : repr(value);
  if (typeof value === "boolean") return value ? "True" : "False";
  if (value === null || value === undefined) return "None";
  throw new TypeError(`Cannot format ${value}`);
}

function repr(x) {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  return String(x);
}

export const a2s = value => str(Array.from(value));
export const s2a = text => text.trim().split(/\s+/).map(x => (x === "None" ? null : Number(x)));

// A mutable copy of an element loaded with `load` (or a plain tree).
export function fromElement(node) {
  return new Element(node.tag, {...node.attributes}, node.children.map(fromElement), node.file, node.line);
}

const cache = new Map();

/// The parsed XML at a content URI, as a fresh mutable tree.
export function parse(uri) {
  if (!cache.has(uri)) cache.set(uri, fromElement(load(uri)));
  return cache.get(uri).clone();
}

/// The MJCF element of a mutable tree.
export function toMJCF(element) {
  return tree(element.toTree());
}

export function subElement(parent, tag, attrib = {}) {
  return parent.append(new Element(tag, attrib));
}

/// The directory part of a URI or path.
export const dirname = path => path.slice(0, path.lastIndexOf("/"));

/// `rel` resolved against directory `base`, normalizing "." and "..".
export function join(base, rel) {
  if (rel.includes("://") || rel.startsWith("/")) return rel;
  const [scheme, rest] = base.includes("://") ? [base.slice(0, base.indexOf("://") + 3), base.slice(base.indexOf("://") + 3)] : ["", base];
  const parts = rest.split("/").filter(p => p !== "" && p !== ".");
  const head = scheme ? [parts.shift()] : [];
  for (const part of rel.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") {
      if (!parts.length) throw new Error(`${rel} escapes ${base}`);
      parts.pop();
    } else {
      parts.push(part);
    }
  }
  return scheme + [...head, ...parts].join("/");
}
