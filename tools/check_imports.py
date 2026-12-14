"""Static check: every `from vllm.X import Y` in the given files resolves in the tree (module file exists and Y is
defined, imported or re-exported at its top level)."""
import ast, sys, pathlib
root = pathlib.Path(sys.argv[1])
def mod_path(mod):
    p = root.joinpath(*mod.split("."))
    for c in (p.with_suffix(".py"), p / "__init__.py"):
        if c.exists(): return c
    return None
cache = {}
def top_names(path):
    if path in cache: return cache[path]
    names = set(); tree = ast.parse(path.read_text())
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for x in ast.walk(t):
                    if isinstance(x, ast.Name): names.add(x.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names: names.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.Constant) and isinstance(n.value, str): names.add(n.value)  # __getattr__ lazy maps
    cache[path] = names; return names
bad = 0
for f in sys.argv[2:]:
    f = pathlib.Path(f); tree = ast.parse(f.read_text())
    pkg = ".".join(f.relative_to(root).with_suffix("").parts[:-1])
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            mod = n.module or ""
            if n.level:
                base = pkg.split("."); base = base[: len(base) - (n.level - 1)]
                mod = ".".join(base + ([mod] if mod else []))
            if not mod.startswith("vllm"): continue
            mp = mod_path(mod)
            if mp is None:
                print(f"{f}:{n.lineno}: missing module {mod}"); bad += 1; continue
            for a in n.names:
                if a.name == "*" : continue
                if mod_path(mod + "." + a.name): continue
                if a.name not in top_names(mp):
                    print(f"{f}:{n.lineno}: {mod} has no {a.name}"); bad += 1
print("unresolved:", bad)
