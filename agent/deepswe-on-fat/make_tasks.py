"""DeepSWE's tasks rebuilt on the fat image (D62). For each task under <DeepSWE>/tasks: a copy under <out>/tasks whose
environment/Dockerfile is the task's own with its one `FROM public.ecr.aws/x8v8d7g8/mars-base:latest` line replaced by
the fat toolchain image, and whose task.toml names the image that Dockerfile builds. Nothing else of a task changes: its
instruction, tests, verifier and reference solution are DeepSWE's, byte for byte (checked: every other file's SHA-256).

Where a step of a task's Dockerfile no longer builds, it is replaced by a copy of what that step made, taken from the
task's own prebuilt image (the `docker_image` DeepSWE's task.toml names, which DeepSWE graded on): OVERRIDES, each with
the failure that called for it. Every other step runs as written.

Where a Python task's reference solution passes on its prebuilt image and not here, its Python packages are pinned to
the prebuilt image's (pins/<task>.txt, its `pip freeze --all`): pip resolves to them as a constraint from the first
step, so every install resolves to DeepSWE's versions, and a last step makes the venv exactly that set (D63).

    python3 make_tasks.py <DeepSWE dir> <out dir> <toolchain image>
"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

SRC, OUT, BASE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
MARS = "FROM public.ecr.aws/x8v8d7g8/mars-base:latest"


# What a step's failure was, and the rule: (a regular expression a RUN step's text must match, its replacement; "" drops
# the step, "{image}" is the task's prebuilt image). Measured 2026-11-28 by building each original Dockerfile on
# mars-base:latest itself (the same failure there, so drift, not the fat image; D63), except
# eicrud, whose step needs Debian: MongoDB publishes no 7.0 repository for Ubuntu 24.04.
CLONE = r"^RUN git clone "
PNPM_IGNORED_BUILDS = "pnpm 12 refuses dependencies' build scripts not approved (ERR_PNPM_IGNORED_BUILDS), on mars-base too"
APP = "COPY --from={image} /app /app"
# The pnpm a prebuilt image's tests ran: corepack's cache and pnpm's own home (the version a package.json's
# packageManager names, and its store). Without them pnpm fetches a version at test time, and a task has no network.
PNPM_HOME = "\n".join(["COPY --from={image} /root/.cache /root/.cache",
                       "COPY --from={image} /root/.local/share/pnpm /root/.local/share/pnpm",
                       # the pnpm itself: mars-base then had an older one (10.6.3, 10.26.1), which pnpm 12 is not
                       "COPY --from={image} /usr/lib/node_modules/pnpm /usr/lib/node_modules/pnpm",
                       "RUN ln -sf /usr/lib/node_modules/pnpm/bin/pnpm.cjs /usr/local/bin/pnpm && pnpm --version"])
OVERRIDES = {
    **{task: ([(CLONE, APP + "\n" + PNPM_HOME), (r"^RUN (corepack enable && )?pnpm install", "")], PNPM_IGNORED_BUILDS)
       for task in ("obsidian-linter-auto-table-of-contents", "obsidian-linter-link-format-conversion",
                    "obsidian-linter-scoped-ignore-markers", "optique-conditional-option-dependencies",
                    "true-myth-iterable-collection-combinators", "valibot-recursive-schema-composition")},
    "drizzle-orm-window-function-builders": (
        [(CLONE, APP + "\n" + PNPM_HOME), (r"^RUN pnpm install", "")],
        "its lockfile names drizzle-kit-0.25.0-b1faa33.tgz, which the registry no longer has (ERR_PNPM_FETCH_404)"),
    "dateutil-rfc5545-timezone-interop": (
        [(CLONE, APP), (r"^RUN mkdir -p src/dateutil/zoneinfo", "")],
        "pip downloads no python-dateutil source archive now, so the zoneinfo tarball step fails; the tarball is in /app"),
    "eicrud-keyset-pagination-cursor": (
        [(r"mongodb-org", "\n".join(
            [f"COPY --from={{image}} /usr/bin/{b} /usr/bin/{b}" for b in (
                "mongod", "mongos", "mongosh", "bsondump", "mongodump", "mongoexport", "mongofiles", "mongoimport",
                "mongorestore", "mongostat", "mongotop")]
            + ["COPY --from={image} /usr/lib/mongosh_crypt_v1.so /usr/lib/mongosh_crypt_v1.so",
               "COPY --from={image} /etc/mongod.conf /etc/mongod.conf",
               "RUN mongod --version | head -1 | grep -q 'db version v7.0.34'"]))],
        "MongoDB has no 7.0 apt repository for Ubuntu 24.04 (noble); mongodb-org 7.0.34's files are taken as installed"),
}


PINS = Path(__file__).resolve().parent / "pins"
PIN_HEAD = """# DeepSWE's own versions of this task's Python packages (its prebuilt image's pip freeze; D63)
COPY task-pins.txt /opt/task-pins.txt
ENV PIP_CONSTRAINT=/opt/task-pins.txt
"""
PIN_TAIL = """# The venv made exactly the prebuilt image's set, and pip left unconstrained for the agent (D63)
RUN pip install -q --no-deps -r /opt/task-pins.txt \\
 && pip freeze --all --exclude-editable | sort > /tmp/have.txt && sort /opt/task-pins.txt > /tmp/want.txt \\
 && comm -23 /tmp/have.txt /tmp/want.txt | sed 's/[=@ ].*//' | xargs -r pip uninstall -y -q \\
 && pip freeze --all --exclude-editable | sort | cmp - /tmp/want.txt && rm /tmp/have.txt /tmp/want.txt
ENV PIP_CONSTRAINT=
"""


def steps(text: str) -> list[str]:
    """A Dockerfile's instructions, each with its continuation lines."""
    out, cur = [], ""
    for line in text.splitlines(keepends=True):
        cur += line
        if not line.rstrip("\n").endswith("\\"):
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


n = 0
for task in sorted(p for p in (SRC / "tasks").iterdir() if (p / "task.toml").is_file()):
    dst = OUT / "tasks" / task.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(task, dst)
    docker = dst / "environment" / "Dockerfile"
    lines = docker.read_text().splitlines(keepends=True)
    froms = [i for i, l in enumerate(lines) if l.strip().upper().startswith("FROM ")]
    assert len(froms) == 1 and lines[froms[0]].strip() == MARS, (task.name, [lines[i] for i in froms])
    lines[froms[0]] = f"FROM {BASE}\n"
    toml = dst / "task.toml"
    text = toml.read_text()
    if task.name in OVERRIDES:
        rules, why = OVERRIDES[task.name]
        prebuilt = re.search(r'^docker_image = "(.*)"$', text, flags=re.M)[1]
        parts = steps("".join(lines))
        for pattern, replacement in rules:
            hit = [i for i, step in enumerate(parts) if step.startswith("RUN") and re.search(pattern, step, flags=re.M)]
            assert len(hit) == 1, (task.name, pattern, len(hit))
            parts[hit[0]] = (f"# {why}\n" + replacement.format(image=prebuilt) + "\n") if replacement else "# (a step dropped here: what it made is in the copied /app)\n"
        lines = ["".join(parts)]
    pins = PINS / f"{task.name}.txt"
    if pins.is_file():
        wanted = [l for l in pins.read_text().splitlines() if l and not l.startswith("-e ")]
        assert all("==" in l for l in wanted), task.name
        (dst / "environment" / "task-pins.txt").write_text("\n".join(wanted) + "\n")
        parts = steps("".join(lines))
        first = next(i for i, step in enumerate(parts) if step.upper().startswith("FROM "))
        last = max(i for i, step in enumerate(parts) if step.upper().startswith("CMD"))
        parts = parts[:first + 1] + [PIN_HEAD] + parts[first + 1:last] + [PIN_TAIL] + parts[last:]
        lines = ["".join(parts)]
    docker.write_text("".join(lines))
    image = f"inkling-deepswe-fat:{task.name}"
    text, k = re.subn(r'^docker_image = ".*"$', f'docker_image = "{image}"', text, flags=re.M)
    assert k == 1, task.name
    toml.write_text(text)
    for f in task.rglob("*"):
        if f.is_file() and f.relative_to(task).as_posix() not in ("environment/Dockerfile", "task.toml"):
            assert sha(f) == sha(dst / f.relative_to(task)), f
    n += 1
print(f"{n} tasks written to {OUT / 'tasks'}")
