"""Harbor's own Pi agent with one change: Pi is not downloaded inside the task (DeepSWE's tasks have no internet, and
opening it for the install would also let the agent reach GitHub during the task). A bundle of Node 22 and
@earendil-works/pi-coding-agent 0.83.0, built once on the HP (~/inkling/bench/pi-bundle), is mounted read-only at
/opt/pi; `~/.nvm/nvm.sh`, which Harbor's Pi agent sources before every command, puts it on PATH. Prompting, the endpoint
configuration and the trajectory are Harbor's Pi agent's code, unchanged (D38).

    harbor run ... --agent-import-path inkling_pi:PiOffline --mounts-json '[{"type": "bind", ...}]'

PiInImage is for the tasks rebuilt on the fat image (D62), where Pi 0.83.0 is part of the image (D61): nothing is
mounted; the install checks the image's Pi is that version and gives Harbor's Pi agent the `~/.nvm/nvm.sh` it sources.

    harbor run ... --agent-import-path inkling_pi:PiInImage

PiInkling is PiInImage with the image's Pi patched at install by agent/fat-pi/patches/ 01-08 (D64): each touched file
is checked to have its released bytes (or to be absent) before and its patched bytes after, or the trial stops; the
model's tokenizer is uploaded for patch 02 and Pi's retry budget is set.

    harbor run ... --agent-import-path inkling_pi:PiInkling
"""
import base64
import json
import os
import shlex
from pathlib import Path

from harbor.agents.installed.pi import Pi

PATCHES = Path(__file__).resolve().parents[2] / "agent" / "fat-pi" / "patches"

SHIM = 'export PATH=/opt/pi/node/bin:$PATH'


class PiOffline(Pi):
    async def install(self, environment) -> None:
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                'test -x /opt/pi/node/bin/pi || { echo "the Pi bundle is not mounted at /opt/pi" >&2; exit 1; }; '
                'mkdir -p "$HOME/.nvm" && '
                f"printf '%s\\n' '{SHIM}' > \"$HOME/.nvm/nvm.sh\" && "
                '. "$HOME/.nvm/nvm.sh" && pi --version'
            ),
        )


class PiInImage(Pi):
    async def install(self, environment) -> None:
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                'test "$(pi --version)" = 0.83.0 || { echo "this image has no Pi 0.83.0" >&2; exit 1; }; '
                'mkdir -p "$HOME/.nvm" && touch "$HOME/.nvm/nvm.sh" && pi --version'
            ),
        )


# The model's own vocabulary (tiktoken/tokenizer.model of the pinned model files, D1), for patch 02's exact counts.
TOKENIZER = Path(os.environ.get("INKLING_TOKENIZER", "~/inkling/models/Inkling-2-Mini/tiktoken/tokenizer.model")).expanduser()
TOKENIZER_SHA256 = "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8"
REMOTE_TOKENIZER = "/opt/inkling-pi/tokenizer.model"
# Pi's retry budget (D64): six tries with backoff from 2 s (2+4+...+64 s), where stock gives up after three (14 s)
# on a busy shared server. Written to the config directory Harbor's Pi agent runs Pi with (PI_CODING_AGENT_DIR).
SETTINGS = {"retry": {"maxRetries": 6, "baseDelayMs": 2000}}
PI_CONFIG_DIR = "/tmp/harbor-pi-agent"


class PiInkling(PiInImage):
    async def install(self, environment) -> None:
        sums = [line.split(maxsplit=2) for line in (PATCHES / "SHA256SUMS").read_text().splitlines() if line.strip()]

        def checks(when):
            out = []
            for h, w, f in sums:
                if w != when:
                    continue
                out.append(f"test ! -e {shlex.quote(f)}" if h == "absent"
                           else f"echo {shlex.quote(h + '  ' + f)} | sha256sum -c --quiet")
            return " && ".join(out)

        patches = sorted(PATCHES.glob("*.patch"))
        apply = " && ".join(
            f"echo {base64.b64encode(p.read_bytes()).decode()} | base64 -d | patch -p1 --forward --quiet" for p in patches)
        await environment.exec(f"mkdir -p {shlex.quote(str(Path(REMOTE_TOKENIZER).parent))}")
        await environment.upload_file(TOKENIZER, REMOTE_TOKENIZER)
        settings = base64.b64encode(json.dumps(SETTINGS).encode()).decode()
        await self.exec_as_agent(
            environment,
            command=(
                "set -euo pipefail; "
                'test "$(pi --version)" = 0.83.0 || { echo "this image has no Pi 0.83.0" >&2; exit 1; }; '
                f"echo {shlex.quote(TOKENIZER_SHA256 + '  ' + REMOTE_TOKENIZER)} | sha256sum -c --quiet; "
                'cd "$(npm root -g)/@earendil-works/pi-coding-agent"; '
                f"{checks('before')} && {apply} && {checks('after')}; "
                f"mkdir -p {PI_CONFIG_DIR} && chmod 700 {PI_CONFIG_DIR} && "
                f"echo {settings} | base64 -d > {PI_CONFIG_DIR}/settings.json; "
                'mkdir -p "$HOME/.nvm" && '
                f"echo 'export PI_INKLING_TOKENIZER={REMOTE_TOKENIZER}' > \"$HOME/.nvm/nvm.sh\" && "
                ". \"$HOME/.nvm/nvm.sh\" && pi --version"
            ),
        )
