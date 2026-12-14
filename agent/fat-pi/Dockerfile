# The fat image with the Pi coding agent at the version Thinking Machines measured Inkling-2-Mini with (D61):
# the model card's Terminal-Bench 2.1 and PMPP-Hard rows say "pi v0.83.0". The fat image (r16) ships Pi 1.2.0 as a stock
# baseline; this layer replaces it, and nothing else.
ARG BASE=hermes-agent:v2026.9.24-x86_64-ubuntu2404-full-r16
FROM ${BASE}
ARG PI_VERSION=0.83.0
RUN npm uninstall -g @earendil-works/pi-coding-agent \
 && npm install -g --ignore-scripts "@earendil-works/pi-coding-agent@${PI_VERSION}" \
 && test "$(pi --version)" = "${PI_VERSION}" \
 && npm ls -g --all --json @earendil-works/pi-coding-agent > /usr/local/share/pi-coding-agent-tree.json
