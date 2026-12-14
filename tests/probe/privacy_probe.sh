#!/usr/bin/env bash
# On the HP: no conversation in the server's log (D23). Requests carrying a unique secret go through the success and
# the failure paths; then the container's whole log is searched for it.
set -uo pipefail
SECRET="SECRET-$(head -c 8 /dev/urandom | od -An -tx1 | tr -d ' \n')"
BASE=https://127.0.0.1:8100; CA=$HOME/inkling/tls/tls.crt
post() { printf '%s' "$2" > /tmp/privacy_body.json
          curl -s --cacert "$CA" -o /dev/null -w "%{http_code} " -H 'Content-Type: application/json' "$BASE$1" --data-binary @/tmp/privacy_body.json; }
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-a\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"$SECRET hello\"}]}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-b\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"$SECRET\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"$SECRET\",\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"$SECRET\"}}}}}]}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-c\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"$(python3 -c "print('$SECRET ' * 40000)")\"}]}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-d\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"$SECRET\"}],\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\",\"schema\":{\"type\":\"$SECRET\"}}}}"
post /v1/chat/completions "{\"model\":\"$SECRET\",\"kv_scope\":\"$SECRET-e\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"$SECRET\"}]}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-f\",\"chat_template\":\"$SECRET\",\"messages\":[{\"role\":\"user\",\"content\":\"$SECRET\"}]}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-g\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"http://$SECRET.invalid/x.png\"}}]}]}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-h\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$SECRET\"}}]}]}"
post /v1/messages "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-i\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"$SECRET\",\"text\":\"$SECRET\"}]}]}"
post /tokenize "{\"model\":\"inkling-2-mini\",\"prompt\":\"$SECRET\"}"
post /v1/chat/completions "{\"model\":\"inkling-2-mini\",\"kv_scope\":\"$SECRET-j\",\"max_tokens\":8,\"messages\":[{\"role\":\"$SECRET\",\"content\":\"$SECRET\"}]}"
echo
sleep 2
hits=$(docker logs inkling 2>&1 | grep -c "$SECRET")
echo "log lines holding the secret: $hits"
docker logs inkling 2>&1 | grep "$SECRET" | cut -c1-220 | head -12
[ "$hits" -eq 0 ]
