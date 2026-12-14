"""A strict reader of GET /v1/load_balancer/stats, schema 8 and the schemas 7 and 6 before it: what EDK's load balancer refuses.

It is the Python model of EDK's reader, the one both Muse's checking programs (muse-check, muse-tier-check) and Muse's unit tests judge the
statistics by, so that a document these accept is a document EDK's poller accepts and acts on, and the checks do not pass a server that EDK
would count blind. The Rust it models is balancer/src/poller.rs `judge` (the order of its judgments), report.rs `refusals` (the shape by
`schema::check`, then `invariants`, which holds `figures_bounded`, `nulls_named` and what `served::read` refuses) and `later`, served.rs
`read` and `must_serve`; each function below names its twin. When the load balancer's reader changes, this file changes with it: that is
the contract the load balancer's statistics tests hold both ends to.

refusals(document, schema) lists everything wrong with a document, nothing when it is good; a reader acts on a document only when the list
is empty. The schema of the document's version (serve/load-balancer-stats-8.schema.json is 8's, serve/load-balancer-stats-7.schema.json 7's,
serve/load-balancer-stats-6.schema.json 6's) holds the shape, closed at every object, and invariants() what a shape cannot say; 7 adds the host's
network and the cap on one request's prefill a step (`tokens.long_prefill_token_threshold`), which 6 does not have, and 8 what a turn resumes from
the CPU KV tier for each line (`cpu_resumable_tokens`, never more than the length the tier retains of it), which 7 does not have. Between two documents of one server, later() holds what a sequence must
keep. Judge is the poller's own order, read after read, for one server: JSON, the version, the document, the model, the sequence, the form.

The words of a refusal name paths and numbers and repeat a server's own word in a few of them, so Judge says a failure as a category and a
count only (`said`): the checking programs print what a server may not choose.
"""
import math
import re
import time
import urllib.error

SCHEMA_VERSION = 8
EARLIER_SCHEMA_VERSION = 6  # what a request that names no schema is answered
SCHEMA_VERSIONS = (6, 7, 8)
TELEMETRY_SCHEMA_VERSION = 3
# The readings' version each schema holds.
TELEMETRY_SCHEMA_VERSIONS = {6: 2, 7: 3, 8: 3}
ROLES = ("model", "cache", "shm")
# A key of a route's form: 1 to 64 letters, digits or _, and an optional [] after (a form's repeated part). A shape cannot
# say it, so the reader holds it.
SERVED_KEY = re.compile(r"[A-Za-z0-9_]{1,64}(\[\])?")
STATES = ("running", "waiting", "retained_gpu", "retained_cpu")
KINDS = ("agent", "subagent", "fork", "oneshot", "unstated")


def _is(value, kind):
    if kind == "null":
        return value is None
    if kind == "boolean":
        return type(value) is bool
    if kind == "integer":
        return type(value) is int
    if kind == "number":
        return type(value) in (int, float) and math.isfinite(value)
    if kind == "string":
        return type(value) is str
    if kind == "array":
        return type(value) is list
    if kind == "object":
        return type(value) is dict
    raise ValueError(kind)


def shape(value, schema, root, where="$"):
    """What is wrong with ``value`` under ``schema``: the keywords the schema file uses, and no others."""
    if "$ref" in schema:
        return shape(value, root["$defs"][schema["$ref"].rsplit("/", 1)[1]], root, where)
    if "oneOf" in schema:
        passing = [option for option in schema["oneOf"] if not shape(value, option, root, where)]
        return [] if len(passing) == 1 else [f"{where}: fits {len(passing)} of its {len(schema['oneOf'])} forms"]
    wrong = []
    if "type" in schema:
        kinds = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is(value, kind) for kind in kinds):
            return [f"{where}: {value!r} is not {' or '.join(kinds)}"]
    if "const" in schema and (type(value) is not type(schema["const"]) or value != schema["const"]):
        wrong.append(f"{where}: {value!r} is not {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        wrong.append(f"{where}: {value!r} is not one of {schema['enum']}")
    if "minimum" in schema and _is(value, "number") and value < schema["minimum"]:
        wrong.append(f"{where}: {value!r} is below {schema['minimum']}")
    if "pattern" in schema and _is(value, "string") and not re.fullmatch(schema["pattern"], value):
        wrong.append(f"{where}: {value!r} does not match {schema['pattern']}")
    if _is(value, "array") and "items" in schema:
        for index, item in enumerate(value):
            wrong += shape(item, schema["items"], root, f"{where}[{index}]")
    if _is(value, "object"):
        properties, patterns = schema.get("properties", {}), schema.get("patternProperties", {})
        for name in schema.get("required", ()):
            if name not in value:
                wrong.append(f"{where}: no {name}")
        for name, item in value.items():
            at = f"{where}.{name}"
            if name in properties:
                wrong += shape(item, properties[name], root, at)
                continue
            matching = [p for p in patterns if re.fullmatch(p, name)]
            if matching:
                wrong += shape(item, patterns[matching[0]], root, at)
            elif schema.get("additionalProperties") is False:
                wrong.append(f"{where}: {name} is not a field of this schema")
            elif isinstance(schema.get("additionalProperties"), dict):
                wrong += shape(item, schema["additionalProperties"], root, at)
    return wrong


# The bounds of report.rs: no engine says more.
SEATS_MOST = 65_536  # the scheduler walks the seats one by one
COUNT_MOST = 1 << 32  # the most of any count it adds
TOKENS_MOST = 1 << 40  # the most tokens a line may say it computed or holds, and the most any figure may be
BYTES_MOST = 1 << 60  # a figure of bytes (its name ends in `_bytes`)
# The bounds of served.rs on a form.
ROUTES_MOST, FIELDS_MOST, VALUES_MOST = 64, 1_024, 64
GENERATION_ROUTES = ["/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses"]
COUNTING_ROUTES = ["/detokenize", "/tokenize", "/v1/messages/count_tokens"]
SPEECH_ROUTE = "/v1/audio/transcriptions"
# What the load balancer sets on a request it sends on each route, whatever its client sent: served.rs `own`.
OWN = {
    "/v1/chat/completions": ["cache_salt", "kv_scope", "kv_scope_kind", "kv_scope_parent", "stream_options"],
    "/v1/completions": ["cache_salt", "kv_scope", "kv_scope_kind", "kv_scope_parent", "stream_options"],
    "/v1/responses": ["cache_salt", "kv_scope", "kv_scope_kind", "kv_scope_parent"],
    "/v1/messages": ["cache_salt", "kv_scope", "kv_scope_kind", "kv_scope_parent"],
    "/tokenize": ["cache_salt"],
    "/v1/messages/count_tokens": ["cache_salt"],
    SPEECH_ROUTE: ["file", "stream_include_usage"],
}


def _at(value, *path):
    """serde_json's indexing: what is at `path`, or null (None) where a step is not there."""
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _int(value, *path):
    """report.rs `int`: a whole number of 0 or more, else 0 (`as_u64().unwrap_or(0)`)."""
    found = _at(value, *path)
    return found if type(found) is int and found >= 0 else 0


def _number(value, *path):
    """`as_f64()`: a number as a float, None where it is none."""
    found = _at(value, *path)
    return float(found) if type(found) in (int, float) else None


def blocks_of(tokens, gpu):
    """sched/types.rs `Geometry::blocks`: the blocks a line of ``tokens`` takes: each full-attention group one per block, each
    sliding-window group at most its cap."""
    size = _int(gpu, "block_size_tokens")
    n = -(-tokens // max(size, 1))
    caps = [cap for cap in (_at(gpu, "sliding_window_group_cap_blocks") or []) if type(cap) is int and cap >= 0]
    return _int(gpu, "full_attention_groups") * n + sum(min(n, cap) for cap in caps)


def _nulls_named(where, value):
    """report.rs `nulls_named`: every object holding an "unreadable": its nulls and its keys are the same names. `server.served` is a
    form, never readings, and is left out."""
    wrong = []
    if isinstance(value, list):
        for index, item in enumerate(value):
            wrong += _nulls_named(f"{where}[{index}]", item)
    elif isinstance(value, dict):
        if isinstance(value.get("unreadable"), dict):
            nulls = {key for key, item in value.items() if item is None}
            if set(value["unreadable"]) != nulls:
                wrong.append(f"{where}: its nulls are not its unreadable")
        for key, item in value.items():
            if key != "unreadable" and not (where == "server" and key == "served"):
                wrong += _nulls_named(f"{where}.{key}", item)
    return wrong


def _figures_bounded(value, at, wrong):
    """report.rs `figures_bounded`: every figure of a document within its bound (2^40; a figure of bytes, 2^60), wherever it is.
    A form (`server.served`) holds what a client may send, not figures."""
    if type(value) in (int, float):
        past = abs(value) > (BYTES_MOST if at.endswith("_bytes") else TOKENS_MOST)
        if past:
            wrong.append(f"{at} is past what any engine says")
        return not past
    # Short-circuiting, as report.rs's `.all` is: the first figure past its bound is the one said.
    if isinstance(value, list):
        return all(_figures_bounded(item, f"{at}[{n}]", wrong) for n, item in enumerate(value))
    if isinstance(value, dict):
        return all(_figures_bounded(item, name if not at else f"{at}.{name}", wrong)
                   for name, item in value.items() if not (at == "server" and name == "served"))
    return True


def served_read(document):
    """served.rs `read`: a document's form, `server.served` of schema 6 and every schema after it, checked whole; None (undeclared)
    for a schema before 6. Returns (form, "") or (None, the words of what is wrong with it). A form is {route: (closed, {key: rule})}
    for the routes the load balancer sends (a rule is None for any value, else the list of values), and the count of the others."""
    version = document.get("schema_version") if isinstance(document, dict) else None
    if type(version) is not int or version < 6:
        return None, ""
    served = _at(document, "server", "served")
    if not isinstance(served, list):
        return None, "server.served is not a list"
    if len(served) > ROUTES_MOST:
        return None, f"server.served lists more than {ROUTES_MOST} routes"
    routes, last = {}, None
    sent = set(GENERATION_ROUTES) | set(COUNTING_ROUTES) | {SPEECH_ROUTE}
    for n, entry in enumerate(served):
        at = f"server.served[{n}]"
        route = _at(entry, "route")
        if not (isinstance(route, str) and route.startswith("/") and len(route.encode()) <= 128):
            return None, f"{at}.route is not a route"
        if last is not None and route <= last:
            return None, f"{at}: its routes are not each once and ascending"
        last = route
        others = _at(entry, "others")
        if others not in ("refused", "ignored"):
            return None, f"{at}.others is not refused or ignored"
        given = _at(entry, "fields")
        if not isinstance(given, dict):
            return None, f"{at}.fields is not an object"
        if len(given) > FIELDS_MOST:
            return None, f"{at}.fields lists more than {FIELDS_MOST} keys"
        fields, previous = {}, None
        for place, (name, rule) in enumerate(given.items()):
            if not SERVED_KEY.fullmatch(name):
                return None, f"{at}.fields: a key that is not 1 to 64 letters, digits or _ (a form's list ends in [])"
            if previous is not None and name.encode() <= previous.encode():
                return None, f"{at}.fields: its keys are not each once and ascending"
            previous = name
            if rule is None:
                fields[name] = None
            elif isinstance(rule, list) and len(rule) <= VALUES_MOST:
                fields[name] = rule
            else:
                return None, f"{at}.fields[{place}]: a rule is null or a list of at most {VALUES_MOST} values"
        if route in sent:
            routes[route] = (others == "refused", fields)
    return routes, ""


def must_serve(form, kind="chat"):
    """served.rs `must_serve`: what a server of this kind must declare: each route the load balancer sends it, and on each route
    that refuses what it does not apply, each of the load balancer's own fields, any value. An undeclared form (None) has nothing to
    check. Returns "" or the words."""
    if form is None:
        return ""
    for route in (GENERATION_ROUTES + COUNTING_ROUTES) if kind == "chat" else [SPEECH_ROUTE]:
        if route not in form:
            return f"its form does not list {route}, which this balancer sends it: it is not this release's patched vLLM"
        closed, fields = form[route]
        if not closed:
            continue
        for key in OWN.get(route, []):
            if key not in fields or fields[key] is not None:
                return (f"it does not apply {key} on {route}, any value, which this balancer sends there: it is not this release's "
                        "patched vLLM")
    return ""


def speech_claim(form):
    """What this release's server says of the speech route, beside `must_serve` (which is served.rs's, and lets a speech route that checks
    nothing through whatever its fields): a form that lists /v1/audio/transcriptions says what it does with the keys the load balancer
    sends on it (the audio file and whether the stream says its usage): each is declared, by the form's own rule representation (a rule
    of null for any value, or the list of values it takes: an empty list is a key it refuses), served or restricted as the server says.
    A text model's server mounts no speech route and lists none, which is no claim and passes; a server that lists it and says nothing
    of one of the keys claims to transcribe and declares nothing it does with it, which is this program's own refusal. Returns "" or the
    words."""
    if form is None or SPEECH_ROUTE not in form:
        return ""
    _, fields = form[SPEECH_ROUTE]
    for key in OWN[SPEECH_ROUTE]:
        if key not in fields:
            return f"it lists {SPEECH_ROUTE} and does not declare {key} there, which this balancer sends there: it is not this release's patched vLLM"
    return ""


def _storage_and_memory(host, need):
    """report.rs `storage_and_memory` (a document of 5 or later): the host's memory used is its total less what is available, where all
    three are read; each filesystem of its storage is named once, by its role, and its used and free fit in its size."""
    memory = _at(host, "memory")
    total, available, used = (_number(memory, key) for key in ("total_bytes", "available_bytes", "used_bytes"))
    if None not in (total, available, used):
        whole = [_at(memory, key) for key in ("total_bytes", "available_bytes", "used_bytes")]
        if all(type(value) is int and value >= 0 for value in whole):
            consistent = whole[2] == max(0, whole[0] - whole[1])
        else:
            consistent = used == max(total - available, 0.0)
        need(consistent, "telemetry.host.memory.used_bytes is not its total less what is available")
    roles = set()
    for entry in _at(host, "storage") or []:
        role = _at(entry, "role") if isinstance(_at(entry, "role"), str) else ""
        need(role not in roles, "telemetry.host.storage names a filesystem twice")
        roles.add(role)
        total, free, used = (_number(entry, key) for key in ("total_bytes", "free_bytes", "used_bytes"))
        need(all(value is None or value >= 0 for value in (total, free, used)), f"telemetry.host.storage.{role}: a size below 0")
        if total is not None and free is not None:
            need(free <= total, f"telemetry.host.storage.{role}: more free than its size")
        if total is not None and used is not None:
            need(used <= total, f"telemetry.host.storage.{role}: more used than its size")
        if None not in (total, free, used):
            whole = [_at(entry, key) for key in ("total_bytes", "free_bytes", "used_bytes")]
            if all(type(value) is int and value >= 0 for value in whole):
                fit = whole[2] + whole[1] <= whole[0]
            else:
                fit = used + free <= total
            need(fit, f"telemetry.host.storage.{role}: used and free are more than its size")


def _network(network, need):
    """report.rs `network` (a document of 7): a section that could not be read is null whole; its two rates are read together or neither is,
    and a rate that is read has the devices it was counted over and their scope."""
    if network is None:
        return
    rx, tx = _number(network, "rx_bytes_per_second"), _number(network, "tx_bytes_per_second")
    need((rx is None) == (tx is None), "telemetry.host.network: its two rates are not read together")
    need(rx is None or (type(_at(network, "devices")) is int and _at(network, "devices") >= 0
                        and isinstance(_at(network, "scope"), str)),
         "telemetry.host.network: a rate read without the devices and scope it was counted over")


def invariants(d):
    """report.rs `invariants`: what the document must say of itself, for a document whose shape is right."""
    wrong = []

    def need(fact, what):
        if not fact:
            wrong.append(what)

    requests, tokens, capacity, server = (_at(d, key) for key in ("requests", "tokens", "capacity", "server"))
    gpu, cpu, scopes = _at(d, "kv_cache", "gpu"), _at(d, "kv_cache", "cpu"), _at(d, "scopes")
    tier = _at(cpu, "enabled") is True
    max_model_len = _int(tokens, "max_model_len")

    # The server knows what it is, and says the same in each place.
    need(_at(server, "bundle") is not None and _at(server, "plan") is not None, "server: its build or plan is not known")
    need(type(_at(server, "max_model_len")) is int and _at(server, "max_model_len") == max_model_len,
         "server.max_model_len is not tokens.max_model_len")
    offloading = _number(server, "kv_offloading_gib") or 0.0
    need((offloading > 0.0) == tier, "server.kv_offloading_gib and kv_cache.cpu.enabled disagree")
    need((_at(scopes, "cpu") is not None) == tier, "scopes.cpu and kv_cache.cpu.enabled disagree")
    if tier:
        need(_number(cpu, "configured_gib") == offloading, "kv_cache.cpu.configured_gib is not the server's")
        need(_int(cpu, "capacity_tokens") == _int(cpu, "total_chunks") * _int(cpu, "chunk_size_tokens"), "kv_cache.cpu: capacity_tokens")
        need(max(_int(cpu, "cached_chunks"), _int(cpu, "retained_chunks")) <= _int(cpu, "total_chunks"), "kv_cache.cpu: chunks over total")

    # Requests.
    max_seqs = _int(requests, "max_num_seqs")
    need(max_seqs <= SEATS_MOST, "requests.max_num_seqs is past 65,536, no engine's")
    need(_int(requests, "waiting") <= COUNT_MOST, "requests.waiting is past 2^32, no engine's")
    need(_int(gpu, "total_blocks") <= COUNT_MOST, "kv_cache.gpu.total_blocks is past 2^32, no engine's")
    need(_int(requests, "running") <= max_seqs, "requests.running is over max_num_seqs")
    need(_int(requests, "free_seq_slots") <= max_seqs, "requests.free_seq_slots is over max_num_seqs")
    need(max_seqs >= 1, "requests.max_num_seqs is 0: an engine that runs nothing")
    need(_int(tokens, "max_num_batched_tokens") >= 1, "tokens.max_num_batched_tokens is 0: an engine that takes no prefill")
    need(_int(requests, "running") + _int(requests, "free_seq_slots") <= max_seqs,
         "requests: running and free_seq_slots together are over max_num_seqs")
    need(_int(requests, "prefill_in_flight") <= _int(requests, "running"), "requests.prefill_in_flight is over running")
    need((_at(requests, "oldest_waiting_arrival_time") is None) == (_int(requests, "waiting") == 0),
         "requests: oldest_waiting_arrival_time and waiting disagree")

    # The cache: every usable block in one state, and the geometry every length is counted by.
    blocks = _at(gpu, "blocks")
    total, block_size = _int(gpu, "total_blocks"), _int(gpu, "block_size_tokens")
    need(sum(_int(blocks, key) for key in ("in_use", "retained", "other_cached", "empty")) == total,
         "kv_cache.gpu.blocks do not sum to total_blocks")
    need(block_size > 0 and total > 0, "kv_cache.gpu: an empty cache")
    if block_size > 0:
        need(blocks_of(max_model_len, gpu) == _int(gpu, "blocks_per_full_context_seq"),
             "kv_cache.gpu.blocks_per_full_context_seq is not its geometry's")

    # Capacity, by length: the arithmetic a reader can do itself, done alike.
    rows = [row for row in (_at(capacity, "by_length") or []) if isinstance(row, dict)]
    need(bool(rows) and _int(rows[-1], "tokens") == max_model_len, "capacity.by_length does not end at the context")
    need(all(_int(a, "tokens") < _int(b, "tokens") for a, b in zip(rows, rows[1:])), "capacity.by_length is not ascending")
    free = _int(gpu, "allocatable_blocks_above_watermark")
    watermark = _int(gpu, "watermark_blocks")
    need(watermark < total, "kv_cache.gpu.watermark_blocks leaves no cache to use")
    need(free <= max(0, max(0, total - watermark) - _int(blocks, "in_use")),
         "kv_cache.gpu.allocatable_blocks_above_watermark is over the blocks that are not in use, less the watermark")
    empty = max(0, _int(blocks, "empty") - watermark)
    after = max(0, free - _int(capacity, "running_growth_blocks"))
    cpu_tokens = _int(cpu, "capacity_tokens") if tier else 0
    cpu_empty = _int(cpu, "empty_chunks") * _int(cpu, "chunk_size_tokens") if tier else 0
    for row in rows:
        size, length = _int(row, "blocks"), _int(row, "tokens")
        if length == 0 or block_size == 0 or size != blocks_of(length, gpu) or size == 0:
            wrong.append(f"capacity.by_length: {length} tokens are not {size} blocks")
            continue
        for field, value in (("gpu_total", total // size), ("gpu_empty", empty // size), ("gpu_free", free // size),
                             ("gpu_free_after_growth", after // size), ("cpu_total", cpu_tokens // length),
                             ("cpu_empty", cpu_empty // length)):
            need(_int(row, field) == value, f"capacity.by_length {length}: {field} is not {value}")
    if rows:
        last = rows[-1]
        need(_int(last, "gpu_total") == _int(capacity, "gpu_full_context_seqs_total"), "capacity: gpu total disagrees with by_length")
        need(_int(last, "gpu_free") == _int(capacity, "gpu_full_context_seqs_allocatable"), "capacity: gpu free disagrees with by_length")
        need(_int(last, "cpu_total") == _int(capacity, "cpu_full_context_seqs_total"), "capacity: cpu total disagrees with by_length")

    # The lines: each counted once, by kind or as unlisted; each entry's state and lineage its own.
    directory = _at(scopes, "directory") if isinstance(_at(scopes, "directory"), dict) else {}
    counts, kinds, unlisted = _at(scopes, "counts"), _at(scopes, "kinds"), _at(scopes, "unlisted")
    need(len(directory) <= _int(scopes, "directory_limit"), "scopes.directory is over its limit")
    unlisted_sum = sum(_int(unlisted, state) for state in STATES)
    need(_at(scopes, "directory_truncated") is (unlisted_sum > 0), "scopes.directory_truncated and unlisted disagree")
    entries = [entry for entry in directory.values()]
    for state in STATES:
        here = sum(1 for entry in entries if _at(entry, "state") == state)
        need(sum(_int(kinds, kind, state) for kind in KINDS) == here, f"scopes.kinds counts {state} other than the directory")
        need(here + _int(unlisted, state) == _int(counts, state), f"scopes.counts.{state} is not listed plus unlisted")
    for kind in KINDS:
        for state in STATES:
            here = sum(1 for entry in entries if _at(entry, "kind") == kind and _at(entry, "state") == state)
            need(_int(kinds, kind, state) == here, f"scopes.kinds.{kind}.{state} is not the directory's")
    for digest, entry in directory.items():
        where = digest[:12]
        state, kind, parent = _at(entry, "state"), _at(entry, "kind"), _at(entry, "parent")
        state = state if isinstance(state, str) else ""
        running, waiting = _int(entry, "running_requests"), _int(entry, "waiting_requests")
        need((state == "running") == (running > 0), f"{where}: its state and running_requests disagree")
        need(state != "waiting" or waiting > 0, f"{where}: waiting with no request waiting")
        need(not state.startswith("retained") or running + waiting == 0, f"{where}: at rest with requests")
        need(running <= SEATS_MOST and waiting <= COUNT_MOST, f"{where}: its requests are past any engine's")
        need(_int(entry, "gpu_retained_blocks") <= total, f"{where}: more blocks than the cache has")
        need(all(_int(entry, field) <= TOKENS_MOST for field in ("computed_tokens", "gpu_resumable_tokens", "cpu_retained_tokens")),
             f"{where}: tokens past any context")
        if type(d.get("schema_version")) is int and d["schema_version"] >= 8:
            # report.rs: what a turn resumes from the tier is a prefix of what the tier retains of the line.
            need(_int(entry, "cpu_resumable_tokens") <= _int(entry, "cpu_retained_tokens"),
                 f"{where}: more tokens resumable from the CPU tier than it retains")
        need(state != "retained_cpu" or _int(entry, "gpu_retained_blocks") == 0, f"{where}: on the GPU as well")
        need(state != "retained_cpu" or tier, f"{where}: in a CPU tier this server has not")
        need(_int(entry, "gpu_unique_blocks") + _int(entry, "gpu_shared_blocks") <= _int(entry, "gpu_retained_blocks"), f"{where}: its blocks")
        if kind in ("subagent", "fork"):
            need(parent is not None, f"{where}: a {kind} with no parent")
        elif kind in ("agent", "unstated"):
            need(parent is None, f"{where}: {kind} with a parent")
        need(parent != digest, f"{where}: its own parent")

    # The readings.
    telemetry = _at(d, "telemetry")
    gpus = _at(telemetry, "gpus")
    if _at(gpus, "count") is not None and _at(gpus, "devices") is not None:
        devices = _at(gpus, "devices")
        need(type(_at(gpus, "count")) is int and isinstance(devices, list) and _at(gpus, "count") == len(devices),
             "telemetry.gpus.count is not its devices")
    version = d.get("schema_version") if isinstance(d, dict) else None
    if type(version) is int and version >= 5:
        _storage_and_memory(_at(telemetry, "host"), need)
    if type(version) is int and version >= 7:
        _network(_at(telemetry, "host", "network"), need)
    # What a shape cannot say of a form: routes and keys each once and in order, keys well named (served::read).
    _, words = served_read(d)
    if words:
        need(False, words)
    wrong += _nulls_named("telemetry", telemetry)
    wrong += _nulls_named("server", server)
    _figures_bounded(d, "", wrong)
    return wrong


def refusals(document, schema):
    """report.rs `refusals`: everything wrong with ``document``, nothing when a reader may act on it: the shape first (schema::check),
    and only a document of the right shape is held to its invariants."""
    wrong = shape(document, schema, schema)
    return wrong or invariants(document)


def later(earlier, now):
    """report.rs `later`: what is wrong with ``now`` following ``earlier`` from the same server: a sequence that went back, or a
    server that changed its identity within one instance. Another instance_id is a server that started again: everything a reader holds
    of it goes, and nothing is wrong with that. `timestamp` is the host's wall clock, which steps back whenever it is set with the
    instance running: no fault of a document, and not judged."""
    if earlier["instance_id"] != now["instance_id"]:
        return []
    wrong = []
    if now["state_seq"] < earlier["state_seq"]:
        wrong.append("state_seq went back")
    if now["server"] != earlier["server"]:
        wrong.append("the server's identity changed within one instance")
    return wrong


# What Judge says of a statistics document it does not accept, each a sentence of this program's own: the category (the server's words are
# never repeated) and, where a count is a figure of the document's own, the number of its reasons, which no server writes.
NOT_JSON = "its document is not JSON"
OTHER_SCHEMA = "it reports a schema this reader has no file for"
REFUSED = "its document was refused by the schema or the invariants"
OTHER_MODEL = "it serves another model than the one named"
WENT_BACK = "its document went back"
FORM = "its form is not this release's patched vLLM's"


def schemas_in(folder):
    """{8: schema, 7: schema, 6: schema} read from the three versioned schema files in `folder` (serve/'s: 8 and 7 are the twins of EDK's `stats-schema-8.json` and
    `stats-schema-7.json`, the tolerant 7 that takes the optional counters, 6 of its 6)."""
    import json
    import os
    return {version: json.load(open(os.path.join(folder, name), encoding="utf-8"))
            for version, name in ((8, "load-balancer-stats-8.schema.json"), (7, "load-balancer-stats-7.schema.json"),
                                  (6, "load-balancer-stats-6.schema.json"))}


class Judge:
    """One server's reads, judged as EDK's poller judges them (poller.rs `judge`, in its order): complete JSON; a schema it reads; the
    document whole (`refusals`); the model it is named for; the sequence against the last good document of the same server (`later`);
    its form (`must_serve`, and `speech_claim`: a form that lists the speech route declares its keys). `read` returns None for a document EDK accepts, else (a sentence from above, a count): the number of the
    document's refusals, 0 where it is not a count. A good document is the one the next is judged against, as the poller keeps it."""

    def __init__(self, schemas, model, kind="chat"):
        self.schemas, self.model, self.kind = schemas, model, kind
        self.previous = None

    def read(self, body):
        import json

        def no_constant(name):
            raise ValueError(name)  # NaN and the infinities are no JSON (serde_json's), though Python reads them

        try:
            document = json.loads(body.decode("utf-8"), parse_constant=no_constant)
        except (ValueError, RecursionError):
            return NOT_JSON, 0
        version = document.get("schema_version") if isinstance(document, dict) else None
        if type(version) is not int or version not in self.schemas:
            return OTHER_SCHEMA, 0
        wrong = refusals(document, self.schemas[version])
        if wrong:
            return REFUSED, len(wrong)
        if _at(document, "server", "model") != self.model:
            return OTHER_MODEL, 0
        if self.previous is not None and later(self.previous, document):
            return WENT_BACK, len(later(self.previous, document))
        form, words = served_read(document)
        if must_serve(form, self.kind) or speech_claim(form):
            return FORM, 0
        self.previous = document
        return None


# One read as EDK's poller makes it (poller.rs STATS_BYTES, READ_WITHIN): the whole read, connection to last byte, within the time and under
# the bytes, or the server is blind to it.
READ_CHUNK = 64 * 1024


def timed_read(open_url, url, timeout, bytes_most, seconds_most, monotonic=time.monotonic):
    """GET `url` through `open_url(url, timeout=...)` and read its body to the end, as the load balancer's poller does, timed whole. The read is
    given up at `seconds_most` as a whole (a reply that drips a byte at a time makes progress under every socket timeout and would hold
    the reader for as long as it pleased) and at more than `bytes_most` bytes. Returns (status or None, seconds, body, why): `why` is None
    for a body read to its end, else a sentence of this program's own: no answer, an HTTP error, too slow, too large, a reply that ended in
    the middle of its body. Whatever the server did, this returns; it never raises for the server's doing."""
    began = monotonic()
    status, parts, size, why = None, [], 0, None
    response = None
    try:
        response = open_url(url, timeout=timeout)
        status = response.status
        reader = getattr(response, "read1", None) or response.read
        while True:
            chunk = reader(min(READ_CHUNK, bytes_most + 1 - size))
            if not chunk:
                break
            parts.append(chunk)
            size += len(chunk)
            if size > bytes_most:
                why = "its document is over the bytes EDK takes"
                break
            if monotonic() - began > seconds_most:
                why = "its read was not over within the time EDK gives it"
                break
    except urllib.error.HTTPError as error:
        status, why = error.code if type(error.code) is int else None, "it answered an HTTP error"
        response = error  # an HTTP error is a response with a connection: it is closed with the others
    except OSError:
        why = "it did not answer, or its reply was cut"
    except Exception as error:  # http.client's IncompleteRead and its kin are no OSError: a reply that ended in the middle of its body
        why = f"its reply could not be read to its end ({type(error).__name__})"
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:  # a connection that cannot be closed is not a failure of the reading
                pass
    return status, monotonic() - began, b"".join(parts), why
