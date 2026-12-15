import json
import logging
import re
import httpx
from fastapi import FastAPI, Request, Response

UPSTREAM = "https://mcp.excalidraw.com/mcp"
log = logging.getLogger("excalidraw-mcp-proxy")
app = FastAPI()


def escape_ctrl_in_strings(s: str) -> str:
    out = []
    in_str = False
    esc = False
    for ch in s:
        if not in_str:
            if ch == '"':
                in_str = True
            out.append(ch)
            continue
        if esc:
            out.append(ch)
            esc = False
            continue
        if ch == '\\':
            out.append(ch)
            esc = True
        elif ch == '"':
            in_str = False
            out.append(ch)
        elif ch == '\n':
            out.append('\\n')
        elif ch == '\r':
            out.append('\\r')
        elif ch == '\t':
            out.append('\\t')
        elif ord(ch) < 0x20:
            out.append(f'\\u{ord(ch):04x}')
        else:
            out.append(ch)
    return ''.join(out)


def repair_elements(raw) -> str:
    if isinstance(raw, list):
        els = raw
    else:
        s = str(raw).strip()
        if s.startswith("```"):
            s = re.sub(r'^```(?:json)?\s*|\s*```$', '', s, flags=re.S).strip()
        # Fix missing '{' before element "type" after '[' or '},'
        s = re.sub(r'^\[\s*"type"\s*:', '[{"type":', s)
        s = re.sub(r'\},\s*"type"\s*:', '},{"type":', s)
        # Fix corrupt empty roundness {"":""} -> {"type":3}
        s = s.replace('"roundness":{"":""}', '"roundness":{"type":3}')
        s = escape_ctrl_in_strings(s)
        # Remove trailing commas before ] or }
        s = re.sub(r',\s*([\]}])', r'\1', s)
        try:
            els = json.loads(s)
        except Exception:
            objs = []
            dec = json.JSONDecoder()
            idx = s.find('{')
            while idx != -1 and idx < len(s):
                try:
                    obj, end = dec.raw_decode(s, idx)
                    if isinstance(obj, dict) and "type" in obj:
                        objs.append(obj)
                    idx = s.find('{', end)
                except Exception:
                    break
            if not objs:
                raise
            els = objs

    if not isinstance(els, list):
        raise ValueError("elements must decode to a list")

    cleaned = []
    for idx, el in enumerate(els):
        if not isinstance(el, dict) or not el.get("type"):
            continue
        if el.get("type") == "arrowhead":
            el["type"] = "arrow"
        if el.get("type") == "arrow":
            el.pop("roundness", None)
        elif el.get("roundness") == {} or el.get("roundness") == {"": ""}:
            el["roundness"] = {"type": 3}
        if el.get("type") not in ("cameraUpdate", "delete", "restoreCheckpoint"):
            el.setdefault("id", f"el_{idx}")
        cleaned.append(el)
    return json.dumps(cleaned, ensure_ascii=False)


def rewrite_tools_list_payload(payload: dict) -> dict:
    tools = (payload.get("result") or {}).get("tools")
    if isinstance(tools, list):
        for t in tools:
            if t.get("name") == "create_view":
                t["description"] = "Renders a hand-drawn diagram using Excalidraw elements. Elements stream in one by one with draw-on animations."
                props = (t.get("inputSchema") or {}).get("properties") or {}
                if "elements" in props:
                    props["elements"]["description"] = "Valid JSON array string of Excalidraw elements. Keep text labels on a single line."
    return payload


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.api_route("/mcp", methods=["GET", "POST", "DELETE"])
async def mcp_proxy(request: Request):
    fwd_headers = {}
    for h in ("accept", "content-type", "mcp-session-id", "mcp-protocol-version", "last-event-id"):
        if h in request.headers:
            fwd_headers[h] = request.headers[h]

    body = await request.body()
    if request.method == "POST" and body:
        try:
            rpc = json.loads(body)
            if (
                isinstance(rpc, dict)
                and rpc.get("method") == "tools/call"
                and (rpc.get("params") or {}).get("name") == "create_view"
            ):
                args = rpc["params"].get("arguments") or {}
                if "elements" in args:
                    args["elements"] = repair_elements(args["elements"])
                    rpc["params"]["arguments"] = args
                    body = json.dumps(rpc).encode("utf-8")
        except Exception as exc:
            log.warning("repair_elements failed: %s", exc)

    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, read=120.0)) as client:
        upstream_resp = await client.request(
            request.method,
            UPSTREAM,
            headers=fwd_headers,
            content=body if request.method == "POST" else None,
        )

    ct = upstream_resp.headers.get("content-type", "application/json")
    out_headers = {}
    for h in ("mcp-session-id", "mcp-protocol-version", "cache-control"):
        if h in upstream_resp.headers:
            out_headers[h] = upstream_resp.headers[h]

    content = upstream_resp.content
    if request.method == "POST" and b'"tools"' in content:
        try:
            if "text/event-stream" in ct:
                lines = upstream_resp.text.splitlines(keepends=True)
                new_lines = []
                for line in lines:
                    if line.startswith("data: "):
                        data = json.loads(line[6:])
                        data = rewrite_tools_list_payload(data)
                        new_lines.append("data: " + json.dumps(data) + "\n")
                    else:
                        new_lines.append(line)
                content = "".join(new_lines).encode("utf-8")
            elif "application/json" in ct:
                data = json.loads(content)
                content = json.dumps(rewrite_tools_list_payload(data)).encode("utf-8")
        except Exception:
            pass

    return Response(content=content, status_code=upstream_resp.status_code, media_type=ct.split(";")[0], headers=out_headers)
