import json, os, random, re
from datasets import load_dataset
from transformers import AutoTokenizer

HF_TOKEN = os.environ.get('HF_TOKEN')
tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-4B', token=HF_TOKEN)

EXCALIDRAW_TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'read_me',
            'description': 'Returns the Excalidraw element format reference. Call before create_view if unsure.',
            'parameters': {'type': 'object', 'properties': {}}
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'create_view',
            'description': 'Renders a hand-drawn diagram using Excalidraw elements.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'elements': {'type': 'string', 'description': 'Compact JSON array string of Excalidraw elements.'}
                },
                'required': ['elements']
            }
        }
    }
]

STIRLING_TOOLS = [
    {'type': 'function', 'function': {'name': 'extract_pdf_text', 'description': 'Extract text page-by-page from an attached PDF.', 'parameters': {'type': 'object', 'properties': {'file_id': {'type': 'string'}}}}},
    {'type': 'function', 'function': {'name': 'html_to_pdf', 'description': 'Render styled HTML/CSS document into a downloadable PDF.', 'parameters': {'type': 'object', 'properties': {'html_content': {'type': 'string'}, 'output_filename': {'type': 'string'}}, 'required': ['html_content']}}},
    {'type': 'function', 'function': {'name': 'add_pdf_watermark', 'description': 'Add a text watermark across pages of an attached PDF.', 'parameters': {'type': 'object', 'properties': {'watermark_text': {'type': 'string'}, 'opacity': {'type': 'number'}}, 'required': ['watermark_text']}}},
    {'type': 'function', 'function': {'name': 'redact_pdf_text', 'description': 'Redact specified words or regex patterns in an attached PDF.', 'parameters': {'type': 'object', 'properties': {'text_to_redact': {'type': 'string'}, 'use_regex': {'type': 'boolean'}}, 'required': ['text_to_redact']}}},
    {'type': 'function', 'function': {'name': 'compress_pdf', 'description': 'Compress an attached PDF file.', 'parameters': {'type': 'object', 'properties': {'optimize_level': {'type': 'integer'}, 'grayscale': {'type': 'boolean'}}}}},
    {'type': 'function', 'function': {'name': 'merge_attached_pdfs', 'description': 'Merge attached PDF files in order.', 'parameters': {'type': 'object', 'properties': {}}}},
    {'type': 'function', 'function': {'name': 'add_pdf_password', 'description': 'Encrypt an attached PDF with AES-256 password.', 'parameters': {'type': 'object', 'properties': {'password': {'type': 'string'}}, 'required': ['password']}}},
]

PALETTE = ['#a5d8ff', '#b2f2bb', '#ffd8a8', '#d0bfff', '#ffc9c9', '#fff3bf', '#eebefa']

def make_pipeline_elements(nodes, edge_labels=None, vertical=False):
    els = []
    w, h, gap = (210, 74, 80) if vertical else (180, 76, 90)
    for i, (nid, label, shape) in enumerate(nodes):
        x = 120 if vertical else 60 + i * (w + gap)
        y = 60 + i * (h + gap) if vertical else 140
        el = {
            'type': shape,
            'id': nid,
            'x': x,
            'y': y,
            'width': w,
            'height': h,
            'backgroundColor': PALETTE[i % len(PALETTE)],
            'fillStyle': 'solid',
            'label': {'text': label, 'fontSize': 18}
        }
        if shape == 'rectangle':
            el['roundness'] = {'type': 3}
        els.append(el)
        if i > 0:
            prev_id = nodes[i - 1][0]
            if vertical:
                ax, ay = x + w // 2, y - gap
                pts = [[0, 0], [0, gap]]
                aw, ah = 0, gap
                sb, eb = [0.5, 1], [0.5, 0]
            else:
                ax, ay = x - gap, y + h // 2
                pts = [[0, 0], [gap, 0]]
                aw, ah = gap, 0
                sb, eb = [1, 0.5], [0, 0.5]
            arr = {
                'type': 'arrow',
                'id': f'arr_{i}',
                'x': ax,
                'y': ay,
                'width': aw,
                'height': ah,
                'points': pts,
                'endArrowhead': 'arrow',
                'startBinding': {'elementId': prev_id, 'fixedPoint': sb},
                'endBinding': {'elementId': nid, 'fixedPoint': eb}
            }
            if edge_labels and i - 1 < len(edge_labels) and edge_labels[i - 1]:
                arr['label'] = {'text': edge_labels[i - 1]}
            els.append(arr)
    return els

def make_hub_elements(center_label, spokes):
    els = [{
        'type': 'ellipse', 'id': 'hub', 'x': 300, 'y': 220, 'width': 180, 'height': 90,
        'backgroundColor': '#d0bfff', 'fillStyle': 'solid', 'label': {'text': center_label, 'fontSize': 18}
    }]
    positions = [(40, 40), (540, 40), (40, 400), (540, 400), (300, 40), (300, 410)]
    for i, slabel in enumerate(spokes[:len(positions)]):
        sx, sy = positions[i]
        sid = f'sp_{i}'
        els.append({
            'type': 'rectangle', 'id': sid, 'x': sx, 'y': sy, 'width': 180, 'height': 72,
            'backgroundColor': PALETTE[i % len(PALETTE)], 'fillStyle': 'solid',
            'roundness': {'type': 3}, 'label': {'text': slabel, 'fontSize': 16}
        })
        dx = (sx + 90) - 390
        dy = (sy + 36) - 265
        els.append({
            'type': 'arrow', 'id': f'ha_{i}', 'x': 390, 'y': 265,
            'width': abs(dx), 'height': abs(dy), 'points': [[0, 0], [dx, dy]],
            'endArrowhead': 'arrow',
            'startBinding': {'elementId': 'hub', 'fixedPoint': [0.5, 0.5]},
            'endBinding': {'elementId': sid, 'fixedPoint': [0.5, 0.5]}
        })
    return els

def validate_excalidraw(els):
    ids = set()
    for e in els:
        assert 'fill' not in e
        for req in ('type', 'id', 'x', 'y', 'width', 'height'):
            assert req in e, f'missing {req}'
        assert e['id'] not in ids
        ids.add(e['id'])
    return json.dumps(els, separators=(',', ':'))

SCENARIOS = [
    ('Draw a Kubernetes request flow: User -> Cloudflare Tunnel -> Open WebUI -> HAProxy -> vLLM/llama.cpp GPUs',
     [('u','User','ellipse'),('cf','Cloudflare Tunnel','rectangle'),('ow','Open WebUI','rectangle'),('lb','HAProxy LB','rectangle'),('gpu','GPU Pool','rectangle')], ['HTTPS','ClusterIP','leastconn','CUDA'], False),
    ('Create an Excalidraw diagram for user authentication: Client -> API Gateway -> Redis Session -> Postgres DB',
     [('c','Client','ellipse'),('gw','API Gateway','rectangle'),('r','Redis Cache','rectangle'),('db','PostgreSQL','rectangle')], ['POST /login','check token','query user'], False),
    ('Sketch a RAG pipeline diagram: PDF Upload -> Text Chunker -> Embedding Model -> pgvector -> LLM Answer',
     [('p','PDF Upload','rectangle'),('ch','Chunker','rectangle'),('emb','MiniLM Embed','rectangle'),('vec','pgvector DB','rectangle'),('llm','Qwen3 14B','ellipse')], ['extract','vectors','top-k','prompt'], False),
    ('Draw a CI/CD pipeline: Git Push -> Build & Test -> Container Build -> Push Registry -> K8s Rollout',
     [('g','Git Push','ellipse'),('bt','Unit Tests','rectangle'),('dk','Docker Build','rectangle'),('reg','Registry','rectangle'),('k8s','K8s Deploy','rectangle')], ['trigger','pass','image','kubectl'], True),
    ('Illustrate a TLS handshake flow: Browser -> DNS Lookup -> TCP SYN/ACK -> TLS ClientHello -> Encrypted HTTP',
     [('b','Browser','ellipse'),('dns','CoreDNS','rectangle'),('tcp','TCP Handshake','rectangle'),('tls','TLS 1.3','diamond'),('http','HTTPS Ready','rectangle')], ['resolve','SYN/ACK','cert','session key'], False),
    ('Draw a Zero-Trust SOC pipeline: Endpoint Logs -> SIEM Collector -> CyberSec-3B Triage -> Alert Analyst',
     [('ep','Endpoints','rectangle'),('siem','SIEM','rectangle'),('ai','CyberSec-3B','rectangle'),('soc','SOC Analyst','ellipse')], ['syslog','analyze','severity'], False),
    ('Diagram a load-balanced inference pool: Open WebUI -> LiteLLM Proxy -> HAProxy -> GTX 1080 + RTX 5000 + K40c',
     [('ow','Open WebUI','rectangle'),('lt','LiteLLM Proxy','rectangle'),('hp','HAProxy LB','diamond'),('g','6-GPU Pool','rectangle')], ['Bearer key','leastconn','infer'], False),
    ('Show an e-commerce checkout flow: Cart -> Payment Check -> Order DB -> Notification Queue',
     [('cart','Cart','rectangle'),('pay','Payment Gate','diamond'),('ord','Orders DB','rectangle'),('nq','Email Queue','rectangle')], ['charge','valid','emit'], False),
    ('Create a vertical architecture diagram: Browser -> Ingress -> FastAPI -> Redis + Postgres',
     [('br','Browser','ellipse'),('ing','Ingress','rectangle'),('api','FastAPI','rectangle'),('st','Postgres + Redis','rectangle')], ['TLS','proxy','read/write'], True),
    ('Draw a multi-stage Dockerfile build flow: Base Devel -> Compile CUDA -> Copy Binaries -> Slim Runtime',
     [('d','CUDA Devel','rectangle'),('cmp','CMake Build','rectangle'),('cp','Copy Binary','rectangle'),('rt','Slim Runtime','rectangle')], ['nvcc','artifacts','image'], False),
    ('Visualize an incident response workflow: Detect Alert -> Contain Host -> Eradicate Malware -> Recover -> Lessons Learned',
     [('det','Detect','diamond'),('con','Contain','rectangle'),('era','Eradicate','rectangle'),('rec','Recover','rectangle'),('ll','Postmortem','ellipse')], ['triage','isolate','clean','verify'], False),
    ('Diagram a PDF processing flow with Stirling: Chat PDF -> extract_pdf_text -> Qwen3 Rewrite -> html_to_pdf -> Download Link',
     [('in','Uploaded PDF','rectangle'),('ext','extract_pdf_text','rectangle'),('llm','Qwen3 Rewrite','rectangle'),('st','html_to_pdf','rectangle'),('out','Download Link','ellipse')], ['raw text','HTML+CSS','PDF bytes','URI'], False),
]

HUB_SCENARIOS = [
    ('Draw a hub diagram with LiteLLM Proxy in the center connected to OpenCode, Open WebUI, CyberSec-3B, Qwen3-4B, and Qwen3-14B',
     'LiteLLM Proxy', ['OpenCode CLI', 'Open WebUI', 'CyberSec-3B', 'Qwen3-4B', 'Qwen3-14B']),
    ('Create a diagram showing Kubernetes Control Plane connected to Worker GPU-2, Worker3, NFS NAS, and CoreDNS',
     'K8s Control Plane', ['gpu-2 (RTX 5000)', 'worker3 (4x1080)', 'NFS NAS (1.8T)', 'CoreDNS']),
    ('Draw a microservices hub: API Gateway connected to Auth Service, Billing Service, Search Service, and Analytics',
     'API Gateway', ['Auth Service', 'Billing', 'Search', 'Analytics']),
    ('Visualize CyberSec defense tools around SOC Hub: Nmap Scanner, SIEM, Vulnerability DB, Firewall Rules',
     'SOC Hub', ['Scanner', 'SIEM', 'CVE Database', 'Firewall']),
]

examples = []

# Generate ~120 validated Excalidraw examples (varying prompts and layouts)
prefixes = ['', 'Please ', 'Can you ', 'Use Excalidraw to ', 'Render an architecture diagram: ']
for rep in range(8):
    for p, nodes, edges, vert in SCENARIOS:
        prompt = prefixes[(rep + len(p)) % len(prefixes)] + p[0].lower() + p[1:] if prefixes[(rep + len(p)) % len(prefixes)] else p
        els_json = validate_excalidraw(make_pipeline_elements(nodes, edges, vertical=(vert if rep % 2 == 0 else not vert)))
        examples.append(tok.apply_chat_template([
            {'role': 'user', 'content': prompt},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': 'create_view', 'arguments': json.dumps({'elements': els_json})}}]}
        ], tools=EXCALIDRAW_TOOLS, tokenize=False))
    for p, center, spokes in HUB_SCENARIOS:
        els_json = validate_excalidraw(make_hub_elements(center, spokes))
        examples.append(tok.apply_chat_template([
            {'role': 'user', 'content': f'{p}'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': 'create_view', 'arguments': json.dumps({'elements': els_json})}}]}
        ], tools=EXCALIDRAW_TOOLS, tokenize=False))

# Generate ~40 Stirling PDF tool-calling examples
pdf_prompts = [
    ('Change the font of this cover letter PDF to Helvetica.', 'extract_pdf_text', {'file_id': ''}),
    ('Compress this uploaded PDF at maximum compression.', 'compress_pdf', {'optimize_level': 9, 'grayscale': False}),
    ('Watermark this PDF with DRAFT in diagonal gray text.', 'add_pdf_watermark', {'watermark_text': 'DRAFT', 'opacity': 0.4}),
    ('Watermark the attached report as CONFIDENTIAL.', 'add_pdf_watermark', {'watermark_text': 'CONFIDENTIAL', 'opacity': 0.4}),
    ('Redact the strings SSN and 123-45-6789 from my PDF.', 'redact_pdf_text', {'text_to_redact': 'SSN\n123-45-6789', 'use_regex': False}),
    ('Password protect this PDF with SecretPass2026.', 'add_pdf_password', {'password': 'SecretPass2026'}),
    ('Merge all PDFs I attached in this chat.', 'merge_attached_pdfs', {}),
    ('Extract the raw text from this PDF first.', 'extract_pdf_text', {'file_id': ''}),
    ('Create a clean Helvetica PDF invoice titled Invoice #104.', 'html_to_pdf', {'html_content': '<!DOCTYPE html><html><head><style>body{font-family:Helvetica,Arial,sans-serif;margin:40px;}</style></head><body><h1>Invoice #104</h1><p>Total: 50.00</p></body></html>', 'output_filename': 'invoice_104.pdf'}),
    ('Generate a styled Helvetica cover letter PDF for Akash applying as Platform Engineer.', 'html_to_pdf', {'html_content': '<!DOCTYPE html><html><head><style>body{font-family:Helvetica,Arial,sans-serif;margin:48px;line-height:1.5;}</style></head><body><h1>Cover Letter</h1><p>Dear Hiring Manager,</p><p>I am applying for the Platform Engineer role.</p><p>Sincerely,<br>Akash</p></body></html>', 'output_filename': 'cover_letter.pdf'}),
]
for _ in range(4):
    for up, fn, args in pdf_prompts:
        examples.append(tok.apply_chat_template([
            {'role': 'user', 'content': up},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'type': 'function', 'function': {'name': fn, 'arguments': json.dumps(args)}}]}
        ], tools=STIRLING_TOOLS, tokenize=False))

# Add 180 examples from NousResearch/hermes-function-calling-v1
hermes = load_dataset('NousResearch/hermes-function-calling-v1', 'func_calling_singleturn', split='train[:300]', token=HF_TOKEN)
hermes_added = 0
for row in hermes:
    if hermes_added >= 180:
        break
    try:
        tools = json.loads(row['tools']) if isinstance(row['tools'], str) else row['tools']
        msgs = []
        for turn in row['conversations']:
            role = turn['from']
            val = turn['value']
            if role == 'system':
                continue
            elif role == 'human':
                msgs.append({'role': 'user', 'content': val})
            elif role == 'gpt':
                tcs = re.findall(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', val, flags=re.S)
                if tcs:
                    calls = []
                    for tc_raw in tcs:
                        tc = json.loads(tc_raw)
                        calls.append({'type': 'function', 'function': {'name': tc['name'], 'arguments': json.dumps(tc.get('arguments', {}))}})
                    msgs.append({'role': 'assistant', 'content': '', 'tool_calls': calls})
                else:
                    msgs.append({'role': 'assistant', 'content': val})
            elif role == 'tool':
                m = re.search(r'<tool_response>\s*(.*?)\s*</tool_response>', val, flags=re.S)
                msgs.append({'role': 'tool', 'content': m.group(1) if m else val})
        if any(m['role'] == 'user' for m in msgs) and any(m['role'] == 'assistant' for m in msgs):
            rendered = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
            if len(tok.encode(rendered)) <= 1536:
                examples.append(rendered)
                hermes_added += 1
    except Exception:
        continue

# Add 120 general instruction examples from HuggingFaceH4/no_robots
norobots = load_dataset('HuggingFaceH4/no_robots', split='train[:250]', token=HF_TOKEN)
nr_added = 0
for row in norobots:
    if nr_added >= 120:
        break
    try:
        rendered = tok.apply_chat_template(row['messages'], tokenize=False)
        if len(tok.encode(rendered)) <= 1536:
            examples.append(rendered)
            nr_added += 1
    except Exception:
        continue

random.seed(42)
random.shuffle(examples)
eval_n = 36
train_data = examples[eval_n:]
eval_data = examples[:eval_n]

with open('/home/ccbd/finetune_qwen3_4b/train.jsonl', 'w') as f:
    for t in train_data:
        f.write(json.dumps({'text': t}) + '\n')
with open('/home/ccbd/finetune_qwen3_4b/eval.jsonl', 'w') as f:
    for t in eval_data:
        f.write(json.dumps({'text': t}) + '\n')

print(f'Dataset built! excalidraw={len(SCENARIOS)*8 + len(HUB_SCENARIOS)*8}, stirling={len(pdf_prompts)*4}, hermes={hermes_added}, norobots={nr_added} -> train={len(train_data)}, eval={len(eval_data)}')
