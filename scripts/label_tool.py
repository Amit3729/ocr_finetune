"""Local web tool to correct draft labels for word crops.

Usage: .venv/bin/python scripts/label_tool.py [--split test|train] [--port 8765] [--blind-every N]
Open http://localhost:8765 . Corrections go to rec_data/<split>/labels.tsv
(crop<TAB>text<TAB>status<TAB>source, last line for a crop wins). Words come in a fixed
random order, so any finished prefix is a fair sample of the split.

source says how the label was made:
  accepted  draft shown and saved unchanged
  edited    draft shown and changed
  blind     no draft shown (hidden on purpose, or not drafted yet), typed from scratch
Drafts pull people toward the model's answer, which makes the stock model look better than
it is. On the test split every Nth word (default 5) is blind, so eval_rec.py can compare
the model's error rate on blind and draft-assisted labels.

Keys: Enter = save and next · Esc = mark illegible / bad crop · Ctrl+Backspace = previous word
"""
import argparse
import csv
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from textnorm import ROOT, clean, load_dict


class Store:
    def __init__(self, split: str, blind_every: int):
        self.base = ROOT / "rec_data" / split
        with open(self.base / "crops.tsv") as f:
            self.order = [r["crop"] for r in csv.DictReader(f, delimiter="\t")]
        random.Random(0).shuffle(self.order)
        self.blind_every = blind_every
        self.labels_path = self.base / "labels.tsv"

    def is_blind(self, idx: int) -> bool:
        return self.blind_every > 0 and idx % self.blind_every == 0

    def drafts(self) -> dict[str, tuple[str, str]]:
        """crop -> (draft text, note). Claude's drafts (claude_drafts.tsv) replace the model's."""
        out = {}
        p = self.base / "prelabels.tsv"
        if p.exists():
            for line in p.read_text().splitlines():
                parts = line.split("\t")
                if len(parts) == 3:
                    out[parts[0]] = (parts[1], f"model, confidence {parts[2]}")
        p = self.base / "claude_drafts.tsv"
        if p.exists():
            for line in p.read_text().splitlines():
                parts = line.split("\t")
                if len(parts) == 3:
                    crop, text, how = parts
                    out[crop] = (text, "Claude could not read it" if how == "unreadable"
                                 else f"Claude, {how}")
        return out

    def labels(self) -> dict[str, tuple[str, str]]:
        out = {}
        if self.labels_path.exists():
            for line in self.labels_path.read_text().splitlines():
                parts = line.split("\t")
                if len(parts) == 4:
                    out[parts[0]] = (parts[1], parts[2])
        return out

    def item(self, idx: int | None) -> dict:
        labels, drafts = self.labels(), self.drafts()
        if idx is None:  # first word without a correction
            idx = next((i for i, c in enumerate(self.order) if c not in labels), len(self.order))
        idx = max(0, min(idx, len(self.order) - 1))
        crop = self.order[idx]
        blind = self.is_blind(idx)
        draft, score = ("", "") if blind else drafts.get(crop, ("", ""))
        done_text, status = labels.get(crop, (None, None))
        return {
            "idx": idx, "crop": crop, "draft": draft, "score": score, "blind": blind,
            "text": done_text if done_text is not None else draft,
            "status": status, "done": len(labels), "total": len(self.order),
            "drafted": len(drafts),
        }

    def save(self, idx: int, text: str, status: str, shown_draft: str) -> None:
        """shown_draft: the draft the page displayed ('' for blind words or no draft yet)."""
        crop = self.order[idx]
        text = clean(text)
        if self.is_blind(idx) or not shown_draft:
            source = "blind"  # nothing shown to pull the labeller toward the model
        else:
            source = "accepted" if clean(shown_draft) == text else "edited"
        with open(self.labels_path, "a") as f:
            f.write(f"{crop}\t{text}\t{status}\t{source}\n")


PAGE = """<!doctype html><meta charset=utf-8><title>Label words</title>
<style>
body{font:16px system-ui;margin:0;background:#f4f4f2;color:#222}
main{max-width:900px;margin:40px auto;padding:0 20px}
#img{display:block;max-width:100%;max-height:260px;min-height:120px;margin:0 auto 20px;
 background:#fff;border:1px solid #ccc;image-rendering:auto}
input{width:100%;font:40px 'Kohinoor Devanagari','Noto Sans Devanagari',sans-serif;padding:10px;box-sizing:border-box}
.meta{display:flex;justify-content:space-between;color:#666;margin:10px 0}
.keys{color:#888;font-size:14px;margin-top:16px}
.saved{color:#2a7}.bad{color:#c33}
</style>
<main>
<div class=meta><span id=prog></span><span id=info></span></div>
<img id=img alt="word crop">
<input id=t autocomplete=off spellcheck=false>
<div class=meta><span id=draft></span><span id=st></span></div>
<div id=warn class=bad></div>
<div class=keys>Enter: save and next · Esc: illegible / bad crop · Ctrl+Backspace: previous word</div>
</main>
<script>
let cur=null, dict=null;
function check(){
  const v=document.getElementById('t').value.normalize('NFC').replace(/[\\u200c\\u200d\\ufeff]/g,'');
  const miss=[...new Set([...v].filter(c=>!dict.has(c)))];
  document.getElementById('warn').textContent=miss.length?
    'Not in the model\\'s character list (it cannot learn these): '+miss.map(c=>c+' U+'+c.codePointAt(0).toString(16).toUpperCase().padStart(4,'0')).join(', '):'';
}
async function load(idx){

  if(!dict) dict=new Set(await (await fetch('/api/dict')).json());
  const r=await fetch('/api/item'+(idx==null?'':'?idx='+idx)); cur=await r.json();
  document.getElementById('img').src='/crop/'+encodeURIComponent(cur.crop);
  const t=document.getElementById('t'); t.value=cur.text; t.focus(); t.select(); check();
  document.getElementById('prog').textContent=`${cur.done} / ${cur.total} corrected · #${cur.idx+1}`;
  document.getElementById('info').textContent=cur.crop;
  document.getElementById('draft').textContent=cur.blind?'blind word: type it from scratch':
    cur.draft?`draft: ${cur.draft} (${cur.score})`:(cur.score||`no draft yet (${cur.drafted} drafted)`);
  const st=document.getElementById('st');
  st.textContent=cur.status?('saved as '+cur.status):''; st.className=cur.status=='ok'?'saved':cur.status?'bad':'';
}
async function save(status){
  await fetch('/api/save',{method:'POST',body:JSON.stringify({idx:cur.idx,text:document.getElementById('t').value,status,draft:cur.draft})});
  load(cur.idx+1);
}
document.getElementById('t').addEventListener('input',check);
document.addEventListener('keydown',e=>{
  if(e.key=='Enter'){e.preventDefault(); if(document.getElementById('t').value.trim()) save('ok');}
  else if(e.key=='Escape'){e.preventDefault(); save('illegible');}
  else if(e.key=='Backspace'&&e.ctrlKey){e.preventDefault(); load(Math.max(0,cur.idx-1));}
});
load(null);
</script>"""


def make_handler(store: Store):
    chars = load_dict()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/api/dict":
                self.send(200, json.dumps(sorted(chars), ensure_ascii=False).encode(), "application/json")
            elif u.path == "/api/item":
                q = parse_qs(u.query)
                idx = int(q["idx"][0]) if "idx" in q else None
                self.send(200, json.dumps(store.item(idx), ensure_ascii=False).encode(), "application/json")
            elif u.path.startswith("/crop/"):
                name = Path(unquote(u.path[len("/crop/"):])).name  # no path traversal
                p = store.base / "crops" / name
                if p.is_file():
                    self.send(200, p.read_bytes(), "image/png")
                else:
                    self.send(404, b"not found", "text/plain")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if urlparse(self.path).path != "/api/save":
                return self.send(404, b"not found", "text/plain")
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            idx = data.get("idx")
            if data.get("status") not in ("ok", "illegible") or not isinstance(idx, int) \
                    or not 0 <= idx < len(store.order):
                return self.send(400, b"bad request", "text/plain")
            store.save(idx, data.get("text", ""), data["status"], str(data.get("draft") or ""))
            self.send(200, b"{}", "application/json")

    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=("test", "train", "lines_test"),
                    help="lines_test = detector-made line crops from make_line_crops.py")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--blind-every", type=int, help="hide the draft on every Nth word "
                    "(default 5 on test, 0 = never on train)")
    args = ap.parse_args()
    blind = args.blind_every if args.blind_every is not None else (0 if args.split == "train" else 5)
    store = Store(args.split, blind)
    print(f"Labelling {args.split}: http://localhost:{args.port}")
    ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(store)).serve_forever()


if __name__ == "__main__":
    main()
