"""Comprehension-gap annotation tool.

Team members open the app, enter their name, step through the threads of an
input JSONL file and record for each one:
  1. whether a comprehension gap exists (True / False)
  2. the gap category, picked from a shared hierarchical taxonomy
     (main category > sub-category > ...); anyone can add new nodes
  3. optional notes

Every saved review is written to OUTPUT_PATH (JSONL): one line per
(thread_id, annotator), holding the original record plus a `human_review` block.
Saving the same thread again overwrites that annotator's earlier line.
"""

import csv
import hashlib
import html
import io
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from filelock import FileLock

DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
INPUT_PATH = Path(os.environ.get("INPUT_PATH", DATA_DIR / "input.jsonl"))
OUTPUT_PATH = Path(os.environ.get("OUTPUT_PATH", DATA_DIR / "annotations.jsonl"))
TAXONOMY_PATH = Path(os.environ.get("TAXONOMY_PATH", DATA_DIR / "taxonomy.json"))
STARS_PATH = Path(os.environ.get("STARS_PATH", DATA_DIR / "stars.json"))
FILTERS_PATH = Path(os.environ.get("FILTERS_PATH", DATA_DIR / "filters.json"))
FLOWS_PATH = Path(os.environ.get("FLOWS_PATH", DATA_DIR / "flows.json"))
ACTIONS_PATH = Path(os.environ.get("ACTIONS_PATH", DATA_DIR / "actions.json"))  # team-added action codes
FLOWS_HISTORY_PATH = Path(os.environ.get("FLOWS_HISTORY_PATH", DATA_DIR / "flows_history.jsonl"))
# New flow-annotation input (one JSON line per thread) and the per-annotator reviews of it.
FLOW_INPUT_PATH = Path(os.environ.get("FLOW_INPUT_PATH", DATA_DIR / "annotations_v2.jsonl"))
FLOW_REVIEWS_PATH = Path(os.environ.get("FLOW_REVIEWS_PATH", DATA_DIR / "flow_reviews.jsonl"))
# Whose reviews every other annotator sees under "Your review" (matched ignoring case).
LEAD_ANNOTATOR = os.environ.get("LEAD_ANNOTATOR", "lara")

# Base main categories. The team can add sub-categories (any depth) and new
# main categories from the app; those are stored in TAXONOMY_PATH.
BASE_CATEGORIES = [
    ("CODE_BEHAVIOR",
     "What did the contributor misunderstand about how the submitted code executes "
     "or what result it produces?",
     "I thought it was doing this, but I was wrong. Misunderstandings about edge cases."),
    ("SCOPE_AND_CONTEXT",
     "What did the contributor misunderstand about what was in the patch, what was already "
     "in the system, or which parts of the system the patch affected?",
     "Didn't realize ripple effects in the system; unaware of an existing feature; "
     "unaware of a change introduced by the patch."),
    ("INTENT_AND_RATIONALE",
     "What did the contributor misunderstand about the goal of the change or why the "
     "implementation was chosen?",
     "I had to add this statement to make the test pass, but don't know why. "
     "Everything related to requirements."),
    ("VALIDATION",
     "What did the contributor misunderstand about what a test or check establishes?",
     "I thought the test checked this, indicated that, etc."),
]
SEP = "/"  # category ids are paths: "VALIDATION/test_scope_misread"

st.set_page_config(page_title="Gap Annotator", page_icon="🔎", layout="wide")


# ---------------------------------------------------------------- file helpers

def _lock(path: Path) -> FileLock:
    return FileLock(str(path) + ".lock", timeout=10)


def read_jsonl(path_or_bytes) -> list:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        lines = path_or_bytes.decode("utf-8").splitlines()
    else:
        if not Path(path_or_bytes).exists():
            return []
        lines = Path(path_or_bytes).read_text(encoding="utf-8").splitlines()
    records, bad = [], 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    if bad:
        st.warning(f"Skipped {bad} malformed line(s).")
    return records


def write_jsonl_atomic(path: Path, records: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".jsonl")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# ------------------------------------------------------------ lazy input index
# The input file can be huge (GBs), so it is never loaded into memory. We scan it
# once and keep, per line, its byte offset plus the few fields needed for
# filtering / navigation / the timeline. A full record is read from disk only
# when it is displayed. The index is cached in memory (shared by all sessions)
# and persisted next to the input file, so restarts don't rescan.

INDEX_VERSION = 6
INDEX_FIELDS = ("offset", "thread_id", "repo", "pr_number", "positive", "date", "ai_prov", "has_qa",
                "n_mis", "ai_behalf", "ai_only", "has_mis", "thread_cat", "aob_gap_missing")


def _index_meta(rec: dict) -> tuple:
    d = thread_date(rec)
    ann = norm_annotation(rec)
    return (str(rec.get("thread_id")), rec.get("repo", "?"), rec.get("pr_number", "?"),
            model_positive(rec), d.isoformat() if d else None, ai_provenance_status(rec),
            ann["has_qa"], len(ann["misunderstandings"]), ai_on_behalf_status(ann),
            ai_only_answers(ann), ann["has_misunderstanding"], ann["thread_category"],
            ann["aob_gap_missing"])


def _sidecar(path: Path) -> Path:
    return path.with_name(path.name + ".idx.json")


@st.cache_resource(show_spinner=False, max_entries=4)
def build_index(path_str: str, size: int, mtime: float) -> dict:
    """Column-oriented index of the JSONL file at `path_str` (size/mtime bust the cache)."""
    path = Path(path_str)
    side = _sidecar(path)
    try:
        cached = json.loads(side.read_text(encoding="utf-8"))
        if (cached.get("version"), cached.get("size"), cached.get("mtime")) == (INDEX_VERSION, size, mtime):
            return cached
    except (OSError, ValueError):
        pass

    cols = {f: [] for f in INDEX_FIELDS}
    bad, offset = 0, 0
    bar = st.progress(0.0, text=f"Indexing {path.name} (one-time)…")
    step = max(size // 100, 1)
    next_tick = step
    with open(path, "rb") as f:
        for line in f:
            start, offset = offset, offset + len(line)
            if line.strip():
                try:
                    meta = (start,) + _index_meta(json.loads(line))
                except (ValueError, AttributeError):
                    bad += 1
                else:
                    for k, v in zip(INDEX_FIELDS, meta):
                        cols[k].append(v)
            if offset >= next_tick:
                bar.progress(min(offset / size, 1.0), text=f"Indexing {path.name} (one-time)… "
                             f"{len(cols['offset']):,} threads")
                next_tick += step
    bar.empty()

    index = {"version": INDEX_VERSION, "size": size, "mtime": mtime, "bad": bad, **cols}
    try:
        fd, tmp = tempfile.mkstemp(dir=side.parent, prefix=".tmp_idx_")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(index, fh)
        os.replace(tmp, side)
    except OSError:
        pass  # read-only dir: keep the in-memory index only
    return index


class LazyRecords:
    """List-like view over a JSONL file: len(), meta lookups, and on-demand records."""

    def __init__(self, path: Path):
        st_ = path.stat()
        self.path = path
        self.idx = build_index(str(path), st_.st_size, st_.st_mtime)
        if self.idx.get("bad"):
            st.sidebar.warning(f"Skipped {self.idx['bad']} malformed line(s) in {path.name}.")

    def __len__(self) -> int:
        return len(self.idx["offset"])

    def meta(self, field: str, i: int):
        return self.idx[field][i]

    def __getitem__(self, i: int) -> dict:
        return _read_record(str(self.path), self.idx["offset"][i], self.idx["size"])


@st.cache_resource(show_spinner=False, max_entries=4)
def _row_lookup(path_str: str, size: int, mtime: float) -> dict:
    idx = build_index(path_str, size, mtime)
    return {tid: i for i, tid in enumerate(idx["thread_id"])}


def thread_row_lookup(records: "LazyRecords") -> dict:
    """thread_id -> row index (built once per input file, shared by all sessions)."""
    return _row_lookup(str(records.path), records.idx["size"], records.idx["mtime"])


@st.cache_data(show_spinner=False, max_entries=256)
def _read_record(path_str: str, offset: int, _size: int) -> dict:
    with open(path_str, "rb") as f:
        f.seek(offset)
        return json.loads(f.readline())


def upload_to_file(data: bytes) -> Path:
    """Store an uploaded JSONL under a content-hash name so it can be indexed like a server file."""
    d = Path(tempfile.gettempdir()) / "gapannotator_uploads"
    d.mkdir(exist_ok=True)
    p = d / f"{hashlib.sha1(data).hexdigest()}.jsonl"
    if not p.exists():
        p.write_bytes(data)
    return p


def load_annotations() -> list:
    with _lock(OUTPUT_PATH):
        return read_jsonl(OUTPUT_PATH)


def upsert_annotation(record: dict) -> None:
    """Replace this annotator's line for this thread, or append a new one."""
    key = (str(record["thread_id"]), record["human_review"]["annotator"])
    with _lock(OUTPUT_PATH):
        rows = read_jsonl(OUTPUT_PATH)
        rows = [
            r for r in rows
            if (str(r.get("thread_id")), r.get("human_review", {}).get("annotator")) != key
        ]
        rows.append(record)
        write_jsonl_atomic(OUTPUT_PATH, rows)


# ---------------------------------------------------------------- starred threads
# Stored as {annotator: [thread_id, ...]} so each person keeps their own list.

def load_stars() -> dict:
    with _lock(STARS_PATH):
        if not STARS_PATH.exists():
            return {}
        try:
            return json.loads(STARS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}


def toggle_star(annotator: str, thread_id: str) -> None:
    with _lock(STARS_PATH):
        data = json.loads(STARS_PATH.read_text(encoding="utf-8")) if STARS_PATH.exists() else {}
        ids = data.setdefault(annotator, [])
        if thread_id in ids:
            ids.remove(thread_id)
        else:
            ids.append(thread_id)
        STARS_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=STARS_PATH.parent, prefix=".tmp_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, STARS_PATH)


# ---------------------------------------------------------------- saved filters
# Stored as {annotator: {filter name: {"match": "all" | "any", "rules": [...]}}}.
# Everyone sees everyone's filters; only the author can overwrite or delete one.

def _read_filters_file() -> dict:
    if not FILTERS_PATH.exists():
        return {}
    try:
        return json.loads(FILTERS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def load_all_saved_filters() -> dict:
    """{(author, filter name): filter} for every annotator."""
    with _lock(FILTERS_PATH):
        data = _read_filters_file()
    return {(who, name): flt for who, flts in data.items() for name, flt in flts.items()}


def store_saved_filter(annotator: str, name: str, flt) -> None:
    """Save `flt` under `name` for this annotator; flt=None deletes it."""
    with _lock(FILTERS_PATH):
        data = _read_filters_file()
        mine_ = data.setdefault(annotator, {})
        if flt is None:
            mine_.pop(name, None)
        else:
            mine_[name] = flt
        FILTERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=FILTERS_PATH.parent, prefix=".tmp_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, FILTERS_PATH)


# ------------------------------------------------------------ category taxonomy
# Stored as a flat list of nodes; each node's id is its full path, so the
# parent is everything before the last SEP.

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_taxonomy(nodes: list) -> None:
    TAXONOMY_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=TAXONOMY_PATH.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"nodes": nodes}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, TAXONOMY_PATH)


def load_taxonomy() -> list:
    with _lock(TAXONOMY_PATH):
        if TAXONOMY_PATH.exists():
            return json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))["nodes"]
        nodes = [{"id": cid, "description": d, "examples": ex, "created_by": "base",
                  "created_at": _now()} for cid, d, ex in BASE_CATEGORIES]
        _write_taxonomy(nodes)
        return nodes


def normalize_name(name: str, top_level: bool) -> str:
    s = "_".join(name.replace(SEP, " ").strip().split())
    return s.upper() if top_level else s.lower()


# ----------------------------------------------------------- thread rendering

ROLE_LABELS = {"pr_author": "Author", "reviewer": "Reviewer"}

_DIFF_STYLES = {  # line kind -> (row background, gutter background)
    "+": ("rgba(46,160,67,0.15)", "rgba(46,160,67,0.30)"),
    "-": ("rgba(248,81,73,0.15)", "rgba(248,81,73,0.30)"),
    " ": ("transparent", "transparent"),
    "@": ("rgba(56,139,253,0.10)", "rgba(56,139,253,0.18)"),
}


def render_diff_hunk(hunk: str) -> str:
    """Render a unified-diff hunk as a GitHub-like table with old/new line numbers."""
    m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", hunk)
    old_no, new_no = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    rows = []
    for line in hunk.splitlines():
        kind = line[:1] if line[:1] in "+- @" else " "
        text = line if kind == "@" else line[1:]
        if kind == "@":
            old_txt = new_txt = "…"
        elif kind == "-":
            old_txt, new_txt = old_no, ""
            old_no = old_no + 1 if old_no is not None else None
        elif kind == "+":
            old_txt, new_txt = "", new_no
            new_no = new_no + 1 if new_no is not None else None
        else:
            old_txt, new_txt = old_no, new_no
            old_no = old_no + 1 if old_no is not None else None
            new_no = new_no + 1 if new_no is not None else None
        bg, gutter = _DIFF_STYLES[kind]
        num = ("padding:0 8px;text-align:right;color:#888;user-select:none;"
               f"background:{gutter};min-width:3em")
        sign = "" if kind == "@" else kind
        color = "color:#4c8bf5;" if kind == "@" else ""
        rows.append(
            f'<tr style="background:{bg}">'
            f'<td style="{num}">{"" if old_txt is None else old_txt}</td>'
            f'<td style="{num}">{"" if new_txt is None else new_txt}</td>'
            f'<td style="padding:0 6px;user-select:none;width:1em">{sign}</td>'
            f'<td style="white-space:pre;{color}">{html.escape(text)}</td></tr>')
    return ('<div style="overflow-x:auto;border:1px solid rgba(128,128,128,0.3);border-radius:6px">'
            '<table style="border-collapse:collapse;width:100%;font-family:ui-monospace,'
            'SFMono-Regular,Menlo,monospace;font-size:12.5px;line-height:1.6;'
            'font-variant-ligatures:none;font-feature-settings:\'liga\' 0,\'calt\' 0">'
            + "".join(rows) + "</table></div>")


def raw_json_view(obj, key: str) -> None:
    """Raw JSON with copy buttons that also work over plain http (where the
    built-in copy icon of st.code fails: the Clipboard API needs https/localhost)."""
    import streamlit.components.v1 as components
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    payload = json.dumps(text).replace("</", "<\\/")
    c1, c2 = st.columns([1, 1])
    with c1:
        components.html(f"""
<button id="b" style="width:100%;padding:.45rem;border:1px solid #d0d0d8;border-radius:.5rem;
  background:#fff;cursor:pointer;font:14px sans-serif">📋 Copy JSON</button>
<script>
const text = {payload};
const b = document.getElementById("b");
function fallback() {{
  const t = document.createElement("textarea");
  t.value = text; t.style.position = "fixed"; t.style.opacity = "0";
  document.body.appendChild(t); t.focus(); t.select();
  let ok = false; try {{ ok = document.execCommand("copy"); }} catch (e) {{}}
  document.body.removeChild(t); return ok;
}}
b.onclick = async () => {{
  let ok = false;
  try {{ if (navigator.clipboard && window.isSecureContext) {{ await navigator.clipboard.writeText(text); ok = true; }} }} catch (e) {{}}
  if (!ok) ok = fallback();
  b.textContent = ok ? "✅ Copied" : "❌ Copy blocked: use Download";
  setTimeout(() => b.textContent = "📋 Copy JSON", 1800);
}};
</script>""", height=48)
    c2.download_button("⬇️ Download JSON", text, file_name=f"{key}.json", mime="application/json",
                       use_container_width=True, key=f"dl_raw_{key}")
    st.code(text, language="json")


def literal_md(text: str) -> str:
    """Streamlit's markdown turns >=, <=, !=, -> etc. into ≥ ≤ ≠ →, which changes
    what reviewers wrote. Break them up with an invisible word joiner (U+2060)
    outside code spans/blocks and URLs; backslash escapes don't stop the replacement."""
    parts = re.split(r"(```[\s\S]*?```|`[^`\n]*`|https?://\S+)", (text or "").replace("\r\n", "\n"))
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"([<>!=-])(?=[=<>-])", "\\1\u2060", parts[i])
    return "".join(parts)


def thread_comments(rec: dict, ann: dict) -> list:
    """Every comment of the thread (from `thread_conversation`), plus any comment
    only mentioned in the annotation, de-duplicated by comment id and sorted by
    time. Comments the model used as a reviewer question or as gap evidence are
    flagged so they can be tagged."""
    by_id = {}

    def get(cid, **fields):
        c = by_id.setdefault(str(cid), {"id": str(cid), "is_question": False, "evidence_for": [],
                                        "misunderstanding_for": [], "positive_for": [],
                                        "ai_flags": [],
                                        "question_meta": [], "answers": [], "unanswered": False,
                                        "body": "", "author": "?",
                                        "role": "", "created_at": "", "url": ""})
        c.update({k: v for k, v in fields.items() if v})
        return c

    for m in rec.get("thread_conversation") or []:
        get(m.get("comment_id"), body=m.get("body"), author=m.get("author"),
            role=m.get("role"), created_at=m.get("created_at"), url=m.get("html_url"))
    def add_question(q, unanswered: bool):
        if not isinstance(q, dict):
            return
        c = get(q.get("question_comment_id") or q.get("comment_id"),
                body=q.get("question_body") or q.get("body"),
                author=q.get("question_author") or q.get("author"),
                role=q.get("question_role") or q.get("role"),
                created_at=q.get("question_created_at") or q.get("created_at"),
                url=q.get("question_html_url") or q.get("html_url"))
        c["is_question"] = True
        c["unanswered"] = unanswered
        c["question_meta"].append(q)
        # new format: answer_comment_ids; old format: contributor_responses
        for r in (q.get("answer_comment_ids") or []) + (q.get("contributor_responses") or []):
            if isinstance(r, dict):
                a = get(r.get("comment_id"), body=r.get("body"), author=r.get("author"),
                        role=r.get("role"), created_at=r.get("created_at"), url=r.get("html_url"))
            else:
                a = get(r)
            a["answers"].append(q.get("pair_id") or "Q")

    for q in ann["questions"]:
        add_question(q, unanswered=False)
    for q in ann["unanswered"]:
        add_question(q, unanswered=True)
    for g in ann["gaps"]:
        for ev in g.get("evidence", []):
            c = get(ev.get("comment_id"), body=ev.get("body"), author=ev.get("author"),
                    role=ev.get("role"), created_at=ev.get("created_at"), url=ev.get("html_url"))
            if g.get("gap_id") not in c["evidence_for"]:
                c["evidence_for"].append(g.get("gap_id"))

    def tag(evidence, field: str, label: str):
        for ev in evidence_items(evidence):
            if not ev.get("comment_id"):
                continue
            c = get(ev.get("comment_id"), body=ev.get("body"), author=ev.get("author"),
                    role=ev.get("role"), created_at=ev.get("created_at"), url=ev.get("html_url"))
            if label not in c[field]:
                c[field].append(label)

    for n, m in enumerate(ann["misunderstandings"]):
        if isinstance(m, dict):
            tag(m.get("evidence"), "misunderstanding_for", item_id(m, n, MIS_ID_KEYS, "M"))
    for n, p in enumerate(ann["positives"]):
        if isinstance(p, dict):
            tag(p.get("evidence"), "positive_for",
                item_id(p, n, ("positive_id", "indicator_id", "id"), "P"))
    if ann["ai_on_behalf"]:
        tag(ann["ai_on_behalf"].get("evidence"), "ai_flags", "🤖 AI-on-behalf evidence")
    if isinstance(ann["ai_provenance"], dict):
        tag(ann["ai_provenance"].get("evidence"), "ai_flags", "🧬 AI-provenance evidence")
    for q in ann["questions"]:
        if isinstance(q, dict) and _as_bool(q.get("answered_only_by_ai_on_behalf")):
            for r in q.get("answer_comment_ids") or []:
                cid = r.get("comment_id") if isinstance(r, dict) else r
                if cid and str(cid) in by_id and "🤖 AI answer on behalf" not in by_id[str(cid)]["ai_flags"]:
                    by_id[str(cid)]["ai_flags"].append("🤖 AI answer on behalf")
    return sorted(by_id.values(), key=lambda c: c["created_at"] or "")


def add_category(parent: str, name: str, description: str, author: str) -> str:
    cid = (parent + SEP if parent else "") + normalize_name(name, not parent)
    with _lock(TAXONOMY_PATH):
        nodes = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))["nodes"]
        if not any(n["id"] == cid for n in nodes):
            nodes.append({"id": cid, "description": description.strip(), "examples": "",
                          "created_by": author, "created_at": _now()})
            _write_taxonomy(nodes)
    return cid


def delete_category(cid: str) -> None:
    with _lock(TAXONOMY_PATH):
        nodes = json.loads(TAXONOMY_PATH.read_text(encoding="utf-8"))["nodes"]
        _write_taxonomy([n for n in nodes if n["id"] != cid])


def sort_tree(nodes: list) -> list:
    """Depth-first order: each parent followed by its children."""
    return sorted(nodes, key=lambda n: n["id"].split(SEP))


def pretty(cid: str) -> str:
    return cid.replace(SEP, "  ›  ")


def _review_categories(a: dict) -> list:
    """Category paths a review uses: v1 gap_categories, or Level 2 of the v2 gaps
    (older v2 reviews: Level 2 of the instances)."""
    hr = a.get("human_review") or {}
    if "gap_categories" in hr:
        return hr.get("gap_categories") or []
    ann = hr.get("annotation") or {}
    return ([g["level2_needed_knowledge"] for g in ann.get("gaps") or []
             if isinstance(g, dict) and g.get("level2_needed_knowledge")]
            + [i["level1_subtype"] for i in ann.get("instances") or []
               if isinstance(i, dict) and i.get("level1_subtype")])


def usage_counts(annotations: list) -> dict:
    """Reviews per category, counting a review once for each ancestor too."""
    counts = {}
    for a in annotations:
        hit = set()
        for path in _review_categories(a):
            parts = path.split(SEP)
            hit.update(SEP.join(parts[:i]) for i in range(1, len(parts) + 1))
        for c in hit:
            counts[c] = counts.get(c, 0) + 1
    return counts


# ------------------------------------------------------------- timeline page

def model_positive(r: dict) -> bool:
    return _as_bool((r.get("annotation") or {}).get("has_comprehension_debt"))


def _as_bool(v) -> bool:
    return v is True or str(v).strip().lower() == "true"


def norm_annotation(rec: dict) -> dict:
    """Read the model annotation in either input format into one shape.

    New format: annotation.{has_qa, qa_pairs, unanswered_questions,
                comprehension.{gaps, positive_indicators, ai_provenance}, ...}
    Old format: annotation.{reviewer_questions, gaps, ai_provenance, debt_types, ...}
    """
    ann = rec.get("annotation") or {}
    comp = ann.get("comprehension") or {}
    if "qa_pairs" in ann or "has_qa" in ann or comp:
        questions = ann.get("qa_pairs") or []
        unanswered = ann.get("unanswered_questions") or []
        has_qa = _as_bool(ann["has_qa"]) if "has_qa" in ann else bool(questions or unanswered)
        gaps = comp.get("gaps") or ann.get("gaps") or []
        positives = comp.get("positive_indicators") or []
        prov = comp.get("ai_provenance") or ann.get("ai_provenance")
    else:  # old format
        questions = ann.get("reviewer_questions") or []
        unanswered, positives = [], []
        has_qa = bool(questions)
        gaps = ann.get("gaps") or []
        prov = ann.get("ai_provenance")
    misunderstandings = [m for m in (comp.get("misunderstandings") or ann.get("misunderstandings") or [])
                         if m]
    aob = comp.get("ai_on_behalf") or ann.get("ai_on_behalf")
    if not isinstance(aob, dict):
        aob = {"status": aob} if aob else None
    return {"has_qa": has_qa, "questions": questions, "unanswered": unanswered,
            "gaps": gaps, "positives": positives, "ai_provenance": prov,
            "misunderstandings": misunderstandings, "ai_on_behalf": aob,
            # explicit flag if the model gives one, else inferred from the list
            "has_misunderstanding": (_as_bool(ann["has_misunderstanding"])
                                     if "has_misunderstanding" in ann else bool(misunderstandings)),
            "thread_category": str(ann.get("thread_category") or "(missing)"),
            "aob_gap_missing": (_as_bool(ann.get("ai_on_behalf_gap_missing"))
                                or _aob_gap_missing(questions, gaps)),
            "debt": _as_bool(ann.get("has_comprehension_debt")),
            "evidence_tier": ann.get("evidence_tier"), "debt_types": ann.get("debt_types") or []}


def _aob_gap_missing(questions: list, gaps: list) -> bool:
    """True if a Q&A pair was answered only by AI on the contributor's behalf but is
    not linked to any existing gap. The model's own ai_on_behalf_gap_missing flag is
    never set in practice, so this is derived from the pairs and gaps instead."""
    gap_ids = {str(g.get("gap_id")) for g in gaps if isinstance(g, dict) and g.get("gap_id")}
    return any(isinstance(q, dict) and _as_bool(q.get("answered_only_by_ai_on_behalf"))
               and not {str(x) for x in (q.get("linked_gap_ids") or [])} & gap_ids
               for q in questions)


def ai_provenance_status(rec: dict) -> str:
    """The model's AI-provenance status for a thread, as a display string."""
    prov = norm_annotation(rec)["ai_provenance"]
    status = prov.get("status") if isinstance(prov, dict) else prov
    return str(status) if status not in (None, "") else "(missing)"


def ai_on_behalf_status(ann: dict) -> str:
    """The model's ai_on_behalf.status, as a display string."""
    aob = ann["ai_on_behalf"] or {}
    status = aob.get("status")
    return str(status) if status not in (None, "") else "(missing)"


def ai_only_answers(ann: dict) -> bool:
    """True if some contributor answer came only from AI acting on their behalf."""
    aob = ann["ai_on_behalf"] or {}
    return (_as_bool(aob.get("contributor_only_ai_answers"))
            or any(_as_bool(q.get("answered_only_by_ai_on_behalf"))
                   for q in ann["questions"] if isinstance(q, dict)))


def evidence_items(ev) -> list:
    """Evidence entries as dicts: full comment objects pass through, bare ids are wrapped."""
    out = []
    for e in ev or []:
        if isinstance(e, dict):
            out.append(e)
        elif e not in (None, ""):
            out.append({"comment_id": str(e)})
    return out


def item_id(item: dict, n: int, keys: tuple, prefix: str) -> str:
    for k in keys:
        if item.get(k):
            return str(item[k])
    return f"{prefix}{n + 1}"


MIS_ID_KEYS = ("misunderstanding_id", "id")
MIS_DESC_KEYS = ("misunderstanding_description", "description", "summary")


def thread_date(rec: dict):
    """When the thread started: its earliest comment timestamp (UTC), or None."""
    stamps = [m.get("created_at") for m in rec.get("thread_conversation") or []
              if m.get("created_at")]
    if not stamps:
        return None
    try:
        return datetime.fromisoformat(min(stamps).replace("Z", "+00:00"))
    except ValueError:
        return None


def human_gap_votes(annotations: list) -> dict:
    """thread_id -> list of gap_exists votes from human reviewers."""
    votes = {}
    for a in annotations:
        hr = a.get("human_review") or {}
        if "gap_exists" in hr:
            votes.setdefault(str(a.get("thread_id")), []).append(bool(hr["gap_exists"]))
    return votes


def timeline_page(records: "LazyRecords") -> None:
    import altair as alt
    import pandas as pd

    st.header("📈 Comprehension gaps over time")
    st.caption("Each thread is dated by its first comment. Shows only positive threads "
               "(with a comprehension gap) per period.")

    c1, c2, c3 = st.columns([2, 2, 3])
    label_src = c1.radio("Gap label from", ["Model", "Human reviews"], horizontal=True,
                         help="Human reviews: majority vote of everyone who reviewed the "
                              "thread (ties count as gap). Unreviewed threads are skipped.")
    grain = c2.radio("Group by", ["Month", "Quarter", "Year"], horizontal=True)
    idx = records.idx
    repos = sorted(set(idx["repo"]))
    picked = set(c3.multiselect("Repositories", repos, placeholder="All repositories"))

    votes = human_gap_votes(load_annotations()) if label_src == "Human reviews" else {}
    rows, undated = [], 0
    for tid, repo, positive, date in zip(idx["thread_id"], idx["repo"], idx["positive"], idx["date"]):
        if picked and repo not in picked:
            continue
        if label_src == "Model":
            gap = positive
        else:
            v = votes.get(tid)
            if not v:
                continue
            gap = sum(v) * 2 >= len(v)
        if not gap:
            continue
        if date is None:
            undated += 1
            continue
        rows.append({"date": datetime.fromisoformat(date).replace(tzinfo=None), "gap": gap,
                     "repo": repo, "thread_id": tid})

    if not rows:
        st.info("No dated positive threads match this selection."
                + (" No human reviews saved yet." if label_src == "Human reviews" and not votes else ""))
        return

    df = pd.DataFrame(rows)
    freq = {"Month": "M", "Quarter": "Q", "Year": "Y"}[grain]
    df["period"] = df["date"].dt.to_period(freq).dt.start_time
    agg = df.groupby("period").size().rename("gapped").reset_index()
    # Fill empty periods with zeros so gaps in time are visible, not skipped.
    full = pd.period_range(df["date"].min(), df["date"].max(), freq=freq).start_time
    agg = agg.set_index("period").reindex(full, fill_value=0).rename_axis("period").reset_index()
    agg["gapped"] = agg["gapped"].astype(int)
    fmt = {"Month": "%b %Y", "Quarter": "%Y-Q", "Year": "%Y"}[grain]
    if grain == "Quarter":
        agg["label"] = agg["period"].dt.year.astype(str) + "-Q" + agg["period"].dt.quarter.astype(str)
    else:
        agg["label"] = agg["period"].dt.strftime(fmt)

    n_gap = int(agg["gapped"].sum())
    m = st.columns(3)
    m[0].metric("🟢 Positive threads", f"{n_gap:,}")
    m[1].metric(f"Busiest {grain.lower()}", agg.loc[agg["gapped"].idxmax(), "label"])
    m[2].metric(f"Avg per {grain.lower()}", f"{agg['gapped'].mean():.1f}")
    if undated:
        st.caption(f"{undated} positive thread(s) without comment timestamps are left out.")

    # ---- distribution of positives over time
    x = alt.X("period:T", title=grain, axis=alt.Axis(format=fmt if grain != "Quarter" else "%Y-%m"))
    tip = [alt.Tooltip("label:N", title=grain), alt.Tooltip("gapped:Q", title="Positive threads")]
    bars = alt.Chart(agg).mark_bar(color="#16a34a", opacity=0.85).encode(
        x=x, y=alt.Y("gapped:Q", title="Positive threads"), tooltip=tip)
    text = alt.Chart(agg[agg["gapped"] > 0]).mark_text(dy=-6, fontSize=10, color="#64748b").encode(
        x=x, y="gapped:Q", text="gapped:Q")
    st.subheader("Positive threads per period")
    st.altair_chart((bars + text).properties(height=380), use_container_width=True)

    # ---- table with change vs. previous period
    st.subheader("Per-period numbers")
    table = agg[["label", "gapped"]].copy()
    table["Δ vs. previous"] = table["gapped"].diff()
    table["Share of all positives"] = (table["gapped"] / n_gap).round(3)
    table = table.rename(columns={"label": grain, "gapped": "🟢 Positive threads"})
    st.dataframe(table, hide_index=True, use_container_width=True,
                 column_config={"Share of all positives": st.column_config.NumberColumn(format="percent")})


# ---------------------------------------------------------------- flows page
# Conversation flow after discovery (Action Codebook v1). Each thread in
# FLOWS_PATH is a list of steps (one per comment) carrying ordered action codes.
# The editor is a small custom component (components/flow_editor) with drag and drop.

ACTION_CODEBOOK = [  # (code, group, meaning)
    ("R_IDENTIFY", "Reviewer", "Points out an issue in the change"),
    ("R_REQUEST_INFO", "Reviewer", "Asks the contributor to explain or justify the change "
                                   "(incl. asking the AI to explain)"),
    ("R_SUGGEST", "Reviewer", "Proposes a concrete fix or alternative"),
    ("R_EXPLAIN", "Reviewer", "Explains how the code / API / project actually works (teaching, correcting)"),
    ("R_CHALLENGE", "Reviewer", "Questions the contributor's understanding of their change"),
    ("R_RAISE_AI", "Reviewer", "Says, suspects or asks whether the change or reply is AI-generated"),
    ("R_DISMISS_AI_ANSWER", "Reviewer", "Rejects an AI-sourced justification as evidence "
                                        "(\"ChatGPT does not trump the docs\")"),
    ("R_DEMAND_VERIFICATION", "Reviewer", "Asks the contributor to test / review their own change "
                                          "before submitting"),
    ("R_FLAG_SLOP", "Reviewer", "Labels the contribution AI slop / low effort"),
    ("R_RETRACT", "Reviewer", "Withdraws own claim (reviewer was wrong)"),
    ("R_ESCALATE", "Reviewer", "Brings in another reviewer or maintainer"),
    ("R_ACK", "Reviewer", "Accepts the contributor's explanation or fix, thanks"),
    ("R_APPROVE", "Reviewer", "Approves the change in the thread"),
    ("R_REJECT", "Reviewer", "Rejects, closes or refuses the contribution"),
    ("R_DISENGAGE", "Reviewer", "Leaves the discussion without resolution (\"I'm out of here\")"),
    ("C_ACK", "Contributor", "Acknowledges or apologises, without further content"),
    ("C_ADMIT_LAPSE", "Contributor", "Admits not checking, reviewing or testing the change"),
    ("C_ADMIT_NOT_KNOW", "Contributor", "Says they cannot explain, are unsure, or do not remember"),
    ("C_ATTRIBUTE_AI", "Contributor", "Links a specific part of the change to an AI tool"),
    ("C_DISCLOSE_AI", "Contributor", "General statement of AI use, not tied to the discussed issue"),
    ("C_DENY_AI", "Contributor", "Denies that the change or reply is AI-generated"),
    ("C_QUOTE_AI", "Contributor", "Pastes or relays AI output as the answer (\"AI says...\")"),
    ("C_CONSULT_AI", "Contributor", "Turns to an AI to investigate or answer the reviewer's question"),
    ("C_AI_ON_BEHALF", "Contributor", "Reply explicitly marked as written by an AI tool"),
    ("C_EXPLAIN", "Contributor", "Gives an explanation in own words"),
    ("C_DEFEND", "Contributor", "Defends the original choice"),
    ("C_VERIFY", "Contributor", "Reports checking / testing / tracing to settle the question"),
    ("C_ASK", "Contributor", "Asks the reviewer for clarification or guidance"),
    ("C_DEFER_DECISION", "Contributor", "Leaves the decision to maintainers (\"I'll leave it to you\")"),
    ("C_ACCEPT_SUGGESTION", "Contributor", "Accepts the proposed change"),
    ("C_PROMISE_FIX", "Contributor", "Says they will fix or look into it"),
    ("C_REPORT_FIX", "Contributor", "Says it is fixed, removed or done"),
    ("C_WITHDRAW", "Contributor", "Closes, drafts or abandons the PR"),
    ("C_SELF_FLAG", "Contributor", "Contributor opens the thread by flagging doubt about own change"),
    ("BOT_COMMENT", "Other", "Comment by an automated account (kept so the flow shows who answered)"),
    ("C_OTHER", "Other", "Pilot only: unmatched contributor action + short note, card-sorted later"),
    ("R_OTHER", "Other", "Pilot only: unmatched reviewer action + short note, card-sorted later"),
]
BASE_CODEBOOK = {c: {"group": g, "meaning": m} for c, g, m in ACTION_CODEBOOK}
ACTION_GROUPS = {"Reviewer": "R_", "Contributor": "C_", "Other": ""}
FLOW_ACTORS = ["reviewer", "pr_author", "bot"]
FLOW_CHIP_COLORS = {"R": ("#dbeafe", "#1d4ed8"), "C": ("#fef3c7", "#92400e"),
                    "B": ("#e2e8f0", "#334155"), "O": ("#ede9fe", "#6d28d9")}

_flow_editor = None


def flow_editor(**kwargs):
    global _flow_editor
    if _flow_editor is None:
        import streamlit.components.v1 as components
        _flow_editor = components.declare_component(
            "flow_editor", path=str(Path(__file__).parent / "components" / "flow_editor"))
    return _flow_editor(**kwargs)


# ---- team-added actions: [{"code", "group", "meaning", "created_by", "created_at"}]

def load_custom_actions() -> list:
    with _lock(ACTIONS_PATH):
        if not ACTIONS_PATH.exists():
            return []
        try:
            return json.loads(ACTIONS_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return []


def _write_custom_actions(rows: list) -> None:
    ACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=ACTIONS_PATH.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(tmp, ACTIONS_PATH)


_codebook_cache = {"mtime": None, "data": BASE_CODEBOOK}


def codebook() -> dict:
    """Base codebook plus team-added actions (re-read when actions.json changes)."""
    try:
        mtime = ACTIONS_PATH.stat().st_mtime
    except OSError:
        return BASE_CODEBOOK
    if _codebook_cache["mtime"] != mtime:
        data = dict(BASE_CODEBOOK)
        for a in load_custom_actions():
            data.setdefault(a["code"], {"group": a["group"], "meaning": a["meaning"], "custom": True,
                                        "created_by": a.get("created_by", "")})
        _codebook_cache.update(mtime=mtime, data=data)
    return _codebook_cache["data"]


def normalize_action_code(name: str, group: str) -> str:
    code = re.sub(r"[^A-Z0-9_]", "", "_".join(name.strip().upper().split()))
    prefix = ACTION_GROUPS.get(group, "")
    if prefix and not code.startswith(prefix):
        code = prefix + code.lstrip("_")
    return code


def add_custom_action(name: str, group: str, meaning: str, author: str):
    code = normalize_action_code(name, group)
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*[A-Z0-9]", code) or code in ACTION_GROUPS.values():
        return False, "Give the action a name (letters, digits, underscores)."
    if not meaning.strip():
        return False, "Add a short meaning so others know when to use it."
    with _lock(ACTIONS_PATH):
        rows = json.loads(ACTIONS_PATH.read_text(encoding="utf-8")) if ACTIONS_PATH.exists() else []
        if code in BASE_CODEBOOK or any(r["code"] == code for r in rows):
            return False, f"`{code}` already exists."
        rows.append({"code": code, "group": group, "meaning": meaning.strip(),
                     "created_by": author, "created_at": _now()})
        _write_custom_actions(rows)
    return True, f"Added `{code}`. It is now in the palette for everyone."


def delete_custom_action(code: str) -> None:
    with _lock(ACTIONS_PATH):
        rows = json.loads(ACTIONS_PATH.read_text(encoding="utf-8")) if ACTIONS_PATH.exists() else []
        _write_custom_actions([r for r in rows if r["code"] != code])


def custom_actions_panel(flows: list, annotator: str) -> None:
    custom = load_custom_actions()
    used = {}
    for steps in flows:  # list of action flows (lists of steps)
        for s in steps:
            for a in s.get("actions") or []:
                used[a] = used.get(a, 0) + 1
    msg = st.session_state.pop("action_msg", None)
    if msg:
        st.toast(msg[1], icon="✅" if msg[0] else "⚠️")
    # fixed label: a label that changes would re-create the expander and collapse it
    with st.expander("➕ Add a new action", expanded=bool(msg)):
        if msg:
            (st.success if msg[0] else st.error)(msg[1])
        st.caption(f"{len(custom)} team-added action(s). New actions appear in the palette for everyone.")
        with st.form("new_action", clear_on_submit=True, border=False):
            c1, c2 = st.columns([1, 2])
            group = c1.selectbox("Who does it", list(ACTION_GROUPS),
                                 help="Reviewer codes get the R_ prefix, Contributor codes C_.")
            name = c2.text_input("Code", placeholder="e.g. REQUEST_TESTS → R_REQUEST_TESTS")
            meaning = st.text_input("Meaning", placeholder="When should an annotator use this action?")
            if st.form_submit_button("Add action", type="primary", disabled=not annotator):
                st.session_state.action_msg = add_custom_action(name, group, meaning, annotator)
                st.rerun()
        if not annotator:
            st.caption("👈 Enter your name in the sidebar to add actions.")
        for a in custom:
            r1, r2 = st.columns([6, 1])
            n = used.get(a["code"], 0)
            r1.markdown(f"`{a['code']}` · {a['group']} · {a['meaning']}  \n"
                        f"<span style='font-size:0.8em;opacity:0.7'>added by {a.get('created_by') or '?'} "
                        f"{str(a.get('created_at', ''))[:10]} · used {n}×</span>", unsafe_allow_html=True)
            r2.button("Delete", key=f"del_action_{a['code']}", on_click=delete_custom_action,
                      args=(a["code"],), disabled=n > 0 or not annotator, use_container_width=True,
                      help="Only actions no flow uses can be deleted." if n else None)


# ---- flow annotation input (one JSON line per thread, model output):
# {thread_id, repo, pr_number, annotation: {
#    gaps: [{gap_id, level1_type, level2_needed_knowledge, level3_reason, evidence}],
#    contributing_factors: [{gap_id, level1_source, level2_factor, level3_reason, evidence}],
#    action_flow: [{comment_id, actions, note}],
#    final_outcome: {level1_merge_status, level2_author_reported, author_evidence,
#                    level3_commit_evidence, commit_shas, note,
#                    positive_indicators: [{positive_id, gap_id (or null), kind, depth,
#                                           description, evidence}],
#                    understanding_at_end: [{gap_id, status, positive_ids, reason}]},
#    ai_provenance: {status, evidence},
#    validation_errors, _usage}}
# Files in the previous format ("instances") and the old flows.json are converted on
# reading (upgrade_flow_ann), so they can still be opened.

# The four layers of an annotation, then AI provenance; each gets its own agreement.
FA_CATEGORIES = [("gaps", "① Gaps"), ("contributing_factors", "② Contributing factors"),
                 ("action_flow", "③ Action flow"), ("final_outcome", "④ Final outcome"),
                 ("ai_provenance", "🧬 AI provenance")]
# Known values per field (values found in the input file are added at runtime).
FA_VOCAB = {
    "level1_type": ["doesnt_know", "misunderstood", "missed", "forgot"],
    "level1_source": ["author_admitted", "reviewer_revealed", "not_stated"],
    "level2_factor": ["overtrust_in_ai", "self_reported_verification_lapse", "blind_acceptance_of_ai_output", "ai_regression",
                      "insufficient_time_or_effort", "delegated_explanation_to_ai",
                      "copied_without_understanding", "unfamiliar_with_codebase",
                      "unfamiliar_with_external_tech", "other", "not_stated"],
    "level1_merge_status": ["merged", "closed_unmerged", "open"],
    "level2_author_reported": ["reported_fixed", "promised_fix", "declined_or_deferred", "reverted",
                               "not_reported"],
    "level3_commit_evidence": ["confirms_fix", "confirms_partial_fix", "contradicts_report",
                               "unrelated_or_generic", "no_commits"],
    "kind": ["mechanism", "rationale", "integration", "prediction_edge_case", "acknowledged_fix"],
    "depth": ["deep", "surface", "rationale", "acknowledgment"],
    "ai_provenance": ["contributor_reports_ai_use", "reviewer_alleges_ai_use", "conflicting_reports",
                      "unestablished"],
    "status": ["demonstrated", "claimed_only", "not_demonstrated", "not_assessable"],
}
FA_GAP_FIELDS = ("gap_id", "level1_type", "level2_needed_knowledge", "level3_reason", "evidence")
# Gap fields of an earlier input: kept in files and reviews that have them, but not edited
# and not counted as a change.
FA_RETIRED_FIELDS = ("code_origin", "code_origin_evidence")
FA_FACTOR_FIELDS = ("gap_id", "level1_source", "level2_factor", "level3_reason", "evidence")
FA_OUTCOME_FIELDS = ("level1_merge_status", "level2_author_reported", "author_evidence",
                     "level3_commit_evidence", "commit_shas", "note", "positive_indicators",
                     "understanding_at_end")
FA_POS_FIELDS = ("positive_id", "gap_id", "kind", "depth", "description", "evidence")
FA_UND_FIELDS = ("gap_id", "status", "positive_ids", "reason")  # earlier input also had "evidence": kept
FA_LIST_FIELDS = ("evidence", "positive_ids")  # fields holding lists of ids
FA_AGREE = ["Agree", "Partially", "Disagree"]


def _ev_ids(ev) -> list:
    out = []
    for e in ev or []:
        cid = e.get("comment_id") if isinstance(e, dict) else e
        if cid not in (None, ""):
            out.append(str(cid))
    return out


def _norm_item(x, fields: tuple) -> dict:
    """A gap or factor with every field present; unknown fields are kept."""
    x = x if isinstance(x, dict) else {"level3_reason": str(x)}
    return {**{f: _ev_ids(x.get(f)) if f in FA_LIST_FIELDS else str(x.get(f) or "") for f in fields},
            **{k: v for k, v in x.items() if k not in fields}}


def is_old_flow_ann(a: dict) -> bool:
    return isinstance(a, dict) and "instances" in a and "gaps" not in a


def upgrade_flow_ann(a: dict, pr_status=None) -> dict:
    """Previous format (instances with nested factors, change_made) -> four layers."""
    gaps, factors, und = [], [], []
    for n, i in enumerate(a.get("instances") or [], 1):
        if not isinstance(i, dict):
            continue
        gid, l2 = f"G{n}", i.get("level1_subtype")
        sub_is_type = l2 in FA_VOCAB["level1_type"]  # cannot_account › doesnt_know / forgot
        gaps.append({"gap_id": gid, "level1_type": l2 if sub_is_type else i.get("level1_category"),
                     "level2_needed_knowledge": None if sub_is_type else l2,
                     "level3_reason": i.get("level3_note"), "evidence": i.get("evidence")})
        if i.get("understanding_at_end"):
            und.append({"gap_id": gid, "status": i["understanding_at_end"]})
        factors += [{"gap_id": gid, "level1_source": f.get("source"), "level2_factor": f.get("factor"),
                     "level3_reason": f.get("justification"), "evidence": f.get("evidence")}
                    for f in i.get("contributing_factors") or [] if isinstance(f, dict)]
    fo = a.get("final_outcome") or {}
    return {"gaps": gaps, "contributing_factors": factors, "action_flow": a.get("action_flow"),
            "final_outcome": {"level1_merge_status": "closed_unmerged" if pr_status == "closed" else pr_status,
                              "understanding_at_end": und,
                              "level3_commit_evidence": fo.get("change_made"),
                              "commit_shas": fo.get("evidence_commit_shas"), "note": fo.get("note")},
            "ai_provenance": a.get("ai_provenance")}


def norm_flow_ann(a: dict) -> dict:
    """The editable part of a flow annotation, with every field present."""
    a = a or {}
    fo = a.get("final_outcome") or {}
    gaps = [_norm_item(x, FA_GAP_FIELDS) for x in a.get("gaps") or []]
    for n, g in enumerate(gaps, 1):
        g["gap_id"] = g["gap_id"] or f"G{n}"
    positives = [_norm_item(x, FA_POS_FIELDS) for x in fo.get("positive_indicators") or [] if isinstance(x, dict)]
    for n, x in enumerate(positives, 1):
        x["positive_id"] = x["positive_id"] or f"P{n}"
    prov = a.get("ai_provenance")
    prov = prov if isinstance(prov, dict) else {"status": prov}
    return {
        "gaps": gaps,
        "contributing_factors": [_norm_item(x, FA_FACTOR_FIELDS) for x in a.get("contributing_factors") or []],
        "action_flow": [{"comment_id": str(s.get("comment_id") or ""),
                         "actions": [str(c) for c in s.get("actions") or []],
                         "note": s.get("note") or ""}
                        for s in a.get("action_flow") or [] if isinstance(s, dict)],
        "final_outcome": {
            "level1_merge_status": str(fo.get("level1_merge_status") or ""),
            "level2_author_reported": str(fo.get("level2_author_reported") or ""),
            "author_evidence": _ev_ids(fo.get("author_evidence")),
            "level3_commit_evidence": str(fo.get("level3_commit_evidence") or ""),
            "commit_shas": [str(x) for x in fo.get("commit_shas") or []],
            "note": fo.get("note") or "",
            "positive_indicators": positives,
            "understanding_at_end": [_norm_item(x, FA_UND_FIELDS) for x in fo.get("understanding_at_end") or []
                                     if isinstance(x, dict)],
            **{k: v for k, v in fo.items() if k not in FA_OUTCOME_FIELDS}},
        "ai_provenance": _norm_item(prov, ("status", "evidence")),
    }


def denorm_flow_ann(a: dict) -> dict:
    """Back to the input schema (empty values become null)."""
    nul = lambda d: {k: None if v == "" else v for k, v in d.items()}
    return {"gaps": [nul(x) for x in a["gaps"]],
            "contributing_factors": [nul(x) for x in a["contributing_factors"]],
            "action_flow": [nul(s) for s in a["action_flow"]],
            "final_outcome": {**nul(a["final_outcome"]),
                              **{k: [nul(x) for x in a["final_outcome"][k]]
                                 for k in ("positive_indicators", "understanding_at_end")}},
            "ai_provenance": nul(a["ai_provenance"])}


def norm_review_ann(a: dict, model: dict) -> dict:
    """A saved annotation, normalized. Parts that didn't exist yet when it was saved
    (understanding at end, positive indicators, AI provenance) start from the model."""
    out, fo = norm_flow_ann(a), a.get("final_outcome") or {}
    ofo, mfo = out["final_outcome"], model["final_outcome"]
    kept = {g["gap_id"] for g in out["gaps"]}
    if "ai_provenance" not in a:
        out["ai_provenance"] = {**model["ai_provenance"]}
    if "understanding_at_end" not in fo:
        ofo["understanding_at_end"] = [dict(x) for x in mfo["understanding_at_end"] if x["gap_id"] in kept]
    if "positive_indicators" not in fo:
        ofo["positive_indicators"] = [{**x, "gap_id": x["gap_id"] if x["gap_id"] in kept else ""}
                                      for x in mfo["positive_indicators"]]
        ids = {x["gap_id"]: x["positive_ids"] for x in mfo["understanding_at_end"]}
        for x in ofo["understanding_at_end"]:
            x["positive_ids"] = x["positive_ids"] or list(ids.get(x["gap_id"], []))
    return out


def flow_record(rec: dict, n: int) -> dict:
    a = rec.get("annotation") or {}
    old = True
    if "annotation" not in rec and "flow" in rec:  # old flows.json format
        ann = upgrade_flow_ann({"action_flow": rec.get("flow"),
                                "final_outcome": {"change_made": rec.get("change_made")}})
    elif is_old_flow_ann(a):
        ann = upgrade_flow_ann(a, rec.get("pr_status"))
    else:
        ann, old = a, False
    return {"idx": n, "thread_id": str(rec.get("thread_id")), "repo": rec.get("repo"),
            "pr_number": rec.get("pr_number"), "ann": norm_flow_ann(ann), "old_format": old,
            "validation_errors": a.get("validation_errors") or [], "raw": rec}


@st.cache_data(show_spinner=False, max_entries=4)
def _parse_flow_input(data: bytes) -> list:
    text = data.decode("utf-8").strip()
    if text.startswith("["):
        rows = json.loads(text)
    else:
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return [flow_record(r, n) for n, r in enumerate(rows) if isinstance(r, dict) and r.get("thread_id")]


def load_flow_reviews() -> list:
    with _lock(FLOW_REVIEWS_PATH):
        return read_jsonl(FLOW_REVIEWS_PATH)


def is_old_review(r: dict) -> bool:
    """Reviews made before the four-layer format. Kept on disk, shown read-only."""
    return is_old_flow_ann((r.get("human_review") or {}).get("annotation"))


def upsert_flow_review(record: dict) -> None:
    """Replace this annotator's four-layer review of this thread (or append), and log the
    save. Reviews in the previous format are never replaced."""
    key = (str(record["thread_id"]), record["human_review"]["annotator"])
    with _lock(FLOW_REVIEWS_PATH):
        rows = [r for r in read_jsonl(FLOW_REVIEWS_PATH)
                if is_old_review(r)
                or (str(r.get("thread_id")), (r.get("human_review") or {}).get("annotator")) != key]
        rows.append(record)
        write_jsonl_atomic(FLOW_REVIEWS_PATH, rows)
        with open(FLOWS_HISTORY_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps({"kind": "flow_review", **record}, ensure_ascii=False) + "\n")


def flow_sequence(flow: list) -> str:
    return " > ".join("+".join(s.get("actions") or []) or "∅" for s in flow)


def _chip_class(code: str) -> str:
    if code == "BOT_COMMENT":
        return "B"
    if code.endswith("_OTHER") or codebook().get(code, {}).get("group") == "Other":
        return "O"
    return "R" if code.startswith("R") else "C"


def chips_html(codes: list) -> str:
    return "".join(
        f'<span class="fc fc-{_chip_class(c)}" title="{html.escape(codebook().get(c, {}).get("meaning", "not in codebook"))}">'
        f"{html.escape(c)}</span>" for c in codes) or '<span class="fc">∅</span>'


def fa_chips_html(steps: list) -> str:
    out = []
    for s in steps:
        acts = s.get("actions") or []
        actor = "🤖" if "BOT_COMMENT" in acts else ("R" if acts and acts[0].startswith("R") else "A" if acts else "?")
        note = f" · {s['note']}" if s.get("note") else ""
        out.append(f'<span class="fs" title="comment {html.escape(str(s.get("comment_id")))}{html.escape(note)}">'
                   f'<b class="fa">{actor}</b>{chips_html(acts)}</span>')
    return '<span class="far">→</span>'.join(out)


FLOW_CSS = """<style>
.flow-row { padding: 8px 10px; border: 1px solid rgba(128,128,128,0.3); border-radius: 8px; margin-bottom: 6px; }
.flow-row .fh { font-size: 0.85rem; margin-bottom: 4px; opacity: 0.85; }
.flow-row .fh code { font-size: 0.8rem; }
.flow-row .fn { font-size: 0.8rem; opacity: 0.7; margin-top: 4px; }
.fs { display: inline-flex; gap: 3px; align-items: center; padding: 2px 4px; border-radius: 6px;
      border: 1px solid transparent; flex-wrap: wrap; }
.fa { font-size: 0.75rem; opacity: 0.7; margin-right: 2px; }
.far { opacity: 0.5; margin: 0 4px; }
.fc { font: 600 11px/1.6 ui-monospace, Menlo, monospace; padding: 1px 6px; border-radius: 999px;
      margin-right: 3px; display: inline-block; }
.fb { font-size: 0.75rem; padding: 1px 7px; border-radius: 4px; margin-left: 4px;
      background: rgba(128,128,128,0.16); }
.fb.warn { background: rgba(220,38,38,0.14); color: rgb(185,28,28); }
.fb.ok { background: rgba(22,163,74,0.14); color: rgb(21,128,61); }
""" + "".join(f".fc-{k} {{ background: {bg}; color: {fg}; }}" for k, (bg, fg) in FLOW_CHIP_COLORS.items()) + """
div[class*="st-key-facard_"] { background: rgba(59,130,246,0.07); border: 1px solid rgba(59,130,246,0.45) !important;
    border-left: 5px solid rgb(59,130,246) !important; border-radius: 8px; }
div[class*="st-key-faai_"] { background: rgba(100,116,139,0.10); border: 1px solid rgba(100,116,139,0.50) !important;
    border-left: 5px solid rgb(100,116,139) !important; border-radius: 8px; }
div[class*="st-key-fainst_"] { background: rgba(46,160,67,0.08); border: 1px solid rgba(46,160,67,0.5) !important;
    border-left: 5px solid rgb(46,160,67) !important; border-radius: 8px; }
.icard { border: 1px solid rgba(128,128,128,0.35); border-left: 5px solid #8b5cf6; border-radius: 8px;
    padding: 10px 12px; margin: 8px 0; }
.ititle { font-weight: 700; margin-bottom: 6px; }
.isec { margin-top: 8px; padding: 8px 10px; border-radius: 6px; background: rgba(128,128,128,0.08); }
.ih { font-weight: 700; font-size: 0.9rem; margin-bottom: 6px; opacity: 0.85; }
.irow { display: grid; grid-template-columns: 150px 1fr; gap: 8px; padding: 3px 0; font-size: 0.92rem; }
.ik { font-weight: 600; opacity: 0.7; }
.il3 { font-style: italic; }
.isep { margin: 0 6px; opacity: 0.5; }
.ib { display: inline-block; font: 600 12px/1.6 ui-monospace, Menlo, monospace; padding: 1px 8px;
      border-radius: 999px; background: rgba(128,128,128,0.18); }
.ib-missed { background: #fef3c7; color: #92400e; }
.ib-misunderstood { background: #fee2e2; color: #b91c1c; }
.ib-doesnt_know, .ib-cannot_account { background: #ede9fe; color: #6d28d9; }
.ib-l2 { background: #e0e7ff; color: #3730a3; }
.ib-none { opacity: 0.55; font-style: italic; }
.ib-factor { background: #ffedd5; color: #9a3412; }
.fdel, .fdel * { text-decoration: line-through; text-decoration-thickness: 2px; }
.fdel { opacity: 0.55; }
.fnew { display: inline; padding: 1px 4px; border-radius: 6px; background: rgba(22,163,74,0.16);
        box-shadow: inset 0 0 0 1px rgba(22,163,74,0.55); }
.icard.iadd { border-left-color: rgb(22,163,74); }
.icard.irem { border-left-color: rgb(220,38,38); border-style: dashed; }
.fa-facts { display: grid; grid-template-columns: max-content 1fr; gap: 6px 12px; margin-top: 4px;
    padding: 10px 12px; border-radius: 6px; background: rgba(128,128,128,0.10); font-size: 0.95rem; }
.fa-facts .k { font-weight: 600; opacity: 0.8; }
.fa-facts code { font-size: 0.9rem; padding: 1px 6px; border-radius: 4px; background: rgba(128,128,128,0.18); }
</style>"""


def fa_facts_html(pairs) -> str:
    return ('<div class="fa-facts">' + "".join(
        f'<span class="k">{html.escape(k)}</span><span>{v}</span>' for k, v in pairs) + "</div>")


def flow_thread_comments(rec: dict) -> list:
    """Thread comments for the editor, numbered c1..cn by time, tagged with what the
    first annotation (main input file) used them for (question, answer, gap evidence,
    misunderstanding). These tags end in "(v1)" so they don't mix with the v2 gaps."""
    out = []
    for n, c in enumerate(thread_comments(rec, norm_annotation(rec)), 1):
        tags = []
        if c["is_question"]:
            tags.append("❓ unanswered question" if c["unanswered"] else "❓ question")
        tags += [f"↩ answer to {a}" for a in dict.fromkeys(c["answers"])]
        tags += [f"🧾 evidence {g}" for g in c["evidence_for"]]
        tags += [f"🤔 misunderstanding {m}" for m in c["misunderstanding_for"]]
        tags += [f"👍 positive {p}" for p in c["positive_for"]]
        tags += c["ai_flags"]
        out.append({"id": c["id"], "n": n, "author": c["author"], "role": c["role"],
                    "created_at": c["created_at"], "url": c["url"],
                    "body": (c["body"] or "")[:6000], "tags": [f"{t} (v1)" for t in tags]})
    return out


def _actor_of(c) -> str:
    if not c:
        return "reviewer"
    if str(c.get("author") or "").lower().endswith("[bot]") or c.get("role") == "bot":
        return "bot"
    return "pr_author" if c.get("role") == "pr_author" else "reviewer"


def fa_label(it: dict, mine: dict) -> str:
    mark = "✅ " if it["thread_id"] in mine else ""
    types = ", ".join(dict.fromkeys(g["level1_type"] or "—" for g in it["ann"]["gaps"])) or "no gap"
    return (f"{mark}#{it['idx'] + 1} · {it.get('repo')} PR {it.get('pr_number')} · {types} · "
            f"{it['ann']['final_outcome']['level1_merge_status'] or '—'}")


def _fa_keys(tid: str) -> dict:
    return {k: f"fa_{k}_{tid}" for k in (
        "flow", "merge", "reported", "rep_ev", "commit", "shas", "onote", "prov", "prov_ev", "notes",
        *[f"agree_{c}" for c, _ in FA_CATEGORIES])}


# Gaps and factors are edited with one widget per field. Their layout lives in
# st.session_state["fa_<kind>struct_<tid>"] = [{"u": uid, "extra": {...}}] where kind is
# "i" (gap), "f" (factor), "p" (positive indicator) or "u" (understanding at end of a gap);
# widget keys are fa_<kind>_<tid>_<uid>_<field>.
FA_KINDS = {"i": {"id": "gap_id", "l1": "level1_type", "l2": "level2_needed_knowledge",
                  "l3": "level3_reason", "ev": "evidence"},
            "p": {"id": "positive_id", "gap": "gap_id", "kind": "kind", "depth": "depth",
                  "l3": "description", "ev": "evidence"},
            "u": {"id": "gap_id", "st": "status", "pos": "positive_ids", "l3": "reason"},
            "f": {"id": "gap_id", "l1": "level1_source", "l2": "level2_factor",
                  "l3": "level3_reason", "ev": "evidence"}}


def _wk(kind, tid, u, f):
    return f"fa_{kind}_{tid}_{u}_{f}"


def _sk(kind, tid):
    return f"fa_{kind}struct_{tid}"


def _uid(tid) -> int:
    k = f"fa_uid_{tid}"
    st.session_state[k] = st.session_state.get(k, 0) + 1
    return st.session_state[k]


def _seed_item(kind, tid, item: dict) -> dict:
    u, fields = _uid(tid), FA_KINDS[kind]
    for w, field in fields.items():
        st.session_state[_wk(kind, tid, u, w)] = list(item[field]) if field in FA_LIST_FIELDS else item[field]
    return {"u": u, "extra": {k: v for k, v in item.items() if k not in fields.values()}}


def fa_add_gap(tid) -> None:
    struct = st.session_state[_sk("i", tid)]
    used = {st.session_state[_wk("i", tid, e["u"], "id")] for e in struct}
    n = 1
    while f"G{n}" in used:
        n += 1
    struct.append(_seed_item("i", tid, _norm_item({"gap_id": f"G{n}"}, FA_GAP_FIELDS)))
    fa_add_und(tid, f"G{n}")


def fa_add_und(tid, gid) -> None:
    st.session_state[_sk("u", tid)].append(_seed_item("u", tid, _norm_item({"gap_id": gid}, FA_UND_FIELDS)))


def fa_add_positive(tid) -> None:
    struct = st.session_state[_sk("p", tid)]
    used = {st.session_state[_wk("p", tid, e["u"], "id")] for e in struct}
    n = 1
    while f"P{n}" in used:
        n += 1
    struct.append(_seed_item("p", tid, _norm_item({"positive_id": f"P{n}"}, FA_POS_FIELDS)))


def fa_add_factor(tid, gid) -> None:
    st.session_state[_sk("f", tid)].append(_seed_item("f", tid, _norm_item({"gap_id": gid}, FA_FACTOR_FIELDS)))


def fa_rm_item(kind, tid, u) -> None:
    """Remove one item. A gap goes together with its factors and understanding (its positive
    indicators stay, without a gap); a positive indicator also leaves every understanding."""
    ss = st.session_state
    if kind == "i":
        gid = ss[_wk("i", tid, u, "id")]
        for k in ("f", "u"):
            ss[_sk(k, tid)] = [e for e in ss[_sk(k, tid)] if ss[_wk(k, tid, e["u"], "id")] != gid]
        for e in ss[_sk("p", tid)]:
            if ss[_wk("p", tid, e["u"], "gap")] == gid:
                ss[_wk("p", tid, e["u"], "gap")] = ""
    if kind == "p":
        pid = ss[_wk("p", tid, u, "id")]
        for e in ss[_sk("u", tid)]:
            key = _wk("u", tid, e["u"], "pos")
            ss[key] = [x for x in ss[key] if x != pid]
    ss[_sk(kind, tid)] = [e for e in ss[_sk(kind, tid)] if e["u"] != u]


def fa_init_state(tid: str, base: dict, review: dict, comments: list) -> dict:
    """Seed the widgets for this thread once (from my saved review, else the model)."""
    K = _fa_keys(tid)
    by_id = {c["id"]: c for c in comments}
    ss = st.session_state
    if K["flow"] not in ss:
        ss[K["flow"]] = [{"comment_id": s["comment_id"], "actor": _actor_of(by_id.get(s["comment_id"])),
                          "actions": list(s["actions"]), "note": s["note"]} for s in base["action_flow"]]
    for kind, rows in (("i", base["gaps"]), ("f", base["contributing_factors"]),
                       ("p", base["final_outcome"]["positive_indicators"]),
                       ("u", base["final_outcome"]["understanding_at_end"])):
        # Streamlit drops the values of widgets that were not on screen (other thread or page):
        # seed again when that happened.
        struct = ss.get(_sk(kind, tid))
        if struct is None or any(_wk(kind, tid, e["u"], w) not in ss for e in struct for w in FA_KINDS[kind]):
            ss[_sk(kind, tid)] = [_seed_item(kind, tid, x) for x in rows]
    fo = base["final_outcome"]
    defaults = {"merge": fo["level1_merge_status"], "reported": fo["level2_author_reported"],
                "rep_ev": list(fo["author_evidence"]), "commit": fo["level3_commit_evidence"],
                "shas": "\n".join(fo["commit_shas"]), "onote": fo["note"],
                "prov": base["ai_provenance"]["status"], "prov_ev": list(base["ai_provenance"]["evidence"]),
                "notes": (review or {}).get("notes", "")}
    for c, _ in FA_CATEGORIES:
        v = ((review or {}).get("agreement") or {}).get(c)
        if v in FA_AGREE:
            defaults[f"agree_{c}"] = v
    for k, v in defaults.items():
        ss.setdefault(K[k], v)
    if ss.get("fa_prev_screen") != tid:
        # Coming back to a thread: Streamlit may still hold the values, but the browser
        # recreates the widgets empty and is only sent values assigned in this run. Only on
        # (re)entry, since assigning on every run could overwrite text being typed.
        for key in [*K.values(), *(_wk(kind, tid, e["u"], w) for kind in FA_KINDS
                                   for e in ss[_sk(kind, tid)] for w in FA_KINDS[kind])]:
            if key in ss:
                ss[key] = ss[key]
    return K


def fa_collect(tid: str, base: dict) -> dict:
    """Current widget values as a normalized annotation (`base` supplies unknown outcome fields)."""
    K, ss = _fa_keys(tid), st.session_state

    def items(kind):
        return [{**{field: (list(ss[_wk(kind, tid, e["u"], w)]) if field in FA_LIST_FIELDS
                            else (ss[_wk(kind, tid, e["u"], w)] or ""))
                    for w, field in FA_KINDS[kind].items()}, **e["extra"]} for e in ss[_sk(kind, tid)]]

    return {
        "gaps": items("i"),
        "contributing_factors": items("f"),
        "action_flow": [{"comment_id": str(s.get("comment_id") or ""), "actions": list(s.get("actions") or []),
                         "note": s.get("note") or ""} for s in ss[K["flow"]]],
        "final_outcome": {
            "level1_merge_status": ss[K["merge"]] or "", "level2_author_reported": ss[K["reported"]] or "",
            "author_evidence": list(ss[K["rep_ev"]]), "level3_commit_evidence": ss[K["commit"]] or "",
            "commit_shas": [x.strip() for x in (ss[K["shas"]] or "").splitlines() if x.strip()],
            "note": ss[K["onote"]] or "", "positive_indicators": items("p"),
            "understanding_at_end": items("u"),
            **{k: v for k, v in base["final_outcome"].items() if k not in FA_OUTCOME_FIELDS}},
        "ai_provenance": {**base["ai_provenance"], "status": ss[K["prov"]] or "", "evidence": list(ss[K["prov_ev"]])},
    }


def fa_changed(a: dict, model: dict) -> list:
    def part(x, c):
        if c == "final_outcome":  # evidence of an understanding: earlier input only
            return {**x[c], "understanding_at_end": [{k: v for k, v in u.items() if k != "evidence"}
                                                     for u in x[c]["understanding_at_end"]]}
        if c != "gaps":
            return x[c]
        return [{k: v for k, v in g.items() if k not in FA_RETIRED_FIELDS} for g in x["gaps"]]

    return [c for c, _ in FA_CATEGORIES if part(a, c) != part(model, c)]


def fa_reset(tid: str) -> None:
    for k in list(_fa_keys(tid).values()) + [_sk(k, tid) for k in FA_KINDS]:
        st.session_state.pop(k, None)
    for k in [k for k in st.session_state if str(k).startswith(tuple(f"fa_{k}_{tid}_" for k in FA_KINDS))]:
        del st.session_state[k]
    st.session_state[f"fa_from_model_{tid}"] = True
    st.session_state[f"fa_ver_{tid}"] = st.session_state.get(f"fa_ver_{tid}", 0) + 1


def fa_values(a: dict, field: str) -> list:
    """Every value an annotation uses for a field, across its layers."""
    if field == "ai_provenance":
        return [a[field]["status"]] if a[field]["status"] else []
    fo = a["final_outcome"]
    rows = (a["gaps"] + a["contributing_factors"] + [fo] + fo["positive_indicators"]
            + fo["understanding_at_end"])
    return [r[field] for r in rows if r.get(field)]


def fa_vocab(items: list, field: str, current=None) -> list:
    """Known values + values used in the file + the current one ("" = not set, last)."""
    seen = list(FA_VOCAB.get(field, []))
    for it in items:
        seen += fa_values(it["ann"], field)
    if current:
        seen.append(current)
    return list(dict.fromkeys(seen)) + [""]


def _pill(text: str, cls: str = "") -> str:
    return f'<span class="ib {cls}">{html.escape(text)}</span>'


def _irow(k: str, v: str) -> str:
    return f'<div class="irow"><span class="ik">{html.escape(k)}</span><span>{v}</span></div>'


# ---- machine label crossed out, manual label next to it. In all of these `new` is the manual
# version; None = the machine has the item and the human removed it. old None = human added it.
def fa_diff(old, new, fmt) -> str:
    """fmt(value), or the machine value crossed out followed by the manual one."""
    if old == new:
        return fmt(new)
    return " ".join(([f'<span class="fdel" title="machine">{fmt(old)}</span>'] if old else [])
                    + [f'<span class="fnew" title="manual">✏️ {fmt(new) if new else "<i>not set</i>"}</span>'])


def fa_diff_ids(old: list, new: list, links) -> str:
    """Id lists (evidence, commits, indicators): what was dropped crossed out, what was added marked."""
    kept = [x for x in new if x in old]
    gone, added = [x for x in old if x not in new], [x for x in new if x not in old]
    if not gone and not added:
        return links(new)
    return " ".join(([links(kept)] if kept else [])
                    + ([f'<span class="fdel" title="machine">{links(gone)}</span>'] if gone else [])
                    + ([f'<span class="fnew" title="manual">✏️ {links(added)}</span>'] if added else []))


def fa_diff_chips(old: list, new: list) -> str:
    if old == new:
        return chips_html(new)
    gone, added = [c for c in old if c not in new], [c for c in new if c not in old]
    kept = [c for c in new if c in old]
    if not gone and not added:  # only reordered or repeated
        gone, added, kept = old, new, []
    return " ".join(([chips_html(kept)] if kept else [])
                    + ([f'<span class="fdel" title="machine">{chips_html(gone)}</span>'] if gone else [])
                    + ([f'<span class="fnew" title="manual">✏️ {chips_html(added)}</span>'] if added else []))


def fa_pair(old: list, new: list, key) -> list:
    """(machine item, manual item) pairs with the same key value, in machine order; None = missing."""
    left, out = list(new), []
    for o in old:
        n = next((x for x in left if x[key] == o[key]), None)
        if n is not None:
            left = [x for x in left if x is not n]
        out.append((o, n))
    return out + [(None, n) for n in left]


def fa_pair_factors(old: list, new: list) -> list:
    """Factors have no id: pair the most similar ones of the same gap."""
    def score(o, n):
        return sum(o[f] == n[f] for f in ("level1_source", "level2_factor", "level3_reason", "evidence"))

    cands = sorted(((-score(o, n), i, j) for i, o in enumerate(old) for j, n in enumerate(new)
                    if o["gap_id"] == n["gap_id"]))
    match, used = {}, set()
    for _, i, j in cands:
        if i not in match and j not in used:
            match[i] = j
            used.add(j)
    return ([(o, new[match[i]] if i in match else None) for i, o in enumerate(old)]
            + [(None, n) for j, n in enumerate(new) if j not in used])


_text = lambda v: html.escape(v) or "—"
_code = lambda v: f"<code>{html.escape(v or '—')}</code>"


def fa_item_html(title: str, rows: list, old, new, fields: tuple, ev_links) -> str:
    """One gap or factor as a card. rows: (label, field, css class of a value)."""
    item = new or old
    o = old or {f: [] if f in FA_LIST_FIELDS else "" for f in fields}
    n = item if new else o  # a removed item shows its machine values, all crossed out
    body = ("".join(_irow(k, fa_diff(o[f], n[f], lambda v, cls=cls: _pill(pretty(v), cls(v)) if v
                                     else _pill("not set", "ib-none"))) for k, f, cls in rows)
            + _irow("L3 · reason", fa_diff(o["level3_reason"], n["level3_reason"],
                                           lambda v: f'<span class="il3">{_text(v)}</span>'))
            + _irow("🧾 Evidence", fa_diff_ids(o["evidence"], n["evidence"], ev_links))
            + "".join(_irow(k, f"<code>{html.escape(json.dumps(v, ensure_ascii=False))}</code>")
                      for k, v in item.items() if k not in fields))
    cls, tag = ("irem", " · 🗑 removed manually") if not new else ("iadd", " · ✏️ added manually") if not old else ("", "")
    return (f'<div class="icard {cls}"><div class="ititle">{html.escape(title + tag)}</div>'
            + (f'<div class="fdel">{body}</div>' if not new else body) + "</div>")


def fa_gap_html(old, new, ev_links) -> str:
    return fa_item_html(f"🕳️ {(new or old)['gap_id']}",
                        [("L1 · type", "level1_type", lambda v: f"ib-{v}"),
                         ("L2 · needed knowledge", "level2_needed_knowledge", lambda v: "ib-l2")],
                        old, new, FA_GAP_FIELDS, ev_links)


def fa_factor_html(old, new, ev_links) -> str:
    return fa_item_html(f"🧩 for {(new or old)['gap_id'] or '—'}",
                        [("L1 · source", "level1_source", lambda v: ""),
                         ("L2 · factor", "level2_factor", lambda v: "ib-factor")],
                        old, new, FA_FACTOR_FIELDS, ev_links)


def fa_prov_pairs(old: dict, new: dict, ev_links) -> list:
    return [("Status", fa_diff(old["status"], new["status"], _code)),
            ("🧾 Evidence", fa_diff_ids(old["evidence"], new["evidence"], ev_links)),
            *[(k, f"<code>{html.escape(json.dumps(v, ensure_ascii=False))}</code>")
              for k, v in new.items() if k not in ("status", "evidence")]]


def fa_outcome_pairs(old: dict, new: dict, repo, ev_links) -> list:
    shas = lambda ids: ", ".join(
        f'<a href="https://github.com/{html.escape(str(repo))}/commit/{html.escape(s)}" '
        f'target="_blank"><code>{html.escape(s[:10])}</code></a>' for s in ids) or "—"
    names = lambda ids: html.escape(", ".join(ids)) or "—"

    def rows(key, idf, fields, label, show):
        out = []
        for o, n in fa_pair(old[key], new[key], idf):
            tag = " · 🗑 removed" if n is None else " · ✏️ added" if o is None else ""
            blank = {f: [] if f in FA_LIST_FIELDS else "" for f in fields}
            v = show(o or blank, n or o)
            out.append((label(n or o) + tag, f'<span class="fdel">{v}</span>' if n is None else v))
        return out

    return [("L1 · merge status", fa_diff(old["level1_merge_status"], new["level1_merge_status"], _code)),
            ("L2 · author reported", fa_diff(old["level2_author_reported"], new["level2_author_reported"], _code)),
            ("🧾 Author evidence", fa_diff_ids(old["author_evidence"], new["author_evidence"], ev_links)),
            ("L3 · commit evidence", fa_diff(old["level3_commit_evidence"], new["level3_commit_evidence"], _code)),
            ("Commits", fa_diff_ids(old["commit_shas"], new["commit_shas"], shas)),
            ("Note", fa_diff(old["note"], new["note"], _text)),
            *rows("positive_indicators", "positive_id", FA_POS_FIELDS,
                  lambda x: f"👍 {x['positive_id']} · {x['gap_id'] or 'no gap'}",
                  lambda o, n: (("" if o["gap_id"] == n["gap_id"] or not o["positive_id"] else
                                 fa_diff(o["gap_id"], n["gap_id"], _code) + " ")
                                + f"{fa_diff(o['kind'], n['kind'], _code)} {fa_diff(o['depth'], n['depth'], _code)} "
                                f"🧾 {fa_diff_ids(o['evidence'], n['evidence'], ev_links)}"
                                f"<br>{fa_diff(o['description'], n['description'], _text)}")),
            *rows("understanding_at_end", "gap_id", FA_UND_FIELDS,
                  lambda u: f"🎓 Understanding at end · {u['gap_id'] or '—'}",
                  lambda o, n: (f"{fa_diff(o['status'], n['status'], _code)} "
                                f"👍 {fa_diff_ids(o['positive_ids'], n['positive_ids'], names)}"
                                + (f" 🧾 {ev_links(_ev_ids(n['evidence']))}" if n.get("evidence") else "")
                                + f"<br>{fa_diff(o['reason'], n['reason'], _text)}")),
            *[(k, f"<code>{html.escape(json.dumps(v, ensure_ascii=False))}</code>")
              for k, v in new.items() if k not in FA_OUTCOME_FIELDS]]


def fa_comment_tags(old: dict, new: dict) -> dict:
    """comment id -> badges of what it is evidence for; machine badges the human changed are
    crossed out, followed by the manual one."""
    out = {}

    def add(color, o_ids, n_ids, o_text, n_text):
        esc = lambda t: re.sub(r"([\[\]~*`])", r"\\\1", t)
        for cid in dict.fromkeys([*o_ids, *n_ids]):
            same = cid in o_ids and cid in n_ids and o_text == n_text
            row = out.setdefault(cid, [])
            if same:
                row.append(f":{color}-badge[{esc(o_text)}]")
                continue
            if cid in o_ids:
                row.append(f":gray-badge[~~{esc(o_text)}~~]")
            if cid in n_ids:
                row.append(f":{color}-badge[✏️ {esc(n_text)}]")

    def items(pairs, color, text, ids=lambda x: x["evidence"]):
        for o, n in pairs:
            add(color, ids(o) if o else [], ids(n) if n else [], text(o) if o else "", text(n) if n else "")

    ofo, nfo = old["final_outcome"], new["final_outcome"]
    items(fa_pair(old["gaps"], new["gaps"], "gap_id"), "orange", lambda g: f"🧾 {g['gap_id']} evidence")
    for u in ofo["understanding_at_end"]:  # evidence of an understanding: earlier input only
        add("blue", *[_ev_ids(u.get("evidence"))] * 2, *[f"🎓 {u['gap_id']} understanding"] * 2)
    items(fa_pair(ofo["positive_indicators"], nfo["positive_indicators"], "positive_id"), "green",
          lambda x: f"👍 {x['positive_id']} positive")
    items([(old["ai_provenance"], new["ai_provenance"])], "violet", lambda x: "🧬 AI provenance")
    items(fa_pair_factors(old["contributing_factors"], new["contributing_factors"]), "red",
          lambda f: f"🧩 {f['gap_id']} factor: {f['level2_factor']}")
    add("green", ofo["author_evidence"], nfo["author_evidence"], *["🏁 outcome evidence"] * 2)
    return out


def fa_step_html(title: str, o, n) -> str:
    """One action-flow step; machine actions the human dropped are crossed out."""
    old, new = o or {"actions": [], "note": ""}, n or {"actions": [], "note": ""}
    note = fa_diff(old["note"], new["note"], lambda v: f"<i style='opacity:.75'>{html.escape(v)}</i>" if v else "")
    chips = chips_html([]) if not old["actions"] and not new["actions"] else fa_diff_chips(old["actions"], new["actions"])
    tag = " · 🗑 removed" if n is None else " · ✏️ added" if o is None else ""
    if n is None:
        note = f'<span class="fdel"><i>{html.escape(old["note"])}</i></span>' if old["note"] else ""
    return (f"<div style='padding:3px 0'><b style='opacity:.6;font-size:.8rem'>{html.escape(title)}{tag}</b> "
            f"{chips} {note}</div>")


def is_lead(name) -> bool:
    return str(name or "").strip().lower() == LEAD_ANNOTATOR.strip().lower()


def fa_review(items: list, ids: list, records, annotator: str, reviews: list, old_reviews: list) -> None:
    """One thread (st.session_state.fa_sel), with Prev / Next over `ids` (the sidebar list)."""
    by_idx = {it["idx"]: it for it in items}
    mine = {str(r["thread_id"]): r["human_review"] for r in reviews
            if (r.get("human_review") or {}).get("annotator") == annotator}

    def step(d: int):
        p = ids.index(st.session_state.fa_sel) + d
        st.session_state.fa_sel = ids[max(0, min(len(ids) - 1, p))]

    it = by_idx[st.session_state.fa_sel]
    tid, model = it["thread_id"], it["ann"]
    row = thread_row_lookup(records).get(tid) if records else None
    rec = records[row] if row is not None else None
    comments = flow_thread_comments(rec) if rec else []
    by_cid = {c["id"]: c for c in comments}
    prev = mine.get(tid)
    from_model = st.session_state.get(f"fa_from_model_{tid}", False)
    base = model if (from_model or not prev) else norm_review_ann(prev["annotation"], model)
    K = fa_init_state(tid, base, None if from_model else prev, comments)

    st.html(FLOW_CSS)
    url = (rec or {}).get("html_url")
    pos = ids.index(it["idx"])
    n1, n2, n3 = st.columns([1, 7, 1])
    n1.button("◀ Prev", on_click=step, args=(-1,), use_container_width=True, disabled=pos == 0, key="fa_prev")
    n3.button("Next ▶", on_click=step, args=(1,), use_container_width=True,
              disabled=pos >= len(ids) - 1, key="fa_next")
    n2.markdown(f"### {it.get('repo')} · PR #{it.get('pr_number')} "
                f"<span style='font-size:0.6em;color:gray'>(#{it['idx'] + 1} · {pos + 1} of {len(ids)} in list)</span>",
                unsafe_allow_html=True)
    meta = st.columns(5)
    meta[0].markdown(f"**Thread** [{tid}]({url})" if url else f"**Thread** `{tid}`")
    meta[1].markdown(f"**Author** `{(rec or {}).get('pr_author', '?')}`")
    meta[2].markdown(f"**File** `{(rec or {}).get('path', '?')}`")
    meta[3].markdown(f"**PR** `{model['final_outcome']['level1_merge_status'] or '?'}`")
    if url:
        meta[4].markdown(f"[Open on GitHub ↗]({url})")
    if rec is None:
        st.warning(f"Thread {tid} is not in the current input file (sidebar), so comment text "
                   "can't be shown. You can still review the annotation.")
    elif rec.get("pr_description"):
        with st.expander("📄 PR description"):
            st.markdown(literal_md(rec["pr_description"]))
    others = sorted({r["human_review"]["annotator"] for r in reviews
                     if str(r.get("thread_id")) == tid and r["human_review"].get("annotator") != annotator})
    if others:
        st.caption("Also reviewed by: " + ", ".join(others))
    if it["validation_errors"]:
        st.warning("**Model validation errors:** " + " · ".join(
            literal_md(e if isinstance(e, str) else json.dumps(e, ensure_ascii=False)) for e in it["validation_errors"]))

    # the model's annotation next to mine (saved review + unsaved edits): machine labels I
    # changed are crossed out below
    human = fa_collect(tid, base)
    step_pairs = list(enumerate(fa_pair(model["action_flow"], human["action_flow"], "comment_id"), 1))
    steps_by_cid = {}
    for n, (o, h) in step_pairs:
        steps_by_cid.setdefault((o or h)["comment_id"], []).append((n, o, h))
    in_model_flow = {s["comment_id"] for s in model["action_flow"]}
    inst_tags = fa_comment_tags(model, human)

    left, right = st.columns([3, 2], gap="large")
    with left:
        t_read, t_tree, t_raw = st.tabs(["📖 Readable", "🌳 JSON tree", "{ } Raw"])
        with t_read:
            a = model
            fo = a["final_outcome"]
            st.markdown("**Model says** — " + " · ".join([
                "gaps: " + (", ".join(f"`{g['level1_type'] or '—'} › {g['level2_needed_knowledge'] or '—'}`"
                                      for g in a["gaps"]) or "none"),
                f"factors: {len(a['contributing_factors'])}",
                f"steps: {len(a['action_flow'])}",
                f"outcome: `{fo['level1_merge_status'] or '—'} › {fo['level2_author_reported'] or '—'} › "
                f"{fo['level3_commit_evidence'] or '—'}`",
                f"AI provenance: `{a['ai_provenance']['status'] or '—'}`"]))
            if fa_changed(human, model):
                st.caption("~~Crossed out~~ = machine label changed manually · ✏️ = your manual label. "
                           "Everything else is the machine label as you accepted it.")
            with st.container(border=True):
                if rec:
                    st.markdown(f"**`{rec.get('path', '')}`**")
                    if rec.get("diff_hunk"):
                        st.html(render_diff_hunk(rec["diff_hunk"]))
                shown_ids = [c["id"] for c in comments] + [s["comment_id"] for s in a["action_flow"]
                                                           if s["comment_id"] and s["comment_id"] not in by_cid]
                st.caption(f"{len(shown_ids)} comment(s) in this thread")
                for n, cid in enumerate(shown_ids, 1):
                    c = by_cid.get(cid, {"id": cid, "author": "?", "role": "", "created_at": "", "url": "",
                                         "body": "_(comment not in the input file)_", "tags": []})
                    with st.container(border=True):
                        badges = [f":blue-badge[{ROLE_LABELS.get(c['role'], c['role'] or '?')}]"]
                        badges += [f":orange-badge[{t}]" if "evidence" in t else f":gray-badge[{t}]"
                                   for t in c["tags"]]
                        badges += list(dict.fromkeys(inst_tags.get(cid, [])))
                        link = f" · [{cid}]({c['url']})" if c.get("url") else f" · `{cid}`"
                        st.markdown(f"**c{n} · {c['author']}** on {(c['created_at'] or '')[:10]}{link} &nbsp; "
                                    + " ".join(badges))
                        for sn, o, h in steps_by_cid.get(cid, []):
                            st.html(FLOW_CSS + fa_step_html(f"step {sn}", o, h))
                        if cid not in in_model_flow:
                            st.caption("not in the model's action flow")
                        st.markdown(literal_md(c["body"]))

            def ev_links(ids):
                return ", ".join(
                    f"<b>c{shown_ids.index(i) + 1}</b> <code>{html.escape(i)}</code>" if i in shown_ids
                    else f"<code>{html.escape(i)}</code>" for i in ids) or "—"

            # ① Gaps
            st.markdown("#### ① Gaps")
            if a["gaps"] or human["gaps"]:
                st.html(FLOW_CSS + "".join(fa_gap_html(o, h, ev_links)
                                           for o, h in fa_pair(a["gaps"], human["gaps"], "gap_id")))
            else:
                st.caption("Model reported no gaps.")

            # ② Contributing factors
            st.markdown("#### ② Contributing factors")
            if a["contributing_factors"] or human["contributing_factors"]:
                st.html(FLOW_CSS + "".join(fa_factor_html(o, h, ev_links) for o, h in fa_pair_factors(
                    a["contributing_factors"], human["contributing_factors"])))
            else:
                st.caption("Model reported no contributing factors.")

            # ③ Action flow
            st.markdown("#### ③ Action flow")
            with st.container(border=True):
                st.html(FLOW_CSS + "".join(fa_step_html(
                    f"step {n} · " + (f"c{shown_ids.index(cid) + 1}" if cid in shown_ids else cid or "—"), o, h)
                    for n, (o, h) in step_pairs for cid in [(o or h)["comment_id"]]))
                seqs = [flow_sequence(x["action_flow"]) or "∅" for x in (a, human)]
                st.caption(f"`{seqs[1]}`" if seqs[0] == seqs[1] else f"~~`{seqs[0]}`~~  \n✏️ `{seqs[1]}`")

            # ④ Final outcome
            st.markdown("#### ④ Final outcome")
            with st.container(border=True, key=f"facard_{tid}"):
                st.html(fa_facts_html(fa_outcome_pairs(fo, human["final_outcome"], it.get("repo"), ev_links)))

            # AI provenance
            st.markdown("#### 🧬 AI provenance")
            with st.container(border=True, key=f"faai_{tid}"):
                st.html(fa_facts_html(fa_prov_pairs(a["ai_provenance"], human["ai_provenance"], ev_links)))

            if rec:
                flow_annotations_panel(rec, tid)

        with t_tree:
            st.json({"flow_annotation": it["raw"], "thread": rec}, expanded=2)
        with t_raw:
            raw_json_view(it["raw"], f"v2_{tid}")

    with right:
        if prev and not from_model:
            st.success(f"You reviewed this on {prev.get('annotated_at', '')[:16].replace('T', ' ')} UTC. "
                       "Saving again updates it.")
        elif from_model and prev:
            st.info("Fields were reset to the model's annotation. Save to replace your earlier review.")
        st.subheader("Your review")
        st.caption("Fields start from " + ("your saved review" if prev and not from_model else "the model's annotation")
                   + ". Edit what's wrong and say how far you agree with the model for each part.")
        changed = set(fa_changed(human, model))
        mark = lambda c: " · ✏️ edited" if c in changed else ""

        def agree(c):
            st.radio("Agree with the model?", FA_AGREE, key=K[f"agree_{c}"], horizontal=True, index=None)

        cmt_ids = [c["id"] for c in comments]
        fmt_c = lambda i: (f"c{cmt_ids.index(i) + 1} · {by_cid[i]['author']} · {by_cid[i]['body'][:50]}"
                           if i in by_cid else f"{i} (not in thread)")

        gaps, factors = st.session_state[_sk("i", tid)], st.session_state[_sk("f", tid)]
        cat_ids = [n["id"] for n in sort_tree(load_taxonomy())]
        sel = lambda label, field, key, **kw: st.selectbox(
            label, fa_vocab(items, field, st.session_state.get(key)), key=key, accept_new_options=True,
            format_func=lambda o: o or "— not set —", **kw)
        cmt_pick = lambda label, key: st.multiselect(
            label, list(dict.fromkeys(cmt_ids + list(st.session_state.get(key) or []))), key=key,
            format_func=fmt_c, accept_new_options=True, placeholder="Pick the comments that show it…")
        gap_id = lambda e: st.session_state[_wk("i", tid, e["u"], "id")]
        gap_name = lambda e: f"{gap_id(e)} · {st.session_state[_wk('i', tid, e['u'], 'l1')] or 'no type'}"

        # ① Gaps
        with st.container(border=True):
            st.markdown(f"**① Gaps** (L1 type › L2 needed knowledge › L3 reason){mark('gaps')}")
            if not gaps:
                st.caption("No gaps. Add one if the thread shows a gap.")
            for e in gaps:
                u = e["u"]
                with st.container(border=True):
                    st.markdown(f"🕳️ **{gap_id(e)}**")
                    sel("Level 1 · type", "level1_type", _wk("i", tid, u, "l1"))
                    l2_key = _wk("i", tid, u, "l2")
                    st.selectbox("Level 2 · needed knowledge (main › sub › …)",
                                 list(dict.fromkeys(cat_ids + fa_vocab(items, "level2_needed_knowledge",
                                                                       st.session_state.get(l2_key)))),
                                 key=l2_key, format_func=lambda c: (pretty(c) if c in cat_ids else
                                                                    f"{c} (not in taxonomy)") if c else "— not set —",
                                 help="Same shared taxonomy as the Annotate page. Pick the most specific "
                                      "category that fits. Missing one? Add it below.")
                    st.text_area("Level 3 · reason", key=_wk("i", tid, u, "l3"), height=100)
                    cmt_pick("🧾 Evidence comments", _wk("i", tid, u, "ev"))
                    st.button("🗑 Remove gap and its factors", key=f"fa_rmi_{tid}_{u}", on_click=fa_rm_item,
                              args=("i", tid, u))
            st.button("➕ Add gap", key=f"fa_addi_{tid}", on_click=fa_add_gap, args=(tid,))

            TOP, NO_GAP = "➕ (new main category)", "— don't set —"

            def on_add_category() -> None:
                name = st.session_state.get("fa_new_cat_name", "").strip()
                if not name:
                    st.session_state.fa_flash = ("error", "Give the new category a name.")
                    return
                parent = st.session_state.get("fa_new_cat_parent")
                parent = "" if parent == TOP else parent
                cid = add_category(parent, name, st.session_state.get("fa_new_cat_desc", ""), annotator)
                target = st.session_state.get("fa_new_cat_inst")
                if target not in (None, NO_GAP):
                    st.session_state[_wk("i", tid, target, "l2")] = cid
                st.session_state.fa_flash = ("success", f"Added category {pretty(cid)}.")

            with st.expander("➕ Add a category or sub-category (Level 2)"):
                with st.form(f"fa_add_cat_{tid}", clear_on_submit=True, border=False):
                    st.selectbox("Put it under", [TOP] + cat_ids, key="fa_new_cat_parent",
                                 format_func=lambda c: c if c == TOP else pretty(c))
                    st.text_input("Name", key="fa_new_cat_name", placeholder="e.g. edge_case_missed")
                    st.text_area("Description (what misunderstanding it captures)", key="fa_new_cat_desc",
                                 height=80)
                    st.selectbox("Also set it as Level 2 of", [NO_GAP] + [e["u"] for e in gaps],
                                 key="fa_new_cat_inst",
                                 format_func=lambda x, names={e["u"]: f"🕳️ {gap_name(e)}" for e in gaps}:
                                 names.get(x, str(x)))
                    st.form_submit_button("Add category", on_click=on_add_category,
                                          disabled=not annotator)
            agree("gaps")

        # ② Contributing factors
        with st.container(border=True):
            st.markdown(f"**② Contributing factors** (L1 source › L2 factor › L3 reason)"
                        f"{mark('contributing_factors')}")
            gid_names = {gap_id(e): gap_name(e) for e in gaps}
            if not gaps:
                st.caption("Factors belong to a gap: add a gap under ① first.")
            for k, e in enumerate(factors, 1):
                u = e["u"]
                with st.container(border=True):
                    id_key = _wk("f", tid, u, "id")
                    cur_gid = st.session_state[id_key]
                    st.selectbox(f"🧩 Factor {k} explains gap", list(dict.fromkeys([*gid_names, cur_gid])), key=id_key,
                                 format_func=lambda g: gid_names.get(g, f"{g or '—'} (no such gap)"))
                    sel("Level 1 · source", "level1_source", _wk("f", tid, u, "l1"))
                    sel("Level 2 · factor", "level2_factor", _wk("f", tid, u, "l2"))
                    st.text_area("Level 3 · reason", key=_wk("f", tid, u, "l3"), height=80)
                    cmt_pick("🧾 Evidence comments", _wk("f", tid, u, "ev"))
                    st.button("🗑 Remove factor", key=f"fa_rmf_{tid}_{u}", on_click=fa_rm_item, args=("f", tid, u))
            for e in gaps:
                st.button(f"➕ Add factor for {gap_id(e)}", key=f"fa_addf_{tid}_{e['u']}", on_click=fa_add_factor,
                          args=(tid, gap_id(e)))
            agree("contributing_factors")

        # ③ Action flow
        with st.container(border=True):
            st.markdown(f"**③ Action flow**{mark('action_flow')}")
            st.caption(f"{len(st.session_state[K['flow']])} steps: "
                       f"`{flow_sequence(st.session_state[K['flow']]) or '∅'}`  \nEdit it in the flow editor below.")
            agree("action_flow")

        # ④ Final outcome
        with st.container(border=True):
            st.markdown(f"**④ Final outcome** (L1 merge status › L2 author reported › L3 commit evidence)"
                        f"{mark('final_outcome')}")
            sel("Level 1 · merge status", "level1_merge_status", K["merge"])
            sel("Level 2 · author reported", "level2_author_reported", K["reported"])
            cmt_pick("🧾 Author evidence comments", K["rep_ev"])
            sel("Level 3 · commit evidence", "level3_commit_evidence", K["commit"])
            st.text_area("Commit SHAs (one per line)", key=K["shas"], height=90)
            st.text_area("Outcome note", key=K["onote"], height=80)
            st.markdown("**👍 Positive indicators**")
            pos_ids = []
            for e in st.session_state[_sk("p", tid)]:
                u = e["u"]
                pid = st.session_state[_wk("p", tid, u, "id")]
                pos_ids.append(pid)
                with st.container(border=True):
                    st.markdown(f"👍 **{pid}**")
                    gap_key = _wk("p", tid, u, "gap")
                    st.selectbox("For gap", list(dict.fromkeys(["", *gid_names, st.session_state[gap_key]])),
                                 key=gap_key, format_func=lambda g: gid_names.get(g, f"{g} (no such gap)")
                                 if g else "— no gap —")
                    sel("Kind", "kind", _wk("p", tid, u, "kind"))
                    sel("Depth", "depth", _wk("p", tid, u, "depth"))
                    st.text_area("Description", key=_wk("p", tid, u, "l3"), height=80)
                    cmt_pick("🧾 Evidence comments", _wk("p", tid, u, "ev"))
                    st.button("🗑 Remove indicator", key=f"fa_rmp_{tid}_{u}", on_click=fa_rm_item,
                              args=("p", tid, u))
            st.button("➕ Add positive indicator", key=f"fa_addp_{tid}", on_click=fa_add_positive, args=(tid,))
            st.markdown("**🎓 Understanding at end** (per gap)")
            und_ids = set()
            for e in st.session_state[_sk("u", tid)]:
                u = e["u"]
                gid = st.session_state[_wk("u", tid, u, "id")]
                und_ids.add(gid)
                with st.container(border=True):
                    st.markdown(f"🕳️ **{gid_names.get(gid, f'{gid or chr(8212)} (no such gap)')}**")
                    sel("Status", "status", _wk("u", tid, u, "st"))
                    pos_key = _wk("u", tid, u, "pos")
                    st.multiselect("👍 Shown by positive indicators",
                                   list(dict.fromkeys(pos_ids + st.session_state[pos_key])), key=pos_key,
                                   placeholder="Pick indicators…")
                    st.text_area("Reason", key=_wk("u", tid, u, "l3"), height=80)
                    st.button("🗑 Remove understanding", key=f"fa_rmu_{tid}_{u}", on_click=fa_rm_item,
                              args=("u", tid, u))
            for gid in gid_names:
                if gid not in und_ids:
                    st.button(f"➕ Add understanding for {gid}", key=f"fa_addu_{tid}_{gid}", on_click=fa_add_und,
                              args=(tid, gid))
            agree("final_outcome")

        # AI provenance
        with st.container(border=True):
            st.markdown(f"**🧬 AI provenance**{mark('ai_provenance')}")
            sel("Provenance status", "ai_provenance", K["prov"])
            cmt_pick("🧾 Evidence comments", K["prov_ev"])
            agree("ai_provenance")

        st.text_area("Your notes (reviewer comments, not part of the annotation)", key=K["notes"], height=100)

        def save(advance: bool) -> None:
            ann = fa_collect(tid, base)
            agreement = {c: st.session_state.get(K[f"agree_{c}"]) for c, _ in FA_CATEGORIES}
            review = {"annotator": annotator,
                      "annotated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "annotation": denorm_flow_ann(ann), "agreement": agreement,
                      "changed_categories": fa_changed(ann, model),
                      "notes": st.session_state.get(K["notes"], "")}
            upsert_flow_review({"thread_id": tid, "repo": it.get("repo"), "pr_number": it.get("pr_number"),
                                "model_annotation": it["raw"].get("annotation") or it["raw"],
                                "human_review": review})
            st.session_state.pop(f"fa_from_model_{tid}", None)
            missing = [lbl for c, lbl in FA_CATEGORIES if not agreement[c]]
            st.session_state.fa_flash = ("success", f"Saved thread {tid}."
                                         + (f" No agreement set for: {', '.join(missing)}." if missing else ""))
            if advance:
                step(1)

        b1, b2 = st.columns(2)
        b1.button("💾 Save", on_click=save, args=(False,), use_container_width=True,
                  disabled=not annotator, key="fa_save")
        b2.button("💾 Save & next ▶", on_click=save, args=(True,), type="primary", use_container_width=True,
                  disabled=not annotator, key="fa_save_next")
        st.button("↺ Reset all fields to the model's annotation", on_click=fa_reset, args=(tid,),
                  use_container_width=True, key="fa_reset_btn")
        st.session_state.fa_on_screen = tid  # every field of this thread was drawn in this run
        if not annotator:
            st.warning("👈 Enter your name in the sidebar to save.")
        if flash := st.session_state.pop("fa_flash", None):
            getattr(st, flash[0])(flash[1])

        lead = next((r["human_review"] for r in reviews if str(r.get("thread_id")) == tid
                     and is_lead(r["human_review"].get("annotator")) and not is_lead(annotator)), None)
        if lead:
            st.divider()
            st.subheader(f"👩‍🔬 {lead.get('annotator')}'s review")
            with st.container(border=True):
                la = norm_flow_ann(lead.get("annotation"))
                st.caption(f"Saved {(lead.get('annotated_at') or '')[:16].replace('T', ' ')} UTC")
                st.markdown(f"**Changed:** {', '.join(lead.get('changed_categories') or []) or 'nothing'}")
                st.markdown("**Agreement:** " + " · ".join(
                    f"{lbl} `{(lead.get('agreement') or {}).get(c) or '—'}`" for c, lbl in FA_CATEGORIES))
                st.html(FLOW_CSS + "".join(fa_gap_html(g, g, ev_links) for g in la["gaps"])
                        + "".join(fa_factor_html(f, f, ev_links) for f in la["contributing_factors"])
                        + f"<div>{fa_chips_html(la['action_flow'])}</div>"
                        + fa_facts_html(fa_outcome_pairs(la["final_outcome"], la["final_outcome"], it.get("repo"), ev_links)
                                        + [(f"🧬 AI provenance · {k}", v)
                                           for k, v in fa_prov_pairs(la["ai_provenance"], la["ai_provenance"], ev_links)]))
                if lead.get("notes"):
                    st.markdown(literal_md(lead["notes"]))

        visible_old = [r["human_review"] for r in old_reviews if str(r.get("thread_id")) == tid
                       and (r["human_review"].get("annotator") == annotator
                            or is_lead(r["human_review"].get("annotator")))]
        for r in visible_old:
            with st.expander(f"🕘 {r.get('annotator')}'s review in the previous format (read-only)"):
                st.caption(f"Saved {(r.get('annotated_at') or '')[:16].replace('T', ' ')} UTC. It stays in the "
                           "reviews file; saving here adds a separate four-layer review.")
                st.json(r, expanded=2)

    # ---- full-width action-flow editor (live: edits go into the draft above)
    st.divider()
    st.subheader(f"🔀 Action flow editor{mark('action_flow')}")
    ver = f"{tid}@{'model' if from_model or not prev else prev.get('annotated_at')}@{st.session_state.get(f'fa_ver_{tid}', 0)}"
    initial = [{"comment_id": s["comment_id"], "actor": _actor_of(by_cid.get(s["comment_id"])),
                "actions": list(s["actions"]), "note": s["note"]} for s in base["action_flow"]]
    val = flow_editor(
        state={"flow": st.session_state[K["flow"]], "discovery_comment_id": ""},
        initial={"flow": initial, "discovery_comment_id": ""},
        version=ver, thread_id=tid, can_save=bool(annotator), live=True, show_fields=False,
        show_discovery=False, step_notes=True,
        title=f"{len(st.session_state[K['flow']])} steps · from "
              + ("your saved review" if prev and not from_model else "the model"),
        comments=comments, codebook=codebook(), actors=FLOW_ACTORS, change_options=[],
        l1_options=[], key=f"fa_editor_{tid}", default=None)
    if (val and val.get("nonce") != st.session_state.get("fa_nonce")
            and str(val.get("thread_id")) == tid and val.get("base_version") == ver):
        st.session_state.fa_nonce = val["nonce"]
        if val["flow"] != st.session_state[K["flow"]]:
            st.session_state[K["flow"]] = val["flow"]
            st.rerun()
    st.caption("Drag actions from the palette onto a step, drag chips to reorder or move them, drag a chip "
               "back to the palette to remove it, ⠿ reorders steps. Changes are kept as a draft until you "
               "press 💾 Save in “Your review”.")


def flows_page(records, annotator: str) -> None:
    st.header("📝 Annotate v2 · conversation flows")
    src = FLOW_INPUT_PATH if FLOW_INPUT_PATH.exists() else (FLOWS_PATH if FLOWS_PATH.exists() else None)
    with st.expander("📂 Flow annotation input", expanded=src is None):
        st.caption(f"One JSON line per thread with an `annotation` block (gaps, contributing_factors, "
                   f"action_flow, final_outcome). Server file: `{FLOW_INPUT_PATH}`. "
                   f"Reviews are saved to `{FLOW_REVIEWS_PATH}`.")
        up = st.file_uploader("Flow annotation JSONL", type=["jsonl", "json", "txt"], key="fa_upload")
        if up and st.button("Use as the team's flow input file", disabled=not annotator):
            FLOW_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            FLOW_INPUT_PATH.write_bytes(up.getvalue())
            st.success(f"Saved to {FLOW_INPUT_PATH}")
            st.rerun()
    if up:
        data, label = up.getvalue(), f"uploaded `{up.name}` (only for you until you save it for the team)"
    elif src:
        data, label = src.read_bytes(), f"`{src.name}`" + (" (old flows format)" if src == FLOWS_PATH else "")
    else:
        st.info(f"No flow annotation file yet. Upload one above, or place it at `{FLOW_INPUT_PATH}`.")
        return
    items = _parse_flow_input(data)
    if not items:
        st.info("The flow annotation file has no records with a thread_id.")
        return
    all_reviews = [r for r in load_flow_reviews() if r.get("human_review")]
    reviews = [r for r in all_reviews if not is_old_review(r)]
    old_reviews = [r for r in all_reviews if is_old_review(r)]
    mine = {str(r["thread_id"]): r["human_review"] for r in reviews
            if r["human_review"].get("annotator") == annotator}
    st.caption(f"{len(items)} threads from {label} · coded with Action Codebook v1")
    if n_old := sum(i["old_format"] for i in items):
        st.warning(f"{n_old} of {len(items)} threads use the previous input format and were converted for display. "
                   "Upload the new file above to review the four-layer annotations.")
    custom_actions_panel([i["ann"]["action_flow"] for i in items]
                         + [norm_flow_ann(r["human_review"].get("annotation"))["action_flow"] for r in all_reviews],
                         annotator)

    # ---- sidebar: filters + thread list (like the Annotate page)
    sb = st.sidebar
    FILTERS = {"level1_type": "① Gap type", "level2_needed_knowledge": "① Needed knowledge",
               "level1_source": "② Factor source", "level2_factor": "② Factor",
               "level1_merge_status": "④ Merge status", "level2_author_reported": "④ Author reported",
               "level3_commit_evidence": "④ Commit evidence", "kind": "④ Positive kind", "depth": "④ Positive depth",
               "status": "④ Understanding at end", "ai_provenance": "🧬 AI provenance"}
    field_vals = lambda a, f: set(fa_values(a, f)) or {"—"}
    with sb.expander("🧩 Filters", expanded=False):
        picked = {f: set(st.multiselect(lbl, sorted(set().union(*(field_vals(i["ann"], f) for i in items))),
                                        placeholder="All", key=f"fa_f_{f}")) for f, lbl in FILTERS.items()}
        p_codes = set(st.multiselect("Contains all of these actions", list(codebook()),
                                     placeholder="Any actions", key="fa_f_codes"))
        p_rev = st.radio("Reviewed by me", ["All", "Reviewed", "Not reviewed"], horizontal=True, key="fa_f_rev")
        p_err = st.checkbox("Only threads with validation errors", key="fa_f_err")

    def keep(it):
        a = it["ann"]
        return (all(not want or want & field_vals(a, f) for f, want in picked.items())
                and p_codes <= {c for s in a["action_flow"] for c in s["actions"]}
                and (p_rev == "All" or (it["thread_id"] in mine) == (p_rev == "Reviewed"))
                and (not p_err or it["validation_errors"]))

    by_idx = {it["idx"]: it for it in items}
    ids = [it["idx"] for it in items if keep(it)]
    done = sum(1 for i in ids if by_idx[i]["thread_id"] in mine)
    sb.caption(f"**{len(ids)}** of {len(items)} thread(s) match")
    sb.progress(done / len(ids) if ids else 0.0, text=f"You: {done} / {len(ids)} reviewed")
    sb.caption(f"Team total: {len(reviews)} reviews saved"
               + (f" (+ {len(old_reviews)} in the previous format)" if old_reviews else ""))

    def find():
        q = st.session_state.fa_find.strip()
        m = re.search(r"discussion_r(\d+)", q)
        q = m.group(1) if m else q.lstrip("#")
        hit = next((it["idx"] for it in items if it["thread_id"] == q), None)
        if hit is None and q.isdigit() and 1 <= int(q) <= len(items):
            hit = int(q) - 1
        if hit is None:
            st.session_state.fa_find_err = f"No thread with ID or row number `{q}`."
        elif hit not in ids:
            st.session_state.fa_find_err = f"Thread #{hit + 1} is hidden by the filters."
        else:
            st.session_state.fa_sel = hit

    sb.text_input("🔍 Find thread", key="fa_find", placeholder="Thread ID, GitHub link, or #row", on_change=find)
    if err := st.session_state.pop("fa_find_err", None):
        sb.error(err)
    if not ids:
        st.success("No threads match the filters.")
        return
    if st.session_state.get("fa_sel") not in ids:
        cur = st.session_state.get("fa_cur")
        st.session_state.fa_sel = cur if cur in ids else ids[0]
    sb.selectbox("Thread", ids, key="fa_sel", format_func=lambda i: fa_label(by_idx[i], mine))
    st.session_state.fa_cur = st.session_state.fa_sel
    if FLOW_REVIEWS_PATH.exists():
        with sb.expander("Download"):
            st.download_button("⬇️ flow_reviews.jsonl", FLOW_REVIEWS_PATH.read_bytes(),
                               file_name="flow_reviews.jsonl", mime="application/json")
    fa_review(items, ids, records, annotator, reviews, old_reviews)


def flow_annotations_panel(rec, tid: str) -> None:
    """The gap annotation of the same thread: human reviews and the model's findings."""
    ann = norm_annotation(rec)
    reviews = [a.get("human_review") or {} for a in load_annotations() if str(a.get("thread_id")) == tid]
    with st.expander(f"🧾 Gap annotation (v1) for this thread · {len(reviews)} human review(s), "
                     f"{len(ann['gaps'])} model gap(s), {len(ann['misunderstandings'])} misunderstanding(s)"):
        h, mdl = st.columns(2, gap="large")
        with h:
            st.markdown("**Human reviews (v1)**")
            if not reviews:
                st.caption("Nobody has reviewed this thread in the annotator yet.")
            for r in reviews:
                gap = {True: "✅ gap", False: "❌ no gap"}.get(r.get("gap_exists"), "—")
                cats = ", ".join(f"`{c}`" for c in r.get("gap_categories") or []) or "no category"
                st.markdown(f"**{r.get('annotator')}** · {gap} · {cats}"
                            + (f" · agrees with model: `{r['model_agreement']}`"
                               if r.get("model_agreement") else ""))
                if r.get("notes"):
                    st.caption(literal_md(r["notes"]))
        with mdl:
            st.markdown("**Model annotation (v1)**")
            st.caption(f"thread category `{ann['thread_category']}` · debt `{ann['debt']}` · "
                       f"AI provenance `{ai_provenance_status(rec)}` · AI on behalf "
                       f"`{ai_on_behalf_status(ann)}`")
            for g in ann["gaps"]:
                st.markdown(f"🕳️ **{g.get('gap_id')} (v1)** " + " ".join(f"`{x}`" for x in g.get("types") or [])
                            + f" — {literal_md(g.get('gap_description', ''))}")
            for n, m in enumerate(ann["misunderstandings"]):
                if isinstance(m, dict):
                    desc = next((m[k] for k in MIS_DESC_KEYS if m.get(k)), "")
                    st.markdown(f"🤔 **{item_id(m, n, MIS_ID_KEYS, 'M')} (v1)** — {literal_md(str(desc))}")
                else:
                    st.markdown(f"🤔 {literal_md(str(m))}")
            if not ann["gaps"] and not ann["misunderstandings"]:
                st.caption("No gaps or misunderstandings from the model.")





# ------------------------------------------------------- 🧬 AI provenance page
# Manual check of the LLM's AI-provenance labels. Input: AIPROV_INPUT_PATH (data/prov.jsonl),
# one line per thread: {thread_id, repo, pr_number, annotation: {provenance_screen:
# {has_ai_provenance: yes|no, status, evidence: [comment_id], ai_role: author|reviewer|both|none}, ...}}.
# Labels saved before ai_role existed (or against an LLM label that has since changed) are kept and
# shown with a "🔁 recheck" mark until the annotator saves the thread again. The reviewer checks each
# label (does AI provenance exist? which type?). The thread text (PR description, diff hunk,
# comments) is mapped by thread_id from the main input file (sidebar "Input data"); only its
# `thread_conversation` is used, never its own `annotation`, so the label shown is prov.jsonl's.
# Reviews: one line per (thread_id, annotator) in AIPROV_REVIEWS_PATH.

AIPROV_INPUT_PATH = Path(os.environ.get("AIPROV_INPUT_PATH", DATA_DIR / "prov.jsonl"))
AIPROV_REVIEWS_PATH = Path(os.environ.get("AIPROV_REVIEWS_PATH", DATA_DIR / "ai_provenance_reviews.jsonl"))
AIPROV_EXISTS = ["Yes", "No", "Unsure"]
# Role of AI in the thread (new prov.jsonl field provenance_screen.ai_role).
AIPROV_ROLES = ["author", "reviewer", "both", "none"]
AIPROV_ROLE_HELP = ("author: AI was used to write (part of) the contribution · reviewer: AI acted as or helped "
                    "a reviewer (e.g. an AI review bot) · both: AI on both sides · none: no AI role in the thread")
AIPROV_ROLE_COLOR = {"author": "#2563eb", "reviewer": "#059669", "both": "#db2777", "none": "#6b7280"}
AIPROV_NONE = {"", "unestablished", "none", "not_stated", "no_ai", "absent"}  # LLM statuses meaning "no"
AIPROV_KEYWORDS = re.compile(
    r"\b(chat\s?gpt|gpt-?[345o][\w.-]*|openai|copilot|claude|anthropic|llms?|gemini|cursor|"
    r"codex|ai[- ](?:generated|assisted|tool|assistant|model)|generated (?:by|with|using) (?:an? )?ai|"
    r"large language model|language model|\bai\b)", re.I)


@st.cache_data(show_spinner=False, max_entries=8)
def _aiprov_parse(data: bytes) -> list:
    rows = []
    for line in data.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and r.get("thread_id") is not None:
                rows.append(r)
    return rows


def aiprov_slim_thread(rec: dict) -> dict:
    """Thread text of an input record, without its annotation: PR fields and comments in one shape
    ({comment_id, author, role, created_at, url, body}), from `comments` or `thread_conversation`."""
    msgs = rec.get("comments") or rec.get("thread_conversation") or []
    comments = [{"comment_id": str(m.get("comment_id")), "author": m.get("author"), "role": m.get("role"),
                 "created_at": m.get("created_at"), "url": m.get("url") or m.get("html_url"),
                 "body": m.get("body") or "", "diff_hunk": m.get("diff_hunk"), "path": m.get("path"),
                 "line": m.get("line")}
                for m in msgs if isinstance(m, dict) and m.get("comment_id") is not None]
    keep = ("pr_description", "pr_author", "pr_state", "pr_status", "commits_after_thread",
            "diff_hunk", "path", "html_url")
    return {**{k: rec[k] for k in keep if rec.get(k) is not None}, "comments": comments}


@st.cache_data(show_spinner="Loading thread text from the input file…", max_entries=4)
def _aiprov_threads(path_str: str, size: int, mtime: float, tids: tuple) -> dict:
    """thread_id -> slim thread, for the given ids, read from the (indexed) main input file."""
    idx = build_index(path_str, size, mtime)
    lookup = _row_lookup(path_str, size, mtime)
    out = {}
    with open(path_str, "rb") as f:
        for t in tids:
            i = lookup.get(t)
            if i is None:
                continue
            f.seek(idx["offset"][i])
            try:
                out[t] = aiprov_slim_thread(json.loads(f.readline()))
            except ValueError:
                pass
    return out


def _aiprov_file_bytes(path: Path):
    return path.read_bytes() if path.exists() else None


def aiprov_llm_of(annotation) -> dict:
    """The LLM's AI-provenance block of an annotation, wherever this format version keeps it."""
    if not isinstance(annotation, dict):
        return None
    ps = annotation.get("provenance_screen")
    if isinstance(ps, dict):  # prov.jsonl ("provenance_only" stage)
        return {"status": ps.get("status") or "", "evidence": _ev_ids(ps.get("evidence")),
                **{k: v for k, v in ps.items() if k not in ("status", "evidence")}}
    for holder in (annotation, annotation.get("comprehension") or {}, annotation.get("final_outcome") or {}):
        p = holder.get("ai_provenance") if isinstance(holder, dict) else None
        if isinstance(p, dict):
            return {"status": p.get("status") or "", "evidence": _ev_ids(p.get("evidence")),
                    **{k: v for k, v in p.items() if k not in ("status", "evidence")}}
        if isinstance(p, str):
            return {"status": p, "evidence": []}
    return None


def aiprov_llm_exists(status) -> bool:
    return str(status or "").strip().lower() not in AIPROV_NONE


def aiprov_llm_yes(prov: dict) -> bool:
    """The LLM's yes/no: its own has_ai_provenance answer when given, else read from the status."""
    has = str((prov or {}).get("has_ai_provenance") or "").strip().lower()
    if has in ("yes", "no", "true", "false"):
        return has in ("yes", "true")
    return aiprov_llm_exists((prov or {}).get("status"))


def aiprov_comment_url(repo, pr, cid) -> str:
    return f"https://github.com/{repo}/pull/{pr}#discussion_r{cid}"


def aiprov_role_of(prov) -> str:
    return str((prov or {}).get("ai_role") or "").strip().lower()


def _aiprov_sig(prov) -> tuple:
    """What a label check depends on: the LLM's yes/no, status, evidence and AI role."""
    if not prov:
        return None
    return (aiprov_llm_yes(prov), prov.get("status") or "", tuple(sorted(prov.get("evidence") or [])),
            aiprov_role_of(prov))


def aiprov_recheck_reasons(review: dict, prov) -> list:
    """Why a saved label (a full review line) should be checked again; empty when it is current."""
    if not review:
        return []
    h = review.get("human_review") or {}
    old = review.get("llm_ai_provenance")
    out = []
    if prov and old and _aiprov_sig(old)[:3] != _aiprov_sig(prov)[:3]:
        out.append("the LLM label changed since you saved")
    if not h.get("ai_role"):
        out.append("no AI role yet (new field)")
    return out


def load_aiprov_reviews() -> list:
    with _lock(AIPROV_REVIEWS_PATH):
        return read_jsonl(AIPROV_REVIEWS_PATH)


def upsert_aiprov_review(record: dict) -> None:
    key = (str(record["thread_id"]), record["human_review"]["annotator"])
    with _lock(AIPROV_REVIEWS_PATH):
        rows = [r for r in read_jsonl(AIPROV_REVIEWS_PATH)
                if (str(r.get("thread_id")), (r.get("human_review") or {}).get("annotator")) != key]
        rows.append(record)
        write_jsonl_atomic(AIPROV_REVIEWS_PATH, rows)


def _aiprov_highlight(text: str) -> str:
    """HTML-escaped comment text with AI-related keywords marked."""
    out, last = [], 0
    for m in AIPROV_KEYWORDS.finditer(text or ""):
        out.append(html.escape(text[last:m.start()]))
        out.append(f'<mark style="background:#fde68a;padding:0 2px;border-radius:3px">'
                   f'{html.escape(m.group(0))}</mark>')
        last = m.end()
    out.append(html.escape((text or "")[last:]))
    return "".join(out)


def _aiprov_pill(text: str, color: str) -> str:
    return (f'<span style="display:inline-block;padding:1px 9px;border-radius:999px;font-size:12px;'
            f'font-weight:600;background:{color}22;color:{color};border:1px solid {color}66;'
            f'margin:0 4px 2px 0">{html.escape(str(text))}</span>')


def _aiprov_status_color(status) -> str:
    return "#7c3aed" if aiprov_llm_exists(status) else "#6b7280"


def aiprov_comment_html(c: dict, n: int, llm_ev: set, human_ev: set) -> str:
    cid = str(c.get("comment_id"))
    role = c.get("role") or "?"
    role_color = {"pr_author": "#2563eb", "reviewer": "#059669", "bot": "#9ca3af"}.get(role, "#6b7280")
    flagged = cid in llm_ev
    border = "#7c3aed" if flagged else "rgba(128,128,128,0.3)"
    badges = _aiprov_pill(role, role_color)
    if flagged:
        badges += _aiprov_pill("🧬 LLM evidence", "#7c3aed")
    if cid in human_ev:
        badges += _aiprov_pill("✏️ your evidence", "#d97706")
    if AIPROV_KEYWORDS.search(c.get("body") or ""):
        badges += _aiprov_pill("🔑 AI keyword", "#b45309")
    when = (c.get("created_at") or "")[:16].replace("T", " ")
    url = c.get("url") or "#"
    return (f'<div style="border:2px solid {border};border-radius:8px;padding:8px 12px;margin:6px 0;'
            f'{"background:rgba(124,58,237,0.05);" if flagged else ""}">'
            f'<div style="font-size:13px;margin-bottom:4px"><b>c{n}</b> · '
            f'<b>{html.escape(str(c.get("author") or "?"))}</b> · {html.escape(when)} · '
            f'<a href="{html.escape(url)}" target="_blank">{html.escape(cid)}</a> &nbsp;{badges}</div>'
            f'<div style="white-space:pre-wrap;font-size:14px;line-height:1.5">'
            f'{_aiprov_highlight(c.get("body") or "")}</div></div>')


def aiprov_llm_panel(llm_rec: dict, prov: dict, cid_n: dict, repo=None, pr=None) -> None:
    st.markdown("#### 🤖 LLM annotation")
    if llm_rec is None:
        st.info("No LLM annotation for this thread in the selected LLM file.")
        return
    if prov is None:
        st.caption("The LLM annotation has no `ai_provenance` block.")
    else:
        status = prov["status"] or "—"
        yes = aiprov_llm_yes(prov)
        color = "#7c3aed" if yes else "#6b7280"
        verdict = "AI provenance: YES" if yes else "AI provenance: NO"
        ev = ", ".join(
            f'<a href="{html.escape(aiprov_comment_url(repo, pr, e))}" target="_blank">'
            + (f"c{cid_n[e]}" if e in cid_n else html.escape(e)) + "</a>"
            for e in prov["evidence"]) or "—"
        odd = ""
        if yes != aiprov_llm_exists(prov["status"]):
            odd = (f'<div style="margin-top:6px;font-size:12px;color:#b45309">⚠️ The LLM\'s yes/no and its status '
                   f'don\'t fit together (has_ai_provenance = {html.escape(str(prov.get("has_ai_provenance")))}).</div>')
        role = aiprov_role_of(prov)
        role_html = (f'<div style="margin-top:6px;font-size:13px">AI role: '
                     f'{_aiprov_pill(role, AIPROV_ROLE_COLOR.get(role, "#6b7280"))}</div>' if role
                     else '<div style="margin-top:6px;font-size:12px;color:#6b7280">AI role: — (not in this file)</div>')
        if role and not yes and role != "none":
            odd += (f'<div style="margin-top:6px;font-size:12px;color:#6b7280">ℹ️ No AI provenance of the code, '
                    f'but the LLM gives AI the role <b>{html.escape(role)}</b>.</div>')
        st.html(f'<div style="border:1px solid {color}55;border-radius:8px;padding:10px 12px">'
                f'{_aiprov_pill(verdict, color)}{_aiprov_pill(status, color)}{role_html}'
                f'<div style="margin-top:6px;font-size:13px">Evidence: {ev}</div>{odd}</div>')
    ann = llm_rec.get("annotation") or {}
    if not (ann.get("gaps") or ann.get("contributing_factors") or ann.get("action_flow")):
        with st.expander("Raw LLM JSON"):
            st.json(llm_rec, expanded=False)
        return
    with st.expander("Other LLM layers (gaps, factors, action flow, outcome)"):
        for g in ann.get("gaps") or []:
            st.markdown(f"**① {g.get('gap_id', 'gap')}** · `{g.get('level1_type')}` · "
                        f"`{g.get('level2_needed_knowledge')}`  \n{literal_md(g.get('level3_reason') or '')}")
        for f in ann.get("contributing_factors") or []:
            st.markdown(f"**② {f.get('gap_id')}** · `{f.get('level1_source')}` · `{f.get('level2_factor')}`"
                        f"  \n{literal_md(f.get('level3_reason') or '')}")
        steps = ann.get("action_flow") or []
        if steps:
            st.markdown("**③ Action flow**  \n" + "  \n".join(
                f"c{cid_n.get(str(s.get('comment_id')), '?')}: " + " + ".join(f"`{a}`" for a in s.get("actions") or [])
                for s in steps))
        fo = ann.get("final_outcome") or {}
        if fo:
            st.markdown(f"**④ Outcome** · `{fo.get('level1_merge_status')}` · `{fo.get('level2_author_reported')}`"
                        f" · `{fo.get('level3_commit_evidence')}`" + (f"  \n{literal_md(fo['note'])}" if fo.get("note") else ""))
        if not (ann.get("gaps") or ann.get("contributing_factors") or steps or fo):
            st.caption("No other layers.")
    with st.expander("Raw LLM JSON"):
        st.json(llm_rec, expanded=False)


def aiprov_summary(items: list, llm: dict, reviews: list, annotator: str) -> None:
    mine = [r for r in reviews if (r.get("human_review") or {}).get("annotator") == annotator]
    hr = {str(r["thread_id"]): r["human_review"] for r in mine}
    labelled = [it for it in items if str(it["thread_id"]) in hr]
    c = st.columns(4)
    c[0].metric("Your labels", f"{len(labelled)} / {len(items)}")
    c[1].metric("AI provenance = Yes", sum(1 for it in labelled if hr[str(it["thread_id"])]["ai_provenance_exists"] == "Yes"))
    c[2].metric("No", sum(1 for it in labelled if hr[str(it["thread_id"])]["ai_provenance_exists"] == "No"))
    c[3].metric("Unsure", sum(1 for it in labelled if hr[str(it["thread_id"])]["ai_provenance_exists"] == "Unsure"))
    types = {}
    for it in labelled:
        t = hr[str(it["thread_id"])].get("ai_provenance_type")
        if t:
            types[t] = types.get(t, 0) + 1
    if types:
        st.markdown("**Your types**: " + " · ".join(f"`{t}` {k}" for t, k in sorted(types.items())))
    roles = {}
    for it in labelled:
        r = hr[str(it["thread_id"])].get("ai_role") or "— (not set)"
        roles[r] = roles.get(r, 0) + 1
    if roles:
        st.markdown("**Your AI roles**: " + " · ".join(f"`{t}` {k}" for t, k in sorted(roles.items())))
    recheck = sum(1 for r in mine if str(r["thread_id"]) in {str(it["thread_id"]) for it in items}
                  and aiprov_recheck_reasons(r, aiprov_llm_of((llm.get(str(r["thread_id"])) or {}).get("annotation"))))
    if recheck:
        st.markdown(f"**🔁 To recheck**: {recheck} of your labels (saved before the new format, or the LLM label changed)")
    both = [it for it in labelled if aiprov_llm_of((llm.get(str(it["thread_id"])) or {}).get("annotation"))]
    if both:
        agree = sum(1 for it in both if hr[str(it["thread_id"])].get("agrees_with_llm_exists"))
        st.markdown(f"**Agreement with the LLM (exists)**: {agree}/{len(both)} ({agree / len(both):.0%})")

    if both:
        rows_h, cols_l = AIPROV_EXISTS, ["LLM: Yes", "LLM: No"]
        mat = {(h, l): 0 for h in rows_h for l in cols_l}
        for it in both:
            p = aiprov_llm_of(llm[str(it["thread_id"])]["annotation"])
            mat[(hr[str(it["thread_id"])]["ai_provenance_exists"], "LLM: Yes" if aiprov_llm_yes(p) else "LLM: No")] += 1
        st.markdown("**You vs LLM: does AI provenance exist?**")
        st.table({l: {f"You: {h}": mat[(h, l)] for h in rows_h} for l in cols_l})
        types = sorted({hr[str(it["thread_id"])].get("ai_provenance_type") or "—" for it in both}
                       | {aiprov_llm_of(llm[str(it["thread_id"])]["annotation"])["status"] or "—" for it in both})
        tmat = {(h, l): 0 for h in types for l in types}
        for it in both:
            h = hr[str(it["thread_id"])].get("ai_provenance_type") or "—"
            l = aiprov_llm_of(llm[str(it["thread_id"])]["annotation"])["status"] or "—"
            tmat[(h, l)] += 1
        st.markdown("**You vs LLM: type** (rows = you, columns = LLM)")
        st.table({f"LLM: {l}": {f"You: {h}": tmat[(h, l)] for h in types} for l in types})
        with_role = [it for it in both if hr[str(it["thread_id"])].get("ai_role")
                     and aiprov_role_of(aiprov_llm_of(llm[str(it["thread_id"])]["annotation"]))]
        if with_role:
            agree_r = sum(1 for it in with_role if hr[str(it["thread_id"])]["ai_role"]
                          == aiprov_role_of(aiprov_llm_of(llm[str(it["thread_id"])]["annotation"])))
            st.markdown(f"**Agreement with the LLM (AI role)**: {agree_r}/{len(with_role)} ({agree_r / len(with_role):.0%})")
            rl = sorted(set(AIPROV_ROLES) | {hr[str(it["thread_id"])]["ai_role"] for it in with_role}
                        | {aiprov_role_of(aiprov_llm_of(llm[str(it["thread_id"])]["annotation"])) for it in with_role})
            rmat = {(h, l): 0 for h in rl for l in rl}
            for it in with_role:
                rmat[(hr[str(it["thread_id"])]["ai_role"],
                      aiprov_role_of(aiprov_llm_of(llm[str(it["thread_id"])]["annotation"])))] += 1
            st.markdown("**You vs LLM: AI role** (rows = you, columns = LLM)")
            st.table({f"LLM: {l}": {f"You: {h}": rmat[(h, l)] for h in rl} for l in rl})

    all_rows = [r for r in reviews if str(r.get("thread_id")) in {str(it["thread_id"]) for it in items}]
    if all_rows:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["thread_id", "repo", "pr_number", "annotator", "ai_provenance_exists", "ai_provenance_type",
                    "ai_role", "evidence", "llm_status", "llm_ai_role", "llm_evidence", "agrees_with_llm_exists",
                    "agrees_with_llm_type", "agrees_with_llm_role", "notes", "annotated_at"])
        for r in all_rows:
            h = r["human_review"]
            w.writerow([r["thread_id"], r.get("repo"), r.get("pr_number"), h.get("annotator"),
                        h.get("ai_provenance_exists"), h.get("ai_provenance_type"), h.get("ai_role"),
                        " ".join(h.get("evidence") or []),
                        (r.get("llm_ai_provenance") or {}).get("status"),
                        (r.get("llm_ai_provenance") or {}).get("ai_role"),
                        " ".join((r.get("llm_ai_provenance") or {}).get("evidence") or []),
                        h.get("agrees_with_llm_exists"), h.get("agrees_with_llm_type"),
                        h.get("agrees_with_llm_role"), h.get("notes"),
                        h.get("annotated_at")])
        st.download_button(f"⬇️ Download all labels for this input (CSV, {len(all_rows)} rows, all annotators)",
                           buf.getvalue(), file_name="ai_provenance_reviews.csv", mime="text/csv")


def aiprov_page(annotator: str, records) -> None:
    st.header("🧬 AI provenance labelling")

    # ---- inputs: the LLM labels to check (prov.jsonl) + optional thread text
    sb = st.sidebar
    sb.markdown("### 🧬 LLM labels to check")
    src = sb.radio("Labels", ["Server file", "Upload"], horizontal=True, key="ap_src")
    if src == "Upload":
        up = sb.file_uploader("LLM provenance JSONL (e.g. prov.jsonl)", type=["jsonl", "json", "txt"], key="ap_up")
        data = up.getvalue() if up else None
        if up and sb.button("Use as server file for the team", key="ap_up_save"):
            AIPROV_INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
            AIPROV_INPUT_PATH.write_bytes(data)
            sb.success(f"Saved to {AIPROV_INPUT_PATH}")
    else:
        data = _aiprov_file_bytes(AIPROV_INPUT_PATH)
        sb.caption(f"`{AIPROV_INPUT_PATH}`")
    labels = _aiprov_parse(data) if data else []

    # Thread text: mapped by thread_id from the main input file (sidebar "Input data").
    tids = tuple(dict.fromkeys(str(r["thread_id"]) for r in labels))
    threads = (_aiprov_threads(str(records.path), records.idx["size"], records.idx["mtime"], tids)
               if isinstance(records, LazyRecords) and tids else {})

    # One item per labelled thread: the thread text (if any) with the label file's fields on top.
    items = [{**threads.get(str(r["thread_id"]), {}), **r} for r in labels]
    llm = {str(it["thread_id"]): {"thread_id": it["thread_id"], "annotation": it["annotation"]}
           for it in items if it.get("annotation")}

    if not items:
        st.info(f"No LLM labels. Upload a JSONL in the sidebar, or place one at `{AIPROV_INPUT_PATH}`.")
        return
    n_text = sum(1 for it in items if it.get("comments"))
    n_yes = sum(1 for r in llm.values() if aiprov_llm_yes(aiprov_llm_of(r["annotation"])))
    st.caption(f"{len(items)} threads · LLM says AI provenance yes {n_yes} / no {len(llm) - n_yes} · "
               f"comment text for {n_text} · labels saved to `{AIPROV_REVIEWS_PATH}`")
    if n_text < len(items):
        st.warning(f"{len(items) - n_text} of {len(items)} threads are not in the input file "
                   f"(`{getattr(records, 'path', '—')}`), so they show only the label and links to GitHub. "
                   "Pick the input file that holds them under *Input data* in the sidebar.")

    reviews = load_aiprov_reviews()
    mine = {str(r["thread_id"]): r["human_review"] for r in reviews
            if (r.get("human_review") or {}).get("annotator") == annotator}
    mine_rows = {str(r["thread_id"]): r for r in reviews
                 if (r.get("human_review") or {}).get("annotator") == annotator}

    def recheck_of(tid: str) -> list:
        return aiprov_recheck_reasons(mine_rows.get(tid), aiprov_llm_of((llm.get(tid) or {}).get("annotation")))

    with st.expander("📊 Progress" + (" & agreement with the LLM" if llm else ""), expanded=False):
        aiprov_summary(items, llm, reviews, annotator)

    # ---- filters
    sb.markdown("### Filters")
    f_tid = sb.text_input("🔎 Search thread ID", key="ap_f_tid", placeholder="e.g. 123456789",
                          help="Shows threads whose ID contains this text; several IDs can be "
                               "separated by commas or spaces.").strip()
    f_tids = [t for t in re.split(r"[,\s]+", f_tid) if t]
    f_rev = sb.radio("Labelled", ["All", "Not labelled by me", "Labelled by me", "🔁 To recheck (old labels)"],
                     key="ap_f_rev", help="To recheck: labels you saved before the new format (no AI role), "
                                          "or whose LLM label has changed since. Saving the thread again clears it.")
    llm_statuses = sorted({(aiprov_llm_of(r.get("annotation")) or {}).get("status") or "—" for r in llm.values()})
    f_yes = sb.radio("LLM says", ["All", "Yes", "No"], horizontal=True, key="ap_f_yes")
    f_llm = sb.multiselect("LLM status", ["(no LLM annotation)"] + llm_statuses,
                           key="ap_f_llm") if llm else []
    llm_roles = sorted({aiprov_role_of(aiprov_llm_of(r.get("annotation"))) or "—" for r in llm.values()})
    f_role = sb.multiselect("LLM AI role", llm_roles, key="ap_f_role", help=AIPROV_ROLE_HELP) if llm else []
    f_kw = sb.checkbox("Only threads with an AI keyword in a comment", key="ap_f_kw")
    f_dis = sb.checkbox("Only where I disagree with the LLM", key="ap_f_dis") if llm else False

    def keep(it) -> bool:
        tid = str(it["thread_id"])
        if f_tids and not any(t in tid for t in f_tids):
            return False
        if f_rev == "Not labelled by me" and tid in mine:
            return False
        if f_rev == "Labelled by me" and tid not in mine:
            return False
        if f_rev.startswith("🔁") and not recheck_of(tid):
            return False
        if f_role and (aiprov_role_of(aiprov_llm_of((llm.get(tid) or {}).get("annotation"))) or "—") not in f_role:
            return False
        if f_yes != "All":
            p = aiprov_llm_of((llm.get(tid) or {}).get("annotation"))
            if p is None or aiprov_llm_yes(p) != (f_yes == "Yes"):
                return False
        if f_llm:
            p = aiprov_llm_of((llm.get(tid) or {}).get("annotation"))
            key = "(no LLM annotation)" if tid not in llm else ((p or {}).get("status") or "—")
            if key not in f_llm:
                return False
        if f_kw and not any(AIPROV_KEYWORDS.search(c.get("body") or "") for c in it.get("comments") or []):
            return False
        if f_dis and not (tid in mine and mine[tid].get("agrees_with_llm_exists") is False):
            return False
        return True

    shown = [n for n, it in enumerate(items) if keep(it)]
    sb.progress(len(mine.keys() & {str(it["thread_id"]) for it in items}) / len(items),
                text=f"You labelled {len(mine.keys() & {str(it['thread_id']) for it in items})} / {len(items)}")
    if not shown:
        st.warning("No thread matches the filters.")
        return

    def label(n: int) -> str:
        it = items[n]
        tid = str(it["thread_id"])
        mark = ("🔁 " if recheck_of(tid) else "✅ ") if tid in mine else ""
        p = aiprov_llm_of((llm.get(tid) or {}).get("annotation"))
        llm_txt = (f" · 🤖 {'yes' if aiprov_llm_yes(p) else 'no'} · {p['status'] or '—'}"
                   + (f" · role {aiprov_role_of(p)}" if aiprov_role_of(p) else "")) if p else ""
        return f"{mark}#{n + 1} · {it.get('repo')} PR {it.get('pr_number')}{llm_txt}"

    if st.session_state.get("ap_sel") not in shown:
        st.session_state.ap_sel = shown[0]

    def go(delta: int) -> None:
        pos = shown.index(st.session_state.ap_sel) if st.session_state.ap_sel in shown else 0
        st.session_state.ap_sel = shown[max(0, min(len(shown) - 1, pos + delta))]

    nav = st.columns([1, 6, 1])
    nav[0].button("◀ Prev", on_click=go, args=(-1,), use_container_width=True, key="ap_prev")
    nav[1].selectbox(f"Thread ({len(shown)} shown)", shown, format_func=label, key="ap_sel",
                     label_visibility="collapsed")
    nav[2].button("Next ▶", on_click=go, args=(1,), use_container_width=True, key="ap_next")

    it = items[st.session_state.ap_sel]
    tid = str(it["thread_id"])
    comments = sorted(it.get("comments") or [], key=lambda c: c.get("created_at") or "")
    cid_n = {str(c.get("comment_id")): n for n, c in enumerate(comments, 1)}
    llm_rec = llm.get(tid)
    prov = aiprov_llm_of((llm_rec or {}).get("annotation"))
    saved = mine.get(tid) or {}
    ev_opts = list(dict.fromkeys(list(cid_n) + (prov["evidence"] if prov else []) + list(saved.get("evidence") or [])))

    # ---- form state (per thread)
    k_ex, k_ty, k_ev, k_no, k_ro = (f"ap_exists_{tid}", f"ap_type_{tid}", f"ap_ev_{tid}", f"ap_notes_{tid}",
                                    f"ap_role_{tid}")
    if k_ex not in st.session_state:
        st.session_state[k_ex] = saved.get("ai_provenance_exists")
        st.session_state[k_ro] = saved.get("ai_role")
        st.session_state[k_ty] = saved.get("ai_provenance_type")
        st.session_state[k_ev] = [e for e in saved.get("evidence") or [] if e in ev_opts]
        st.session_state[k_no] = saved.get("notes") or ""

    left, right = st.columns([3, 2], gap="large")
    with left:
        pr_url = f"https://github.com/{it.get('repo')}/pull/{it.get('pr_number')}"
        st.markdown(f"### [{it.get('repo')} PR #{it.get('pr_number')}]({pr_url})")
        st.caption(f"thread {tid} · PR {it.get('pr_status') or it.get('pr_state')} · author "
                   f"**{it.get('pr_author')}** · {len(comments)} comments")
        with st.expander("PR description"):
            st.html(f'<div style="white-space:pre-wrap;font-size:14px">'
                    f'{_aiprov_highlight(it.get("pr_description") or "")}</div>')
        first = comments[0] if comments else {}
        hunk = it.get("diff_hunk") or first.get("diff_hunk")
        if hunk:
            path, line = it.get("path") or first.get("path"), first.get("line")
            st.caption(f"`{path}`" + (f" line {line}" if line else ""))
            st.html(render_diff_hunk(hunk))
        llm_ev = set(prov["evidence"]) if prov else set()
        human_ev = set(st.session_state.get(k_ev) or [])
        if comments:
            st.html("".join(aiprov_comment_html(c, n, llm_ev, human_ev) for n, c in enumerate(comments, 1)))
        else:
            st.info("No comment text for this thread. Open the PR or the LLM's evidence comments on GitHub (links on the right).")
        commits = it.get("commits_after_thread") or []
        if commits:
            with st.expander(f"Commits after the thread ({len(commits)})"):
                for c in commits:
                    st.html(f'<div style="font-size:13px;margin:4px 0"><a href="{html.escape(c.get("url") or "#")}" '
                            f'target="_blank"><code>{html.escape((c.get("sha") or "")[:8])}</code></a> · '
                            f'{html.escape(str(c.get("author") or ""))} · {html.escape((c.get("date") or "")[:10])}'
                            f'<div style="white-space:pre-wrap">{_aiprov_highlight(c.get("message") or "")}</div></div>')
        with st.expander("Raw thread JSON"):
            st.json(it, expanded=False)

    with right:
        if llm_rec is not None:
            aiprov_llm_panel(llm_rec, prov, cid_n, it.get("repo"), it.get("pr_number"))
            st.divider()
        st.markdown("#### ✏️ Your label")
        reasons = recheck_of(tid)
        if reasons:
            old_llm = mine_rows[tid].get("llm_ai_provenance") or {}
            old_txt = (f"{'yes' if aiprov_llm_yes(old_llm) else 'no'} · `{old_llm.get('status') or '—'}` · evidence "
                       f"{', '.join(old_llm.get('evidence') or []) or '—'}") if old_llm else "—"
            st.warning("🔁 **Recheck this label**: " + "; ".join(reasons) + ".  \n"
                       f"Your old label (prefilled below): **{saved.get('ai_provenance_exists')}**"
                       + (f" · `{saved.get('ai_provenance_type')}`" if saved.get("ai_provenance_type") else "")
                       + f"  \nLLM label you checked then: {old_txt}")
        if not annotator:
            st.info("👈 Enter your name in the sidebar to label.")
            return
        st.radio("Does AI provenance exist in this thread?", AIPROV_EXISTS, key=k_ex, horizontal=True, index=None,
                 help="Yes = the thread shows that AI was used to produce (part of) the contribution: "
                      "the contributor says so, a reviewer alleges it, or the two conflict.")
        exists = st.session_state[k_ex]
        types = [t for t in FA_VOCAB["ai_provenance"] if aiprov_llm_exists(t)]
        for t in [st.session_state.get(k_ty), *(s for s in llm_statuses if s != "—")]:
            if t and aiprov_llm_exists(t) and t not in types:
                types.append(t)
        if exists == "Yes":
            st.selectbox("Which type?", types, key=k_ty, index=None, accept_new_options=True,
                         placeholder="Pick or type a new type",
                         help="contributor_reports_ai_use: the PR author says they used AI · "
                              "reviewer_alleges_ai_use: a reviewer says/suspects the code is AI-made · "
                              "conflicting_reports: they disagree")
        st.radio("Role of AI in this thread", AIPROV_ROLES, key=k_ro, horizontal=True, index=None,
                 help=AIPROV_ROLE_HELP)
        def ev_label(e):
            if e not in cid_n:
                return f"{e} (LLM evidence)" if prov and e in prov["evidence"] else e
            return f"c{cid_n[e]} · " + next((str(c.get('author')) for c in comments if str(c.get('comment_id')) == e), '')
        st.multiselect("Evidence comments", ev_opts, key=k_ev, format_func=ev_label)
        st.text_area("Notes", key=k_no, height=90)

        if prov:
            llm_yes = aiprov_llm_yes(prov)
            if exists in ("Yes", "No"):
                ok = (exists == "Yes") == llm_yes
                st.caption(("✅ Matches" if ok else "⚠️ Differs from") + f" the LLM (`{prov['status'] or '—'}`).")
            role_now, llm_role = st.session_state.get(k_ro), aiprov_role_of(prov)
            if role_now and llm_role:
                st.caption(("✅ AI role matches" if role_now == llm_role else "⚠️ AI role differs from")
                           + f" the LLM (`{llm_role}`).")

        def save(advance: bool) -> None:
            ex = st.session_state[k_ex]
            if not ex:
                st.session_state.ap_msg = ("error", "Answer 'Does AI provenance exist?' first.")
                return
            ty = st.session_state.get(k_ty) if ex == "Yes" else None
            if ex == "Yes" and not ty:
                st.session_state.ap_msg = ("error", "Pick the AI-provenance type.")
                return
            ro = st.session_state.get(k_ro)
            if not ro:
                st.session_state.ap_msg = ("error", "Pick the role of AI in this thread.")
                return
            agree_ex = agree_ty = agree_ro = None
            if prov and ex in ("Yes", "No"):
                agree_ex = (ex == "Yes") == aiprov_llm_yes(prov)
                agree_ty = agree_ex and (ex == "No" or ty == prov["status"])
            if prov and aiprov_role_of(prov):
                agree_ro = ro == aiprov_role_of(prov)
            prev = mine_rows.get(tid)
            upsert_aiprov_review({
                "thread_id": it["thread_id"], "repo": it.get("repo"), "pr_number": it.get("pr_number"),
                "llm_ai_provenance": prov,
                "human_review": {"annotator": annotator, "ai_provenance_exists": ex,
                                 "ai_provenance_type": ty, "ai_role": ro, "evidence": list(st.session_state[k_ev]),
                                 "agrees_with_llm_exists": agree_ex, "agrees_with_llm_type": agree_ty,
                                 "agrees_with_llm_role": agree_ro,
                                 "notes": st.session_state[k_no].strip(), "annotated_at": _now()},
                # The label this one replaces (e.g. made on the old prov format), kept for reference.
                **({"previous_review": {k: v for k, v in prev.items() if k != "previous_review"}}
                   if prev and aiprov_recheck_reasons(prev, prov) else
                   {"previous_review": prev["previous_review"]} if prev and prev.get("previous_review") else {})})
            st.session_state.ap_msg = ("success", f"Saved thread {tid}.")
            if advance:
                go(1)

        def accept_llm() -> None:
            yes = aiprov_llm_yes(prov)
            st.session_state[k_ex] = "Yes" if yes else "No"
            st.session_state[k_ty] = prov["status"] if yes else None
            if aiprov_role_of(prov) in AIPROV_ROLES:
                st.session_state[k_ro] = aiprov_role_of(prov)
            if not st.session_state.get(k_ev):
                st.session_state[k_ev] = list(prov["evidence"])
            save(True)

        if prov:
            st.button("✅ LLM is right → save & next", on_click=accept_llm, use_container_width=True,
                      key=f"ap_accept_{tid}", help="Saves the LLM's yes/no, type, AI role and evidence as your label.")
        b1, b2 = st.columns(2)
        b1.button("💾 Save", on_click=save, args=(False,), use_container_width=True, key=f"ap_save_{tid}")
        b2.button("💾 Save & next", on_click=save, args=(True,), type="primary", use_container_width=True,
                  key=f"ap_savenext_{tid}")
        msg = st.session_state.pop("ap_msg", None)
        if msg:
            getattr(st, msg[0])(msg[1])
        if saved:
            st.caption(f"Last saved {saved.get('annotated_at', '')[:16].replace('T', ' ')}: "
                       f"{saved.get('ai_provenance_exists')}"
                       + (f" · `{saved.get('ai_provenance_type')}`" if saved.get("ai_provenance_type") else "")
                       + (f" · role `{saved.get('ai_role')}`" if saved.get("ai_role") else ""))
        others = [r["human_review"] for r in reviews if str(r.get("thread_id")) == tid
                  and r["human_review"].get("annotator") != annotator]
        if others:
            with st.expander(f"Other annotators ({len(others)})"):
                for h in others:
                    st.markdown(f"**{h['annotator']}**: {h.get('ai_provenance_exists')}"
                                + (f" · `{h.get('ai_provenance_type')}`" if h.get("ai_provenance_type") else "")
                                + (f" · role `{h.get('ai_role')}`" if h.get("ai_role") else "")
                                + (f"  \n_{literal_md(h['notes'])}_" if h.get("notes") else ""))



# ------------------------------------------------------------------- sidebar

st.sidebar.title("🔎 Gap Annotator")
annotator = st.sidebar.text_input("Your name", key="annotator").strip()

source = st.sidebar.radio("Input data", ["Server file", "Upload JSONL"], horizontal=True)
if source == "Upload JSONL":
    up = st.sidebar.file_uploader("JSONL file", type=["jsonl", "json", "txt"])
    records = LazyRecords(upload_to_file(up.getvalue())) if up else []
    if up and st.sidebar.button("Use as server input file for the team"):
        INPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        INPUT_PATH.write_bytes(up.getvalue())
        st.sidebar.success(f"Saved to {INPUT_PATH}")
else:
    records = LazyRecords(INPUT_PATH) if INPUT_PATH.exists() else []
    st.sidebar.caption(f"`{INPUT_PATH}`")

if not records:
    st.info("No input records yet. Upload a JSONL file in the sidebar, or place one at "
            f"`{INPUT_PATH}` on the server.")
    st.stop()

# ------------------------------------------------- live taxonomy (all reviewers)

@st.fragment(run_every="5s")
def taxonomy_panel() -> None:
    """Re-reads the shared taxonomy every few seconds, so categories added by
    anyone on the team show up here without a page reload."""
    nodes = sort_tree(load_taxonomy())
    counts = usage_counts(load_annotations() + load_flow_reviews())
    new = [n for n in nodes if n.get("created_by") != "base"]

    st.subheader("🗂️ Gap category taxonomy (live)")
    st.caption(f"{len(nodes)} categories · {len(new)} added by the team · "
               f"numbers = reviews using the category (incl. its sub-categories) · "
               f"refreshes every 5 s")

    t_tree, t_graph, t_new = st.tabs(["🌳 Tree", "🕸️ Graph", f"🆕 Team-added ({len(new)})"])

    with t_tree:
        lines = []
        for n in nodes:
            depth = n["id"].count(SEP)
            name = n["id"].split(SEP)[-1]
            badge = "" if n.get("created_by") == "base" else f" 🆕 _by {n['created_by']}_"
            desc = f" — {n['description']}" if n.get("description") else ""
            lines.append(f"{'    ' * depth}- **{name}** `{counts.get(n['id'], 0)}`{badge}{desc}")
            if n.get("examples"):
                lines.append(f"{'    ' * (depth + 1)}- _e.g. {n['examples']}_")
        st.markdown("\n".join(lines))

    with t_graph:
        dot = ['digraph G { rankdir=LR; node [shape=box, style="rounded,filled", '
               'fontname="Helvetica", fontsize=11];', '"ROOT" [label="Gap categories", fillcolor="#e5e7eb"];']
        for n in nodes:
            cid = n["id"]
            color = "#c7d2fe" if n.get("created_by") == "base" else "#bbf7d0"
            label = f"{cid.split(SEP)[-1]}\\n({counts.get(cid, 0)})"
            dot.append(f'"{cid}" [label="{label}", fillcolor="{color}"];')
            parent = cid.rsplit(SEP, 1)[0] if SEP in cid else "ROOT"
            dot.append(f'"{parent}" -> "{cid}";')
        dot.append("}")
        st.graphviz_chart("\n".join(dot), use_container_width=True)
        st.caption("🟦 base category · 🟩 added by the team")

    with t_new:
        if not new:
            st.caption("No team-added categories yet.")
        for n in sorted(new, key=lambda n: n["created_at"], reverse=True):
            used = counts.get(n["id"], 0)
            has_children = any(m["id"].startswith(n["id"] + SEP) for m in nodes)
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{pretty(n['id'])}** · by {n['created_by']} · "
                        f"{n['created_at'][:16].replace('T', ' ')} · used {used}×"
                        + (f"  \n{n['description']}" if n.get("description") else ""))
            if used == 0 and not has_children:
                if c2.button("🗑️", key=f"del_{n['id']}", help="Delete (only unused categories)"):
                    delete_category(n["id"])
                    st.rerun()


# Thread whose v2 fields were on screen in the previous run (None: other page or no thread).
st.session_state.fa_prev_screen = st.session_state.pop("fa_on_screen", None)
page = st.sidebar.radio("Page", ["📝 Annotate", "📝 Annotate_v2", "📈 Timeline", "🧬 AI provenance"],
                        horizontal=True)
if page == "🧬 AI provenance":
    aiprov_page(annotator, records)
    st.stop()
if page == "📈 Timeline":
    timeline_page(records)
    st.stop()
if page == "📝 Annotate_v2":
    flows_page(records, annotator)
    st.divider()
    taxonomy_panel()
    st.stop()

if not annotator:
    st.info("👈 Enter your name in the sidebar to start annotating.")
    st.stop()

annotations = load_annotations()
mine = {
    str(a["thread_id"]): a["human_review"]
    for a in annotations
    if a.get("human_review", {}).get("annotator") == annotator
}
starred = set(load_stars().get(annotator, []))
def _is_lead(name) -> bool:
    return str(name or "").strip().lower() == LEAD_ANNOTATOR.strip().lower()


lead_reviews = {} if _is_lead(annotator) else {
    str(a["thread_id"]): a["human_review"]
    for a in annotations if _is_lead(a.get("human_review", {}).get("annotator"))
}
reviewers_by_thread = {}
for a in annotations:
    reviewers_by_thread.setdefault(str(a.get("thread_id")), []).append(
        a.get("human_review", {}).get("annotator"))

POS, TIDS, QA = records.idx["positive"], records.idx["thread_id"], records.idx["has_qa"]
# Older index files may lack the newer columns; fall back to neutral values.
PROV = records.idx["ai_prov"]
NMIS = records.idx.get("n_mis") or [0] * len(records)
AOB = records.idx.get("ai_behalf") or ["(missing)"] * len(records)
AIONLY = records.idx.get("ai_only") or [False] * len(records)
HASMIS = records.idx.get("has_mis") or [n > 0 for n in NMIS]
TCAT = records.idx.get("thread_cat") or ["(missing)"] * len(records)
AOBGAP = records.idx.get("aob_gap_missing") or [False] * len(records)


# ------------------------------------------------------------- custom filter
# A filter is a group {"match": "all" | "any", "rules": [item, ...]} where each item
# is either a rule {"field", "op", "value"} or another group, so expressions nest:
# (A AND B) OR (C AND (D OR E)). Old flat filters are simply a single group.
# Every field comes from the index (or the team's reviews), so evaluating a
# filter never reads records from disk.

DATES, REPOS = records.idx["date"], records.idx["repo"]
human_votes = human_gap_votes(annotations)
n_reviewers = {t: len(set(v)) for t, v in reviewers_by_thread.items()}
NO_AI = {"unestablished", "(missing)", "contributor_reports_no_ai_use"}


def _human_gap(i: int) -> bool:
    v = human_votes.get(TIDS[i])
    return bool(v) and sum(v) * 2 >= len(v)  # majority, ties count as gap


CF_FIELDS = {  # key -> (label, kind, value getter)
    "gap": ("Gap (model: debt or gap category)", "bool", lambda i: POS[i] or "gap" in TCAT[i]),
    "debt": ("Comprehension debt (model)", "bool", lambda i: POS[i]),
    "has_qa": ("Has reviewer questions", "bool", lambda i: QA[i]),
    "has_mis": ("Has misunderstanding", "bool", lambda i: HASMIS[i]),
    "n_mis": ("Number of misunderstandings", "number", lambda i: NMIS[i]),
    "thread_cat": ("Thread category", "choice", lambda i: TCAT[i]),
    "ai_any": ("AI involvement (any AI signal)", "bool",
               lambda i: PROV[i] not in NO_AI or AOB[i] == "present" or AIONLY[i]),
    "ai_prov": ("AI provenance", "choice", lambda i: PROV[i]),
    "ai_behalf": ("AI on behalf", "choice", lambda i: AOB[i]),
    "ai_only": ("AI-only answers", "bool", lambda i: AIONLY[i]),
    "aob_gap": ("AI-on-behalf gap missing", "bool", lambda i: AOBGAP[i]),
    "repo": ("Repository", "choice", lambda i: REPOS[i]),
    "date": ("Thread date", "date", lambda i: DATES[i]),
    "starred": ("Starred by me", "bool", lambda i: TIDS[i] in starred),
    "mine": ("Reviewed by me", "bool", lambda i: TIDS[i] in mine),
    "n_reviewers": ("Number of team reviewers", "number", lambda i: n_reviewers.get(TIDS[i], 0)),
    "human_gap": ("Human reviews say gap (majority)", "bool", _human_gap),
    "tids": ("Thread ID (comma-separated list)", "ids", lambda i: str(TIDS[i])),
}
CF_OPS = {"bool": ["is true", "is false"], "choice": ["is any of", "is none of"],
          "number": ["=", "≥", "≤"], "date": ["on or after", "before"],
          "ids": ["is any of", "is none of"]}
CF_CHOICES = {"thread_cat": TCAT, "ai_prov": PROV, "ai_behalf": AOB, "repo": REPOS}


def _r(field, op="is true", value=None) -> dict:
    return {"field": field, "op": op, "value": value}


CF_PRESETS = {
    "🕳️ Gap threads": {"match": "all", "rules": [_r("gap")]},
    "🤖 AI involvement": {"match": "all", "rules": [_r("ai_any")]},
    "🕳️🤖 Gap + AI involvement": {"match": "all", "rules": [_r("gap"), _r("ai_any")]},
    "🕳️🤖 Gap + AI-only answers": {"match": "all", "rules": [_r("gap"), _r("ai_only")]},
    "🤔 Misunderstanding threads": {"match": "all", "rules": [_r("has_mis")]},
    "🤔🤖 Misunderstanding + AI involvement": {"match": "all", "rules": [_r("has_mis"), _r("ai_any")]},
    "🧑‍💻 Contributor reports AI use": {"match": "all", "rules": [
        _r("ai_prov", "is any of", ["contributor_reports_ai_use"])]},
    "⚠️ AI answered on behalf, gap missing": {"match": "all", "rules": [_r("aob_gap")]},
    "⚖️ Model gap, humans say no gap": {"match": "all", "rules": [
        _r("gap"), _r("n_reviewers", "≥", 1), _r("human_gap", "is false")]},
    "👥 Not reviewed by anyone yet": {"match": "all", "rules": [_r("n_reviewers", "=", 0)]},
    "⬜ Not reviewed by me": {"match": "all", "rules": [_r("mine", "is false")]},
    "✅ Reviewed by me": {"match": "all", "rules": [_r("mine")]},
    "⭐ My starred threads": {"match": "all", "rules": [_r("starred")]},
}


def cf_parse_ids(text) -> list:
    """Thread IDs from free text: split on commas / whitespace / semicolons; GitHub
    discussion links (…discussion_r<ID>) are reduced to their ID. Order kept, no duplicates."""
    out = []
    for tok in re.split(r"[,;\s]+", str(text or "")):
        m = re.search(r"discussion_r(\d+)", tok)
        tok = m.group(1) if m else tok.strip().strip("#")
        if tok and tok not in out:
            out.append(tok)
    return out


def cf_rule_test(rule: dict):
    """Predicate for one rule, or None if the rule is incomplete (then it is ignored)."""
    if rule.get("field") not in CF_FIELDS:
        return None
    _, kind, get = CF_FIELDS[rule["field"]]
    op, val = rule.get("op"), rule.get("value")
    if kind == "bool":
        want = op != "is false"
        return lambda i: bool(get(i)) == want
    if kind == "choice":
        vals = set(val or [])
        if not vals:
            return None
        neg = op == "is none of"
        return lambda i: (get(i) in vals) != neg
    if kind == "ids":
        ids = set(cf_parse_ids(val))
        if not ids:
            return None
        neg = op == "is none of"
        return lambda i: (get(i) in ids) != neg
    if kind == "number":
        n = val or 0
        return {"=": lambda i: get(i) == n, "≥": lambda i: get(i) >= n,
                "≤": lambda i: get(i) <= n}.get(op)
    if kind == "date" and val:  # stored dates are ISO strings; compare the day part
        if op == "before":
            return lambda i: get(i) is not None and get(i)[:10] < val
        return lambda i: get(i) is not None and get(i)[:10] >= val
    return None


def _cf_is_group(item: dict) -> bool:
    return "rules" in item


def cf_compile(flt: dict):
    """Predicate for a (possibly nested) group, or None if it holds no complete rule."""
    tests = [t for t in (cf_compile(it) if _cf_is_group(it) else cf_rule_test(it)
                         for it in flt.get("rules", [])) if t]
    if not tests:
        return None
    if flt.get("match") == "any":
        return lambda i: any(t(i) for t in tests)
    return lambda i: all(t(i) for t in tests)


def cf_describe(flt: dict, top: bool = True) -> str:
    """Readable form of a filter, e.g. `(Gap AND AI-only) OR Has misunderstanding`."""
    parts = []
    for it in flt.get("rules", []):
        if _cf_is_group(it):
            if cf_compile(it):
                parts.append(cf_describe(it, top=False))
        elif cf_rule_test(it):
            label, kind, _ = CF_FIELDS[it["field"]]
            if kind == "bool":
                parts.append(label if it["op"] == "is true" else f"NOT {label}")
            elif kind == "choice":
                parts.append(f"{label} {it['op']} [{', '.join(map(str, it['value']))}]")
            elif kind == "ids":
                ids = cf_parse_ids(it["value"])
                shown = ", ".join(ids[:5]) + (f", … +{len(ids) - 5}" if len(ids) > 5 else "")
                parts.append(f"Thread ID {it['op']} [{shown}]")
            else:
                parts.append(f"{label} {it['op']} {it['value']}")
    text = (" AND " if flt.get("match") != "any" else " OR ").join(parts)
    return text if top or len(parts) < 2 else f"({text})"


# The editor is a tree of uids. ss.cf_groups maps each group uid to its children's
# uids (a child is a group if it is itself a key of cf_groups, else a rule);
# ss.cf_root is the top group. A group's AND/OR is cf_m_<uid>. Each rule's widgets
# are cf_f_<uid> (field), cf_o_<uid> (operator), cf_v_<uid>_<kind> (value; per
# kind, since the widget type changes with the field).
ss = st.session_state
ss.setdefault("cf_next", 0)


def _cf_uid() -> int:
    u = ss.cf_next
    ss.cf_next += 1
    return u


if "cf_root" not in ss:
    ss.cf_root = _cf_uid()
    ss.cf_groups = {ss.cf_root: []}
    ss[f"cf_m_{ss.cf_root}"] = "All"
NONE_LOADED = "—"
SAVED = "💾 "


def _cf_value_to_widget(kind: str, value):
    if kind == "date":
        try:
            return datetime.fromisoformat(value).date()
        except (TypeError, ValueError):
            return datetime.now().date()
    if kind == "number":
        return value or 0
    if kind == "choice":
        return list(value or [])
    if kind == "ids":
        return value if isinstance(value, str) else ", ".join(map(str, value or []))
    return value


def _cf_build_group(flt: dict) -> int:
    g = _cf_uid()
    children = []
    for item in flt.get("rules", []):
        if _cf_is_group(item):
            children.append(_cf_build_group(item))
            continue
        if item.get("field") not in CF_FIELDS:
            continue
        u = _cf_uid()
        kind = CF_FIELDS[item["field"]][1]
        ss[f"cf_f_{u}"] = item["field"]
        ss[f"cf_o_{u}"] = item.get("op") if item.get("op") in CF_OPS[kind] else CF_OPS[kind][0]
        if kind != "bool":
            ss[f"cf_v_{u}_{kind}"] = _cf_value_to_widget(kind, item.get("value"))
        children.append(u)
    ss.cf_groups[g] = children
    ss[f"cf_m_{g}"] = "Any" if flt.get("match") == "any" else "All"
    return g


def cf_set(flt: dict) -> None:
    for k in [k for k in ss if str(k).startswith(("cf_f_", "cf_o_", "cf_v_", "cf_m_"))]:
        del ss[k]
    ss.cf_groups = {}
    ss.cf_root = _cf_build_group(flt)


def cf_current(g=None) -> dict:
    g = ss.cf_root if g is None else g
    items = []
    for u in ss.cf_groups.get(g, []):
        if u in ss.cf_groups:
            items.append(cf_current(u))
            continue
        field = ss.get(f"cf_f_{u}")
        if field not in CF_FIELDS:
            continue
        kind = CF_FIELDS[field][1]
        value = ss.get(f"cf_v_{u}_{kind}")
        if kind == "date" and value is not None:
            value = value.isoformat()
        items.append({"field": field, "op": ss.get(f"cf_o_{u}"),
                      "value": None if kind == "bool" else value})
    return {"match": "any" if ss.get(f"cf_m_{g}") == "Any" else "all", "rules": items}


# Load-menu label -> (author, name). Your own filters show bare, others' with "· by …".
saved_filters = load_all_saved_filters()
saved_labels = {
    SAVED + (name if who == annotator else f"{name} · by {who}"): (who, name)
    for who, name in sorted(saved_filters, key=lambda k: (k[0] != annotator, k[1].lower(), k[0]))
}


def cf_on_load() -> None:
    choice = ss.cf_load
    if choice == NONE_LOADED:
        return
    if choice in saved_labels:
        who, name = saved_labels[choice]
        cf_set(saved_filters[(who, name)])
        ss.cf_name = name  # saving keeps the name, but as your own copy if it isn't yours
    else:
        cf_set(CF_PRESETS[choice])


def cf_add(g: int) -> int:
    u = _cf_uid()
    ss[f"cf_f_{u}"] = "gap"
    ss.cf_groups[g] = ss.cf_groups[g] + [u]
    return u


def cf_add_group(g: int) -> None:
    """Add a nested ( … ) group to g, starting with one condition."""
    sub = _cf_uid()
    ss.cf_groups[sub] = []
    # Default the inner operator to the opposite of the parent's, which is
    # usually why you add a group: A AND (B OR C), A OR (B AND C).
    ss[f"cf_m_{sub}"] = "Any" if ss.get(f"cf_m_{g}") != "Any" else "All"
    ss.cf_groups[g] = ss.cf_groups[g] + [sub]
    cf_add(sub)


def cf_remove(u: int, parent: int) -> None:
    ss.cf_groups[parent] = [x for x in ss.cf_groups[parent] if x != u]
    stack = [u]
    while stack:  # forget a removed group's whole subtree
        x = stack.pop()
        stack.extend(ss.cf_groups.pop(x, []))


def cf_clear() -> None:
    cf_set({"rules": []})
    ss.cf_load = NONE_LOADED


def cf_save() -> None:
    name = ss.get("cf_name", "").strip()
    flt = cf_current()
    if not name:
        ss.cf_msg = ("error", "Give the filter a name.")
    elif not cf_compile(flt):
        ss.cf_msg = ("error", "Add at least one condition first.")
    else:
        store_saved_filter(annotator, name, flt)
        ss.cf_load = SAVED + name  # matches your own entry's label after the rerun
        ss.cf_msg = ("success", f"Saved filter “{name}”.")


def cf_delete() -> None:
    who, name = saved_labels[ss.cf_load]
    if who != annotator:
        return
    store_saved_filter(annotator, name, None)
    ss.cf_load = NONE_LOADED
    ss.cf_msg = ("success", f"Deleted filter “{name}”.")


def _cf_render_rule(u: int, parent: int) -> None:
    with st.container(border=True):
        field = st.selectbox("Field", list(CF_FIELDS), key=f"cf_f_{u}",
                             format_func=lambda k: CF_FIELDS[k][0], label_visibility="collapsed")
        kind = CF_FIELDS[field][1]
        okey, vkey = f"cf_o_{u}", f"cf_v_{u}_{kind}"
        if ss.get(okey) not in CF_OPS[kind]:
            ss[okey] = CF_OPS[kind][0]
        c_op, c_rm = st.columns([4, 1])
        c_op.selectbox("Operator", CF_OPS[kind], key=okey, label_visibility="collapsed")
        c_rm.button("✕", key=f"cf_rm_{u}", on_click=cf_remove, args=(u, parent),
                    help="Remove this condition")
        if kind == "choice":
            opts = sorted(set(CF_CHOICES[field]))
            ss[vkey] = [v for v in ss.get(vkey, []) if v in opts]
            st.multiselect("Values", opts, key=vkey, label_visibility="collapsed",
                           placeholder="Pick values…")
        elif kind == "number":
            ss.setdefault(vkey, 0)
            st.number_input("Value", min_value=0, step=1, key=vkey,
                            label_visibility="collapsed")
        elif kind == "date":
            ss.setdefault(vkey, datetime.now().date())
            st.date_input("Date", key=vkey, label_visibility="collapsed")
        elif kind == "ids":
            ss.setdefault(vkey, "")
            st.text_area("Thread IDs", key=vkey, label_visibility="collapsed", height=80,
                         placeholder="e.g. 681825717, 702334190, 715002311",
                         help="Comma-separated thread IDs (spaces, new lines and GitHub "
                              "discussion links work too). Press Ctrl+Enter or click away to apply.")
            ids = cf_parse_ids(ss[vkey])
            if ids:
                known = thread_row_lookup(records)
                missing = [t for t in ids if t not in known]
                st.caption(f"{len(ids) - len(missing):,} of {len(ids):,} ID(s) found"
                           + (f" · not in this file: {', '.join(missing[:5])}"
                              + (" …" if len(missing) > 5 else "") if missing else ""))


def cf_render_group(g: int, parent=None) -> None:
    """Draw group g: its AND/OR switch, its children (rules and nested groups), add buttons."""
    if parent is None:
        st.radio("Match", ["All", "Any"], key=f"cf_m_{g}", horizontal=True,
                 format_func=lambda m: "all (AND)" if m == "All" else "any (OR)")
    else:
        c_m, c_rm = st.columns([4, 1])
        c_m.radio("Group match", ["All", "Any"], key=f"cf_m_{g}", horizontal=True,
                  label_visibility="collapsed",
                  format_func=lambda m: "( all (AND)" if m == "All" else "( any (OR)")
        c_rm.button("✕", key=f"cf_rmg_{g}", on_click=cf_remove, args=(g, parent),
                    help="Remove this group and everything in it")
    joiner = "AND" if ss.get(f"cf_m_{g}") != "Any" else "OR"
    for n, u in enumerate(list(ss.cf_groups[g])):
        if n:
            st.caption(f"**{joiner}**")
        if u in ss.cf_groups:
            with st.container(border=True):
                cf_render_group(u, g)
        else:
            _cf_render_rule(u, g)
    b_add, b_grp = st.columns(2)
    b_add.button("➕ Condition", key=f"cf_add_{g}", on_click=cf_add, args=(g,),
                 use_container_width=True)
    b_grp.button("➕ ( Group )", key=f"cf_addg_{g}", on_click=cf_add_group, args=(g,),
                 use_container_width=True,
                 help="Add a bracketed sub-expression with its own AND/OR, "
                      "e.g. Gap AND (AI-only OR Has misunderstanding).")
    if parent is not None:
        st.caption(")")


with st.sidebar.expander("🧩 Filters & saved queries", expanded=True):
    load_options = [NONE_LOADED] + list(CF_PRESETS) + list(saved_labels)
    if ss.get("cf_load") not in load_options:
        ss.cf_load = NONE_LOADED
    st.selectbox("Load a query", load_options, key="cf_load", on_change=cf_on_load,
                 help="Built-in quick queries, plus filters saved by anyone on the team (💾). "
                      "Loading one replaces the conditions below; you can then edit them. "
                      "Saving someone else's filter stores your own copy.")
    cf_render_group(ss.cf_root)
    st.button("Clear all", on_click=cf_clear, use_container_width=True,
              disabled=not ss.cf_groups[ss.cf_root])
    cf_count = st.empty()

    c_name, c_save = st.columns([3, 1])
    c_name.text_input("Filter name", key="cf_name", label_visibility="collapsed",
                      placeholder="Name to save as…")
    c_save.button("💾", on_click=cf_save, use_container_width=True,
                  help="Save these conditions for later (saving under an existing name updates it).")
    if saved_labels.get(ss.cf_load, ("",))[0] == annotator:
        st.button(f"🗑️ Delete “{saved_labels[ss.cf_load][1]}”", on_click=cf_delete,
                  use_container_width=True)
    cf_msg = ss.pop("cf_msg", None)
    if cf_msg:
        getattr(st, cf_msg[0])(cf_msg[1])

cf_flt = cf_current()
cf_test = cf_compile(cf_flt)

visible = [i for i in range(len(records)) if cf_test(i)] if cf_test else list(range(len(records)))
cf_count.caption(f"**{len(visible):,}** of {len(records):,} thread(s) match"
                 + ("" if cf_test else " (no conditions: showing all)")
                 + (f"  \n`{cf_describe(cf_flt)}`" if cf_test else ""))

done = sum(1 for i in visible if TIDS[i] in mine)
st.sidebar.progress(done / len(visible) if visible else 0.0,
                    text=f"You: {done:,} / {len(visible):,} reviewed")
st.sidebar.caption(f"Team total: {len(annotations)} reviews saved")

# With a "Reviewed by me is false" condition a saved thread drops out of the list,
# so the next one slides into the current position by itself (see save()).
drops_reviewed = cf_flt["match"] == "all" and any(
    not _cf_is_group(r) and r["field"] == "mine" and r["op"] == "is false"
    for r in cf_flt["rules"])

if not visible:
    st.success("Nothing to show with this filter. 🎉")
    st.stop()

if "pos" not in st.session_state:
    st.session_state.pos = 0
st.session_state.pos = min(st.session_state.pos, len(visible) - 1)


def label_for(i: int) -> str:
    mark = "✅" if TIDS[i] in mine else "⬜"
    if TIDS[i] in starred:
        mark += "⭐"
    return (f"{mark} #{i + 1} · {records.meta('repo', i)} PR {records.meta('pr_number', i)} "
            f"· {TIDS[i]}")


# --- Find a thread: by thread ID, GitHub URL (…discussion_r<ID>) or row number (#N).
# Handled before "Jump to" is drawn so it can move st.session_state.pos.
ROW_OF = thread_row_lookup(records)


def resolve_query(q: str):
    """Return (row index, None) or (None, error message)."""
    q = q.strip()
    m = re.search(r"discussion_r(\d+)", q)
    if m:
        q = m.group(1)
    if q in ROW_OF:
        return ROW_OF[q], None
    num = q.lstrip("#").strip()
    if num.isdigit() and 1 <= int(num) <= len(records):
        return int(num) - 1, None
    return None, f"No thread with ID or row number `{q}`."


if "forced_row" not in st.session_state:
    st.session_state.forced_row = None
if st.session_state.pop("find_pending", False) and st.session_state.find.strip():
    row, err = resolve_query(st.session_state.find)
    if err:
        st.sidebar.error(err)
    else:
        visible_pos = {r: p for p, r in enumerate(visible)}
        if row in visible_pos:  # inside the current filter: normal navigation from there
            st.session_state.pos = visible_pos[row]
            st.session_state.forced_row = None
        else:  # filtered out: still open it, Prev/Next go back to the list
            st.session_state.forced_row = row

st.sidebar.text_input("🔍 Find thread", key="find", placeholder="Thread ID, GitHub link, or #row",
                      on_change=lambda: st.session_state.update(find_pending=True),
                      help="Exact thread ID (e.g. 681825717), its GitHub discussion link, "
                           "or the row number shown as #N in Jump to. Press Enter.")

# A selectbox with 100k+ options would freeze the browser, so "Jump to" only
# lists a window around the current position; "Find thread" reaches anything else.
JUMP_WINDOW = 100
lo = max(0, st.session_state.pos - JUMP_WINDOW)
hi = min(len(visible), st.session_state.pos + JUMP_WINDOW + 1)
st.sidebar.selectbox(
    "Jump to", range(lo, hi), format_func=lambda p: label_for(visible[p]), key="pos",
    on_change=lambda: st.session_state.update(forced_row=None))

CSV_FIELDS = ["thread_id", "repo_name", "pr_number", "annotated", "annotator", "gap_exists",
              "gap_categories", "gap_main_categories", "model_agreement", "notes", "annotated_at"]


def filtered_csv(rows: list, only_mine: bool) -> bytes:
    """CSV of the given thread rows: one line per human review, or one empty-review line
    for threads nobody (or, with only_mine, you) has annotated yet."""
    reviews = {}
    for a in annotations:
        hr = a.get("human_review") or {}
        if only_mine and hr.get("annotator") != annotator:
            continue
        reviews.setdefault(str(a.get("thread_id")), []).append(hr)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS)
    w.writeheader()
    for i in rows:
        base = {"thread_id": TIDS[i], "repo_name": REPOS[i],
                "pr_number": records.meta("pr_number", i)}
        hrs = reviews.get(TIDS[i])
        if not hrs:
            w.writerow({**base, "annotated": False})
            continue
        for hr in hrs:
            w.writerow({**base, "annotated": True,
                        "annotator": hr.get("annotator", ""),
                        "gap_exists": hr.get("gap_exists", ""),
                        "gap_categories": "; ".join(hr.get("gap_categories") or []),
                        "gap_main_categories": "; ".join(hr.get("gap_main_categories") or []),
                        "model_agreement": hr.get("model_agreement") or "",
                        "notes": hr.get("notes", ""),
                        "annotated_at": hr.get("annotated_at", "")})
    return buf.getvalue().encode("utf-8-sig")  # BOM so Excel reads UTF-8 correctly


with st.sidebar.expander("Download"):
    if OUTPUT_PATH.exists():
        st.download_button("annotations.jsonl", OUTPUT_PATH.read_bytes(),
                           file_name="annotations.jsonl", mime="application/jsonl")
    else:
        st.caption("No annotations saved yet.")

    st.markdown(f"**CSV for current filter** ({len(visible):,} threads)")
    csv_mine = st.checkbox("Only my annotations", key="csv_only_mine",
                           help="Off: every team member's review (one row each). "
                                "On: only yours. Threads without a review get one row "
                                "with the annotation columns empty.")
    # Building a CSV for 100k+ threads on every rerun would be slow, so it is
    # built on request and kept until the filter, the reviews or the option change.
    last_saved = max((a.get("human_review", {}).get("annotated_at", "") for a in annotations),
                     default="")
    csv_key = (cf_describe(cf_flt) if cf_test else "", len(visible), len(annotations),
               last_saved, csv_mine, annotator)
    if st.button("Prepare CSV", use_container_width=True):
        st.session_state.csv_export = (csv_key, filtered_csv(visible, csv_mine))
    prepared = st.session_state.get("csv_export")
    if prepared and prepared[0] == csv_key:
        st.download_button("⬇️ threads.csv", prepared[1], file_name="threads.csv",
                           mime="text/csv", use_container_width=True)
    elif prepared:
        st.caption("Filter or reviews changed: prepare the CSV again.")


def go(delta: int) -> None:
    st.session_state.forced_row = None
    st.session_state.pos = max(0, min(len(visible) - 1, st.session_state.pos + delta))


# ---------------------------------------------------------------------- main

forced = st.session_state.forced_row
idx = forced if forced is not None else visible[st.session_state.pos]
rec = records[idx]
if forced is not None:
    st.info(f"Showing searched thread #{idx + 1}. It is not in your current sidebar filter "
            f"so Prev / Next return to the filtered list.")
tid = str(rec.get("thread_id"))
ann = norm_annotation(rec)

nav1, nav2, navs, nav3 = st.columns([1, 6, 1, 1])
is_starred = tid in starred
navs.button("⭐ Starred" if is_starred else "☆ Star", on_click=toggle_star, args=(annotator, tid),
            use_container_width=True, type="primary" if is_starred else "secondary",
            help="Add this thread to / remove it from your starred list "
                 "(sidebar → Filters → Load a query → ⭐ My starred threads).")
nav1.button("◀ Prev", on_click=go, args=(-1,), use_container_width=True,
            disabled=st.session_state.pos == 0)
nav3.button("Next ▶", on_click=go, args=(1,), use_container_width=True,
            disabled=st.session_state.pos >= len(visible) - 1)
nav2.markdown(
    f"### {rec.get('repo', '')} · PR #{rec.get('pr_number', '')} "
    f"<span style='font-size:0.6em;color:gray'>(#{idx + 1}"
    + ("" if forced is not None else f" · {st.session_state.pos + 1} of {len(visible):,} in list")
    + ")</span>",
    unsafe_allow_html=True)

meta = st.columns(5)
meta[0].markdown(f"**Thread** [{tid}]({rec['html_url']})" if rec.get("html_url") else f"**Thread** `{tid}`")
meta[1].markdown(f"**Author** `{rec.get('pr_author', '')}`")
meta[2].markdown(f"**File** `{rec.get('path', '')}`")
if rec.get("comment_count") is not None:
    meta[3].markdown(f"**Comments** `{rec['comment_count']}`")
if rec.get("html_url"):
    meta[4].markdown(f"[Open on GitHub ↗]({rec['html_url']})")
if rec.get("pr_description"):
    with st.expander("📄 PR description"):
        st.markdown(literal_md(rec["pr_description"]))

others = [a for a in reviewers_by_thread.get(tid, []) if a != annotator]
if others:
    st.caption("Also reviewed by: " + ", ".join(sorted(set(others))))

left, right = st.columns([3, 2], gap="large")

with left:
    t_read, t_tree, t_raw = st.tabs(["📖 Readable", "🌳 JSON tree", "{ } Raw"])

    with t_read:
        prov = ann["ai_provenance"]
        prov = prov.get("status") if isinstance(prov, dict) else prov
        bits = [f"questions: `{ann['has_qa']}` ({len(ann['questions'])} Q&A pair(s), "
                f"{len(ann['unanswered'])} unanswered)",
                f"comprehension debt: `{ann['debt']}`",
                f"has misunderstanding: `{ann['has_misunderstanding']}`",
                f"thread category: `{ann['thread_category']}`",
                f"gaps: {len(ann['gaps'])}", f"misunderstandings: {len(ann['misunderstandings'])}",
                f"positive indicators: {len(ann['positives'])}"]
        if ann["debt_types"]:
            bits.append("debt types: " + ", ".join(f"`{t}`" for t in ann["debt_types"]))
        bits += [f"evidence tier: `{ann['evidence_tier']}`", f"AI provenance: `{prov}`",
                 f"AI on behalf: `{ai_on_behalf_status(ann)}`"]
        if ai_only_answers(ann):
            bits.append("🤖 **AI-only answers**")
        if ann["aob_gap_missing"]:
            bits.append("⚠️ **AI-on-behalf gap missing**")
        st.markdown("**Model says** — " + " · ".join(bits))
        if not ann["has_qa"]:
            st.caption("🚫 The model found no reviewer questions in this thread.")

        # GitHub-style review thread: file header, diff hunk, then the comments.
        with st.container(border=True):
            st.markdown(f"**`{rec.get('path', '')}`**")
            if rec.get("diff_hunk"):
                st.html(render_diff_hunk(rec["diff_hunk"]))
            comments = thread_comments(rec, ann)
            st.caption(f"{len(comments)} comment(s) in this thread")
            for c in comments:
                with st.container(border=True):
                    badges = [f":blue-badge[{ROLE_LABELS.get(c['role'], c['role'] or '?')}]"]
                    if c["is_question"]:
                        qid = ", ".join(q.get("pair_id") for q in c["question_meta"] if q.get("pair_id"))
                        badges.append(":red-badge[❓ unanswered question]" if c["unanswered"]
                                      else f":violet-badge[❓ question{' ' + qid if qid else ''}]")
                    badges += [f":green-badge[↩ answer to {a}]" for a in dict.fromkeys(c["answers"])]
                    badges += [f":orange-badge[🧾 evidence {g}]" for g in c["evidence_for"]]
                    badges += [f":red-badge[🤔 misunderstanding {m}]" for m in c["misunderstanding_for"]]
                    badges += [f":blue-badge[👍 positive {p}]" for p in c["positive_for"]]
                    badges += [f":gray-badge[{f}]" for f in c["ai_flags"]]
                    link = f" · [{c['id']}]({c['url']})" if c.get("url") else ""
                    st.markdown(f"**{c['author']}** on {c['created_at'][:10]}{link} &nbsp; "
                                + " ".join(badges))
                    st.markdown(literal_md(c["body"]))
                    for q in c["question_meta"]:
                        facts = [(k, q.get(k)) for k in ("answer_type", "response_status",
                                                         "answer_correctness", "comprehension_signal")
                                 if q.get(k) is not None]
                        facts.append(("linked gaps", ", ".join(q.get("linked_gap_ids") or []) or "—"))
                        if "linked_misunderstanding_ids" in q:
                            facts.append(("linked misunderstandings",
                                          ", ".join(q.get("linked_misunderstanding_ids") or []) or "—"))
                        if "linked_positive_ids" in q:
                            facts.append(("linked positives",
                                          ", ".join(q.get("linked_positive_ids") or []) or "—"))
                        if "answered_only_by_ai_on_behalf" in q:
                            facts.append(("answered only by AI on behalf",
                                          q.get("answered_only_by_ai_on_behalf")))
                        st.caption(" · ".join(f"{k.replace('_', ' ')}: `{v}`" for k, v in facts)
                                   + (f" · note: {q['note']}" if q.get("note") else ""))

        # Tint the model-gap cards green (Streamlit adds class st-key-<key> to keyed containers).
        st.html("""<style>
            div[class*="st-key-gapcard_"] {
                background: rgba(46,160,67,0.10);
                border: 1px solid rgba(46,160,67,0.55) !important;
                border-left: 5px solid rgb(46,160,67) !important;
                border-radius: 8px;
            }
            .gap-facts {
                display: grid; grid-template-columns: max-content 1fr; gap: 6px 12px;
                margin-top: 4px; padding: 10px 12px; border-radius: 6px;
                background: rgba(46,160,67,0.14); font-size: 0.95rem;
            }
            div[class*="st-key-miscard_"] {
                background: rgba(220,38,38,0.08);
                border: 1px solid rgba(220,38,38,0.50) !important;
                border-left: 5px solid rgb(220,38,38) !important;
                border-radius: 8px;
            }
            div[class*="st-key-aicard_"] {
                background: rgba(100,116,139,0.10);
                border: 1px solid rgba(100,116,139,0.50) !important;
                border-left: 5px solid rgb(100,116,139) !important;
                border-radius: 8px;
            }
            div[class*="st-key-miscard_"] .gap-facts { background: rgba(220,38,38,0.12); }
            div[class*="st-key-aicard_"] .gap-facts { background: rgba(100,116,139,0.14); }
            .gap-facts .k { font-weight: 600; opacity: 0.8; }
            .gap-facts code { font-size: 0.9rem; padding: 1px 6px; border-radius: 4px;
                              background: rgba(128,128,128,0.18); }
        </style>""")
        for n, g in enumerate(ann.get("gaps", [])):
            with st.container(border=True, key=f"gapcard_{tid}_{n}"):
                types = " ".join(f":orange-badge[{t}]" for t in g.get("types") or [])
                if g.get("new_type_name"):
                    types += f" :green-badge[new: {g['new_type_name']}]"
                st.markdown(f"**🕳️ Model gap {g.get('gap_id')}** {types} — subject "
                            f"`{g.get('subject_actor_id')}` · basis `{g.get('evidence_basis')}`")
                st.markdown(literal_md(g.get("gap_description", "")))
                ev_refs = ", ".join(
                    f"<b>{html.escape(str(ev.get('author')))}</b> "
                    f"<code>{html.escape(str(ev.get('comment_id')))}</code>"
                    for ev in g.get("evidence", [])) or "—"
                st.html(
                    '<div class="gap-facts">'
                    '<span class="k">Understanding at end</span>'
                    f"<span><code>{html.escape(str(g.get('understanding_at_end')))}</code></span>"
                    '<span class="k">🧾 Evidence</span>'
                    f"<span>{ev_refs} <i style='opacity:0.7'>(tagged in the thread above)</i></span>"
                    "</div>")
        if not ann.get("gaps"):
            st.caption("Model reported no gaps.")

        def ev_html(evidence) -> str:
            return ", ".join(
                (f"<b>{html.escape(str(ev.get('author')))}</b> " if ev.get("author") else "")
                + f"<code>{html.escape(str(ev.get('comment_id')))}</code>"
                for ev in evidence_items(evidence)) or "—"

        def facts_html(pairs) -> str:
            return ('<div class="gap-facts">' + "".join(
                f'<span class="k">{html.escape(k)}</span><span>{v}</span>' for k, v in pairs)
                + "</div>")

        # Misunderstandings (new format). Schema is open: show the usual fields,
        # everything else under Details.
        for n, m in enumerate(ann["misunderstandings"]):
            with st.container(border=True, key=f"miscard_{tid}_{n}"):
                if not isinstance(m, dict):
                    st.markdown(f"**🤔 Misunderstanding** — {literal_md(str(m))}")
                    continue
                mid = item_id(m, n, MIS_ID_KEYS, "M")
                types = " ".join(f":red-badge[{t}]" for t in (m.get("types") or [m.get("type")]) if t)
                subj = f" — subject `{m['subject_actor_id']}`" if m.get("subject_actor_id") else ""
                basis = f" · basis `{m['evidence_basis']}`" if m.get("evidence_basis") else ""
                st.markdown(f"**🤔 Misunderstanding {mid}** {types}{subj}{basis}")
                desc = next((m[k] for k in MIS_DESC_KEYS if m.get(k)), "")
                if desc:
                    st.markdown(literal_md(desc))
                shown = set(MIS_ID_KEYS + MIS_DESC_KEYS) | {"types", "type", "subject_actor_id",
                                                            "evidence_basis", "evidence"}
                pairs = [(k.replace("_", " ").capitalize(),
                          f"<code>{html.escape(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v))}</code>")
                         for k, v in m.items() if k not in shown and not isinstance(v, (dict, list))]
                pairs.append(("🧾 Evidence", ev_html(m.get("evidence"))
                              + " <i style='opacity:0.7'>(tagged in the thread above)</i>"))
                st.html(facts_html(pairs))
                rest = {k: v for k, v in m.items() if k not in shown and isinstance(v, (dict, list))}
                if rest:
                    with st.expander("Details"):
                        st.json(rest, expanded=1)

        # AI on behalf / AI provenance (new format).
        aob = ann["ai_on_behalf"]
        prov_obj = ann["ai_provenance"] if isinstance(ann["ai_provenance"], dict) else None
        if aob or prov_obj:
            with st.container(border=True, key=f"aicard_{tid}"):
                st.markdown("**🤖 AI involvement**")
                pairs = []
                if aob:
                    pairs.append(("AI on behalf", f"<code>{html.escape(ai_on_behalf_status(ann))}</code>"))
                    if "contributor_only_ai_answers" in aob:
                        pairs.append(("Contributor only AI answers",
                                      f"<code>{html.escape(str(aob.get('contributor_only_ai_answers')))}</code>"))
                    ai_pairs = [q.get("pair_id") or "?" for q in ann["questions"]
                                if isinstance(q, dict) and _as_bool(q.get("answered_only_by_ai_on_behalf"))]
                    if ai_pairs:
                        pairs.append(("Answered only by AI", ", ".join(html.escape(str(p)) for p in ai_pairs)))
                    pairs.append(("🧾 AI-on-behalf evidence", ev_html(aob.get("evidence"))))
                if prov_obj:
                    pairs.append(("AI provenance", f"<code>{html.escape(ai_provenance_status(rec))}</code>"))
                    pairs.append(("🧾 Provenance evidence", ev_html(prov_obj.get("evidence"))))
                st.html(facts_html(pairs))
                extra = {k: v for k, v in (aob or {}).items()
                         if k not in ("status", "evidence", "contributor_only_ai_answers")}
                if extra:
                    with st.expander("Details"):
                        st.json(extra, expanded=1)

        # Positive comprehension indicators (new format). Their schema is open, so
        # show the usual fields when present and everything else as JSON.
        for n, p in enumerate(ann["positives"]):
            with st.container(border=True, key=f"poscard_{tid}_{n}"):
                if not isinstance(p, dict):
                    st.markdown(f"**👍 Positive indicator** — {literal_md(str(p))}")
                    continue
                pid = p.get("positive_id") or p.get("indicator_id") or p.get("id") or f"P{n + 1}"
                types = " ".join(f":blue-badge[{t}]" for t in (p.get("types") or [p.get("type")]) if t)
                types += " ".join(f" :blue-badge[{k}: {p[k]}]" for k in ("kind", "depth") if p.get(k))
                subj = f" — subject `{p['subject_actor_id']}`" if p.get("subject_actor_id") else ""
                st.markdown(f"**👍 Positive indicator {pid}** {types}{subj}")
                desc = p.get("description") or p.get("indicator_description") or p.get("positive_description")
                if desc:
                    st.markdown(literal_md(desc))
                if p.get("evidence"):
                    st.html(facts_html([("🧾 Evidence", ev_html(p["evidence"])
                                         + " <i style='opacity:0.7'>(tagged in the thread above)</i>")]))
                shown = {"positive_id", "indicator_id", "id", "types", "type", "description",
                         "indicator_description", "positive_description", "kind", "depth",
                         "subject_actor_id", "evidence"}
                rest = {k: v for k, v in p.items() if k not in shown}
                if rest:
                    with st.expander("Details"):
                        st.json(rest, expanded=1)

    with t_tree:
        depth = st.slider("Expand depth", 1, 6, 2, key="tree_depth")
        st.json(rec, expanded=depth)

    with t_raw:
        raw_json_view(rec, f"v1_{tid}")

with right:
    prev = mine.get(tid, {})
    if prev:
        st.success(f"You reviewed this on {prev.get('annotated_at', '')[:16].replace('T', ' ')} UTC. "
                   "Saving again updates it.")

    st.subheader("Your review")
    taxonomy = sort_tree(load_taxonomy())
    cat_ids = [n["id"] for n in taxonomy]

    gap_options = ["True", "False"]
    gap_default = None if "gap_exists" not in prev else gap_options.index(str(prev["gap_exists"]))
    gap_exists = st.radio("1 · Does a comprehension gap exist?", gap_options,
                          index=gap_default, horizontal=True, key=f"gap_{tid}")

    cats_key = f"cats_{tid}"
    if cats_key not in st.session_state:
        st.session_state[cats_key] = prev.get("gap_categories", [])
    # Drop anything a teammate deleted meanwhile, or the widget would error.
    st.session_state[cats_key] = [c for c in st.session_state[cats_key] if c in cat_ids]
    st.multiselect("2 · Gap category (main › sub › …)", cat_ids, key=cats_key,
                   format_func=pretty, placeholder="Pick one or more categories…",
                   help="Pick the most specific category that fits. Missing one? Add it below.")

    TOP = "➕ (new main category)"

    def on_add_category() -> None:
        name = st.session_state.get("new_cat_name", "").strip()
        if not name:
            st.session_state["_flash"] = ("error", "Give the new category a name.")
            return
        parent = st.session_state.get("new_cat_parent")
        parent = "" if parent == TOP else parent
        cid = add_category(parent, name, st.session_state.get("new_cat_desc", ""), annotator)
        if st.session_state.get("new_cat_tag", True) and cid not in st.session_state[cats_key]:
            st.session_state[cats_key] = st.session_state[cats_key] + [cid]
        st.session_state["_flash"] = ("success", f"Added category {pretty(cid)}.")

    with st.expander("➕ Add a category or sub-category"):
        with st.form("add_cat", clear_on_submit=True, border=False):
            st.selectbox("Put it under", [TOP] + cat_ids, key="new_cat_parent",
                         format_func=lambda c: c if c == TOP else pretty(c))
            st.text_input("Name", key="new_cat_name", placeholder="e.g. edge_case_missed")
            st.text_area("Description (what misunderstanding it captures)", key="new_cat_desc",
                         height=80)
            st.checkbox("Also tag this thread with it", value=True, key="new_cat_tag")
            st.form_submit_button("Add category", on_click=on_add_category)

    agree = st.radio("Do you agree with the model's annotation?",
                     ["Agree", "Partially", "Disagree"],
                     index=["Agree", "Partially", "Disagree"].index(prev["model_agreement"])
                     if prev.get("model_agreement") else None,
                     horizontal=True, key=f"agree_{tid}")

    notes = st.text_area("Notes", value=prev.get("notes", ""), height=140, key=f"notes_{tid}")

    def save(advance: bool) -> None:
        if st.session_state.get(f"gap_{tid}") is None:
            st.session_state["_flash"] = ("error", "Choose True or False for question 1 first.")
            return
        cats = list(st.session_state.get(cats_key, []))
        review = {
            "annotator": annotator,
            "gap_exists": st.session_state[f"gap_{tid}"] == "True",
            "gap_categories": cats,
            "gap_main_categories": sorted({c.split(SEP)[0] for c in cats}),
            "model_agreement": st.session_state.get(f"agree_{tid}"),
            "notes": st.session_state.get(f"notes_{tid}", ""),
            "annotated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        upsert_annotation({**rec, "human_review": review})
        st.session_state["_flash"] = ("success", f"Saved thread {tid}.")
        if advance and not drops_reviewed:
            go(1)

    b1, b2 = st.columns(2)
    b1.button("💾 Save", on_click=save, args=(False,), use_container_width=True)
    b2.button("💾 Save & next ▶", on_click=save, args=(True,), type="primary",
              use_container_width=True)

    flash = st.session_state.pop("_flash", None)
    if flash:
        getattr(st, flash[0])(flash[1])

    lead = lead_reviews.get(tid)
    if lead:
        st.divider()
        st.subheader(f"👩‍🔬 {lead.get('annotator', LEAD_ANNOTATOR)}'s review")
        with st.container(border=True):
            when = (lead.get("annotated_at") or "")[:16].replace("T", " ")
            st.caption(f"Saved {when} UTC" if when else "")
            st.markdown(f"**Gap exists:** {'✅ True' if lead.get('gap_exists') else '❌ False'}")
            cats = lead.get("gap_categories") or []
            st.markdown("**Gap categories:** " + (", ".join(pretty(c) for c in cats) if cats else "—"))
            st.markdown(f"**Agreement with model:** {lead.get('model_agreement') or '—'}")
            if lead.get("notes"):
                st.markdown("**Notes:**")
                st.markdown(literal_md(lead["notes"]))


st.divider()
taxonomy_panel()
