# Gap Annotator

A small Streamlit app for manually reviewing comprehension-gap annotations
stored as JSONL (one thread per line). Several team members can use it at the
same time; every review is saved to one shared JSONL file on the server.

## What each reviewer does

1. Enter your name in the sidebar.
2. Step through threads (Prev / Next, "Jump to", or filter "Not reviewed by me").
3. Read the thread in the **Readable**, **JSON tree** (collapsible) or **Raw** tab.
4. Answer:
   - **Does a comprehension gap exist?** True / False
   - **Gap category**: pick one or more nodes from the shared hierarchical
     taxonomy (main › sub › sub-sub …). Missing one? "Add a category or
     sub-category" puts it under any existing node (or as a new main category)
     and tags the thread with it.
   - Agreement with the model, plus free notes.
5. **Save** or **Save & next**.

The bottom of the page shows the **live taxonomy** (tree, graph, and a list of
team-added categories with who added them). It refreshes every 5 seconds, so
categories added by teammates appear without reloading. Each node shows how many
reviews use it (sub-category uses count toward the parent). Unused team-added
categories can be deleted there.

### Base main categories

Seeded on first run into `data/taxonomy.json` (edit `BASE_CATEGORIES` in `app.py`
before the first run to change them):

| Category | Question |
|---|---|
| `CODE_BEHAVIOR` | How the submitted code executes or what result it produces (incl. edge cases) |
| `SCOPE_AND_CONTEXT` | What was in the patch / already in the system / which parts it affected |
| `INTENT_AND_RATIONALE` | The goal of the change or why the implementation was chosen (requirements) |
| `VALIDATION` | What a test or check establishes |

## Output

`data/annotations.jsonl`: one line per *(thread_id, annotator)*. Each line is the
original record plus:

```json
"human_review": {
  "annotator": "lara",
  "gap_exists": true,
  "gap_categories": ["VALIDATION/test_scope_misread"],
  "gap_main_categories": ["VALIDATION"],
  "model_agreement": "Agree",
  "notes": "...",
  "annotated_at": "2026-11-06T10:15:00+00:00"
}
```

Saving a thread again replaces your earlier line, so two people reviewing the
same thread give two lines (handy for inter-annotator agreement). Writes are
file-locked, so simultaneous saves don't clobber each other.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Put your input file at `data/input.jsonl`, or upload it from the sidebar
("Use as server input file for the team" makes it the shared input).

Paths can be changed with env vars: `INPUT_PATH`, `OUTPUT_PATH`, `TAXONOMY_PATH`, `DATA_DIR`.

## Deploy on your server (Docker)

```bash
docker build -t gap-annotator .
docker run -d --name gap-annotator -p 8501:8501 -v $(pwd)/data:/app/data gap-annotator
```

Then open `http://<server>:8501`. The app has no login; put it behind your
VPN or a reverse proxy with basic auth if the server is public.

## Streamlit Community Cloud?

It works, but its disk is wiped on every restart, so annotations would be lost.
Use your own server (above) for real annotation work.

## 📝 Annotate_v2 page

Sidebar → Page → **📝 Annotate_v2** reviews the model's four-layer annotations (actions use
Action Codebook v1). Input: `data/annotations_v2.jsonl` (`FLOW_INPUT_PATH`), one JSON line per
thread; upload it from the page's "Flow annotation input" box. Comment text comes from the
main input file (sidebar). `annotation` holds:

| Layer | Field | Level 1 | Level 2 | Level 3 |
|---|---|---|---|---|
| ① Gaps | `gaps[]` | `level1_type` | `level2_needed_knowledge` (shared taxonomy) | `level3_reason` |
| ② Contributing factors | `contributing_factors[]` (linked by `gap_id`) | `level1_source` | `level2_factor` | `level3_reason` |
| ③ Action flow | `action_flow[]` | one step per comment: `actions`, `note` | | |
| ④ Final outcome | `final_outcome` | `level1_merge_status` | `level2_author_reported` + `author_evidence` | `level3_commit_evidence` + `commit_shas` |

`final_outcome` also holds `positive_indicators` (`{positive_id, gap_id or null, kind, depth, description,
evidence}`) and `understanding_at_end` (`{gap_id, status, positive_ids, reason}`, one per gap). The
thread-level `ai_provenance` (`{status, evidence}`) is reviewed as its own part. Input without these
fields still works.
`code_origin` from an earlier input is kept where present but not edited.
Labels ending in **(v1)** come from the first annotation in the main input file.

- **Sidebar**: filters on the layer ①, ② and ④ levels, AI provenance, actions, reviewed by me and validation
  errors; progress, Find thread, and the thread list.
- **Main area**: left, the thread (comments tagged with flow step and evidence) and the model's
  four layers. Right, "Your review": the same layers as editable forms (add / remove gaps and
  factors), each with Agree / Partially / Disagree. Below, the drag-and-drop action-flow editor;
  its edits stay a draft until you press 💾 Save.
- **Machine vs manual labels**: on the left, a machine label you changed is crossed out and your
  label (✏️) is shown next to it, in the comment badges and in every layer, including unsaved edits.
  Labels without a mark are the machine's, accepted as they are.
- Dropdowns offer the values in `FA_VOCAB` (`app.py`) plus any value in the input file, and
  accept new ones. Removing a gap also removes its factors and
  understanding; its positive indicators stay, without a gap.
- Reviews are saved per annotator to `data/flow_reviews.jsonl` (`FLOW_REVIEWS_PATH`): the model
  annotation, your edited annotation (same schema), agreement per layer, `changed_categories`
  and notes. Every save is also logged to `data/flows_history.jsonl`.
- **Previous format**: input with `instances` (and the old `data/flows.json`) is converted for
  display. Earlier reviews stay in `flow_reviews.jsonl`, are shown read-only, and don't count as
  four-layer reviews.

## 🧬 AI provenance page

Sidebar → Page → **🧬 AI provenance** is for checking the LLM's AI-provenance labels by hand.

- **Input**: `data/prov.jsonl` (`AIPROV_INPUT_PATH`), or upload one. Each line is
  `{thread_id, repo, pr_number, annotation: {provenance_screen: {has_ai_provenance: yes|no, status, evidence}}}`.
- **Thread text**: the PR description, diff hunk and comments are mapped by `thread_id` from the main
  input file (sidebar → *Input data*, e.g. `data/input.jsonl`). Only its `thread_conversation` is used, not its
  `annotation`, so the only label shown is the one from prov.jsonl. Threads missing from the input
  file show only the label and links to GitHub.
- **Each thread**: the LLM's yes/no, status and evidence. The evidence comments get a purple border and
  AI keywords are highlighted. A warning shows when the LLM's yes/no and status don't fit together
  (e.g. `yes` + `contributor_reports_no_ai_use`).
- **Your label**: *Does AI provenance exist?* Yes / No / Unsure. If Yes, pick the type. Then add the
  evidence comments and notes. **✅ LLM is right → save & next** saves the LLM's label as yours in one click.
- **Filters**: LLM says Yes / No, LLM status, labelled by me or not, AI keyword, and threads where you disagree.
- **Progress & agreement**: your counts, you-vs-LLM tables for *exists* and *type*, and a CSV export.

Labels go to `data/ai_provenance_reviews.jsonl` (`AIPROV_REVIEWS_PATH`), one line per (thread, annotator).
The LLM's label and `agrees_with_llm_exists` / `agrees_with_llm_type` are stored next to yours.
