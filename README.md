# agent-memory-context-engineering

Context engineering for AI agents: search, context management and long-term memory, in small files with no dependencies.

A model only knows what's in its context window, and it gets worse as that window fills with repeated, stale or irrelevant material. Making the window bigger doesn't fix that. Deciding what goes in does. This repository has a small, working piece for each part of that job.

| Job | Piece | File |
|---|---|---|
| Find the right material | Keyword, semantic and hybrid search, with metadata filters and precision/recall | `agent_memory/search.py` |
| Offer the right tools | A registry that returns only the tools a task needs | `agent_memory/tool_registry.py` |
| Shrink what's already there | Pruning hooks for tool output: dedupe, extract, truncate | `agent_memory/pruning.py` |
| Shorten a long conversation | Summarize older turns, keep recent ones word for word | `agent_memory/history.py` |
| Keep bulk out of the window | A scratchpad for long documents and task state | `agent_memory/scratchpad.py` |
| Remember across sessions | A memory store that adds, updates or skips | `agent_memory/memory.py` |
| Fit it all in a budget | A builder that fills by priority and reports what was left out | `agent_memory/context.py` |

Everything is plain Python and works with any model or framework. Python 3.10 or later.

## Example 1: managing a tool-heavy agent's context

```
python -m examples.context_management
```

```
Search (runbooks only): ['runbook-export']
  all documents: precision 0.75, recall 1.00
  runbooks only: precision 1.00, recall 1.00
Tools offered: ['read_logs', 'check_connection'] of 5 registered
Pruning: 595 -> 43 tokens
  kept from the log: 02:00:41 ERROR export failed: timeout waiting for connection
Scratchpad reference: [Saved to scratchpad as 'nightly-log': 42 lines, about 293 tokens. Read it with read('nightly-log').]
  line 41 on demand: 02:00:41 ERROR export failed: timeout waiting for connection
  notes: {'finding': 'Export timed out at 02:00:41 waiting for the connection'}
```

The tool output here is made up, so the token saving shows the mechanism, not a benchmark.

## Example 2: building the context for a support reply

```
python -m examples.support_assistant
```

```
Plan on file: ['Customer plan is Team', 'Customer plan is Enterprise'] -> Customer plan is Enterprise
History: 6 messages (130 tokens) -> 3 messages (80 tokens)

Budget 400 tokens, used 225:
  included   37  Instructions
  included   25  How to handle this
  included   23  Customer facts
  included   29  Related past issues
  included   91  Conversation so far
  included   20  Question

Budget 150 tokens, used 148:
  included   37  Instructions
  included   25  How to handle this
  included   23  Customer facts
  included   29  Related past issues
  trimmed    14  Conversation so far
  included   20  Question

--- Context at the smaller budget ---
## Instructions
You are a support assistant for a file-sync product. Answer from the customer's details and past issues. If you don't know, say so.

## How to handle this
- For export failures, check the connection status page before asking for logs

## Customer facts
- Customer uses single sign-on through Okta
- Customer plan is Enterprise

## Related past issues
- 2 March: export to CSV failed with a timeout; fixed by re-authorizing the Okta connection

## Conversation so far
[...trimmed]
assistant: Go ahead.

## Question
Our CSV export is failing again with a timeout. What should I do?
```

Both examples run offline. The summarizer in the second keeps the first sentence of each message and stands in for a model call.

## The pieces

**Search.** `LexicalIndex` is BM25 keyword search, which is exact on names, codes and rare words. `SemanticIndex` ranks by cosine similarity over embeddings from a function you supply, and finds paraphrases that share no words with the query. `hybrid_search` fuses the two with reciprocal rank fusion. A `where` filter narrows by metadata before ranking. `chunk` splits long text into overlapping windows. `evaluate` reports precision and recall over labelled queries, so a change to retrieval can be measured instead of guessed.

**Tool registry.** Every tool description costs tokens and competes for the model's attention. The registry holds all the tools and returns the few whose descriptions match the task, plus any marked always-on.

**Pruning.** Tool results are most of a long-running agent's context. `dedupe` turns a repeated result into a pointer to the first copy. `extract` keeps only the lines of a long result that relate to the task. `truncate` keeps the first and last lines. `prune` runs hooks in order and reports tokens before and after.

**History compaction.** When a conversation passes its budget, the older turns are replaced by one summary message and the most recent turns are kept exactly.

**Scratchpad.** A long document is saved to a file and a short reference with a preview goes into the context. The agent reads back the lines it needs. Notes hold task state so it survives compaction.

**Memory store.** Memories are facts, episodes or procedures. `remember` reports what it did: "add" for something new, "update" when a fact replaces an older value with the same key, "skip" when it was already known. Superseded values stay on file as history. Search returns nothing when nothing matches.

**Context builder.** Each thing that could go in the prompt is a named section with a priority. The builder fills the budget in priority order, lays sections out in the order they were added, and reports each as included, trimmed or dropped.

## Use it with an agent

```python
from agent_memory.context import ContextBuilder
from agent_memory.memory import MemoryStore

store = MemoryStore("memory.jsonl")
context = (ContextBuilder(budget=4000)
           .add("Instructions", instructions, priority=0, required=True)
           .add("Relevant memories", "\n".join(m["text"] for m in store.search(question)), priority=2)
           .add("Question", question, priority=1, required=True)
           .build())
reply = model(context.text)  # your model call
```

Give the agent `store.remember`, `index.search` and `scratchpad.read` as tools and it can manage its own context.

## Design choices

**Measure, don't guess.** Search has precision and recall, pruning reports tokens saved, the builder reports what it dropped, and memory writes report add, update or skip. Each context decision leaves a number or a line in a log.

**Layout is stable, the budget decides content.** Sections appear in the order they were added, and dedupe keeps the first copy of a result, not the last. A prompt whose start doesn't change is what lets a provider's prompt cache reuse it.

**No match returns nothing.** Search and memory return an empty list when nothing matches. Padding the prompt with the least-bad results invites the model to use them.

**Pruning never guesses.** `extract` leaves a result alone when no line matches the task, because it can't tell which part matters.

**Superseding beats overwriting.** Old memory values are kept and marked as replaced, so you can see what the agent used to believe.

**Embeddings are pluggable, not bundled.** Keyword search has no dependencies and its results can be explained, but it misses synonyms: "bill" won't find "invoice". Pass an embedding function to `SemanticIndex` when that matters.

## Limits

- Token counts are estimates of about four characters per token. Pass your model's counter as `count` for exact budgets.
- The indexes are in memory and scan every document. They suit thousands of documents, not millions.
- Tool selection matches words in descriptions, so a tool is only found if its description uses the task's vocabulary.
- Compaction keeps the recent turns whole, so the result can still be over budget if those turns are long. It treats messages as plain role and content; with tool calls, keep each call with its result when choosing where to cut.
- The memory store rewrites its file on every change and has no locking.
- Nothing here decides what's worth remembering or summarizes for you. Those are model calls you supply.

## Tests

```
python -m unittest discover -s tests
```
